"""Slot management: model loading, request routing, and hot-swapping.

A Slot is one independent GenieDialog instance, optionally pinned to a single
HTP device (device_id). On a dual-NSP SoC like SA8255P (cdsp0/
cdsp1), two Slots let two different models (or two LoRA variants of one base
model) run fully independently: separate locks, separate KV state, separate
everything. Requests routed to different slots run truly concurrently instead
of queueing behind one lock.
"""

import hashlib
import json
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

from . import capi, grammar, templates, tool_formats
from .config import DEFAULT_DIALOG_CONFIG, ServerConfig

logger = logging.getLogger(__name__)

try:
    from tokenizers import Tokenizer as HFTokenizer
    HF_TOKENIZER_AVAILABLE = True
except ImportError:
    HF_TOKENIZER_AVAILABLE = False
    logger.warning("'tokenizers' not installed — HF tokenizer unavailable.")


def encode_for_query(tokenizer, text: str) -> list[int]:
    """Encode just the supplied text. The SDK handles BOS separately."""
    if HF_TOKENIZER_AVAILABLE and isinstance(tokenizer, HFTokenizer):
        return tokenizer.encode(text, add_special_tokens=False).ids
    return tokenizer.encode(text).ids


# The placeholder lm_eval and similar clients send as 'model' on every
# request. It routes to the primary slot without a warning.
KNOWN_MODEL_ID = "genie-local"

# How many distinct unknown 'model' names are remembered, and so warned
# about once each. A client that puts something unique into every request
# would otherwise grow the set, and the log, without bound.
MAX_WARNED_MODEL_NAMES = 256


class UnknownSlotError(ValueError):
    """Raised when a request names a slot that does not exist (HTTP 404)."""


class SlotNotLoadedError(RuntimeError):
    """Raised when a slot currently has no model loaded (HTTP 503)."""


def resolve_and_verify(rel: str, base: Path) -> str:
    p = (base / rel).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Required asset not found: {p}")
    return str(p)


def resolve_lut_paths(lut: dict, base: Path) -> None:
    """Resolves the files one LUT-embedding block names against base, in place.

    Every such block has a lut-path. A per-channel-quantized (PCQ) table --
    what the Gemma 4 QAT exports ship, one scale and offset per vocabulary
    entry -- also turns quant-param.scale and quant-param.offset from numbers
    into paths to .bin files. The SDK opens all three with a plain ifstream,
    so a relative one resolves against the server's working directory:
    "Embedding File not present." for the table, "PCQ scale file not found"
    for the encodings, with the files sitting right there in the model
    directory. A numeric scale/offset (per-tensor quantization) is left as
    it is."""
    if lut.get("lut-path"):
        lut["lut-path"] = resolve_and_verify(lut["lut-path"], base)
    quant = lut.get("quant-param")
    if isinstance(quant, dict):
        for key in ("scale", "offset"):
            if isinstance(quant.get(key), str):
                quant[key] = resolve_and_verify(quant[key], base)


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bundle_fingerprint(model_dir: Path, config_file: str, config_json: bytes,
                        config: ServerConfig, api_version: str | None) -> str:
    """Identify the assets behind a display name once, before dialog creation.

    Paths in the effective config have already been resolved. Only the digest
    travels into the namespace exposed by the cache API.
    """
    effective = json.loads(config_json)
    dialog = effective["dialog"]
    files = set()
    tokenizer = dialog.get("tokenizer") or {}
    if tokenizer.get("path"):
        files.add(tokenizer["path"])
    for key in ("embedding", "perlayer-embedding"):
        lut = dialog.get(key)
        if isinstance(lut, dict) and lut.get("lut-path"):
            files.add(lut["lut-path"])
            quant = lut.get("quant-param")
            if not isinstance(quant, dict):
                continue
            for name in ("scale", "offset"):
                if isinstance(quant.get(name), str):
                    files.add(quant[name])
    engine = dialog.get("engine") or {}
    binary = (engine.get("model") or {}).get("binary") or {}
    if isinstance(binary.get("ctx-bins"), list):
        files.update(binary["ctx-bins"])
    lora = binary.get("lora")
    if isinstance(lora, dict):
        for adapter in lora.get("adapters") or []:
            if isinstance(adapter, dict) and isinstance(adapter.get("bin-sections"), list):
                files.update(adapter["bin-sections"])

    assets = {}
    for name in sorted(files):
        path = Path(name)
        if config.prefix_cache_hash_files:
            assets[name] = _file_digest(path)
        else:
            stat = path.stat()
            assets[name] = (stat.st_size, stat.st_mtime_ns)

    # pin_htp_device regenerates this file under the cache directory. Only
    # its effective contents matter, independent of the staging path or mtime.
    backend = engine.get("backend") or {}
    if backend.get("extensions"):
        backend["extensions"] = _file_digest(Path(backend["extensions"]))
    identity = {
        "model": str(model_dir.resolve()),
        "config": str((model_dir / (config_file or DEFAULT_DIALOG_CONFIG)).resolve()),
        "effective": effective,
        "assets": assets,
        "api": api_version,
        "qairt": config.qairt_release,
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


@dataclass
class ModelAssets:
    """Everything load_model() produces for one model, before any Slot adopts
    it. Loading and adopting are separate steps so that a hot-swap with
    unload_first=false can load the new model first and free the old handle
    only after that succeeds; a bad model_dir then leaves the old model in
    place. The default, unload_first=true, frees the old handle first (the
    order that switches reliably on a device with no room for both), so a
    failed load there leaves the slot empty -- /ready reports it."""
    handle: object
    config_json: bytes
    dialog_cfg: dict
    tokenizer: object | None
    template: str
    tool_format: object
    model_dir: Path
    cache_fingerprint: str
    sampler_defaults: dict = field(default_factory=dict)
    grammar_support: grammar.GrammarSupport = field(
        default_factory=lambda: grammar.GrammarSupport(False, "not probed"))
    sdk_prefix_cache: dict | None = None

    @property
    def context_size(self) -> int | None:
        size = self.dialog_cfg.get("context", {}).get("size")
        return size if isinstance(size, int) and size > 0 else None


class Slot:
    def __init__(self, name: str, device_id: int | None, model_root: Path,
                 poll: bool | None = None,
                 config_file: str = DEFAULT_DIALOG_CONFIG):
        self.name = name
        self.device_id = device_id
        self.model_root = model_root
        # Both apply to whatever model this slot loads, including after a
        # /v1/models/switch — they belong to the slot, not the model.
        self.poll = poll
        self.config_file = config_file or DEFAULT_DIALOG_CONFIG
        # One GenieProfile per loaded dialog. Free it after its dialog.
        self.profile = None
        # Latest host prefix save and restore calls in this slot's epoch.
        self.host_measured: dict[str, float] = {}
        self.lock = threading.Lock()
        self.handle = None
        self.tokenizer = None
        self.dialog_cfg: dict = {}
        self.chat_template = "chatml"
        # Which tool dialect this slot's model speaks — derived from the chat
        # template unless TOOL_FORMAT forces one. See tool_formats.
        self.tool_format = tool_formats.HermesToolFormat
        self.sampler_defaults: dict = {}
        # Per-request grammar (GenieDialog_setGrammar): whether this model's
        # dialog takes one, and which grammar the dialog holds now -- a
        # RequestGrammar.key, grammar.BUNDLE, grammar.UNKNOWN, or None for
        # none. Both belong to the dialog, so a model switch replaces them.
        self.grammar_support = grammar.GrammarSupport(False, "no model loaded")
        self.active_grammar: str | None = None
        self.active_model_id = model_root.name
        self.cache_fingerprint: str | None = None
        self.active_lora_adapter = ""
        # Alphas set through /v1/lora/strength since the adapter was applied,
        # {"<engine>/<tensor>": alpha}. Part of cache_namespace: a prefix KV
        # computed at one strength is wrong at another. Cleared by a release
        # and by a model switch (a new dialog), NOT by applying an adapter:
        # measured on the board (Phi-4 LoRA bundle), release+apply of the same
        # adapter puts the alphas back but applying a second adapter keeps
        # them. There is no getter, so this dict is the only record.
        self.lora_strengths: dict[str, float] = {}
        # Listing must never wait for inference. Publish the host namespace
        # and SDK settings together so a reader can keep one complete view.
        self.cache_view: tuple[str, MappingProxyType | None] = (self.cache_namespace, None)
        # Bumped, under lock, whenever what a request was planned against
        # changes: the dialog handle, the model (template, context size,
        # tokenizer) or the applied LoRA adapter. A request records it when it
        # is planned and, once it holds the lock, refuses to run if it moved
        # (see engine.start_generation). adopt() bumps at both ends so a
        # request that read the slot mid-swap can never match afterwards.
        self.epoch = 0
        # Logprobs (custom sampler) support — see engine.ensure_logprobs_sampler.
        # The callback registration is per-slot (names are process-global in
        # the SDK) and survives model hot-swaps; the collector is per-request,
        # swapped under self.lock.
        self.logprobs_registered = False
        self.active_collector = None
        # A custom sampler can survive a dialog reset. Only applying basic
        # or replacing the dialog clears a pending restore.
        self.needs_basic_sampler = False
        # Missing callbacks apply to one dialog and one sampler path.
        self.native_logprobs_unsupported = False
        self.logits_callback_unsupported = False

    @property
    def sampler_callback_name(self) -> str:
        return f"genie-server-logprobs-{self.name}"

    @property
    def sdk_prefix_cache(self) -> MappingProxyType | None:
        return self.cache_view[1]

    @sdk_prefix_cache.setter
    def sdk_prefix_cache(self, cache: dict | None) -> None:
        settings = MappingProxyType(dict(cache)) if cache else None
        self.cache_view = self.cache_namespace, settings

    def advance_epoch(self) -> None:
        """Invalidate pending plans and measurements under the slot lock."""
        self.epoch += 1
        self.host_measured.clear()
        # LoRA changes affect the namespace on the same dialog.
        self.cache_view = self.cache_namespace, self.sdk_prefix_cache

    def adopt(self, assets: ModelAssets) -> None:
        """Adopts a load_model() result. The caller is responsible for
        freeing any handle this slot previously held — this only rebinds."""
        self.advance_epoch()
        self.handle = assets.handle
        self.dialog_cfg = assets.dialog_cfg
        self.tokenizer = assets.tokenizer
        if self.tokenizer is None:
            logger.warning(f"[{self.name}] No host tokenizer. Approximating token counts "
                           "by whitespace. Token-ID prompts and logprobs are unavailable.")
        self.chat_template = assets.template
        self.tool_format = assets.tool_format
        self.sampler_defaults = assets.sampler_defaults
        self.needs_basic_sampler = False
        self.grammar_support = assets.grammar_support
        self.active_grammar = assets.grammar_support.baseline
        self.model_root = assets.model_dir
        self.active_model_id = assets.model_dir.name
        self.cache_fingerprint = assets.cache_fingerprint
        self.native_logprobs_unsupported = False
        self.logits_callback_unsupported = False
        self.active_lora_adapter = ""
        self.lora_strengths = {}
        # Publish only after every field of the new namespace is in place.
        self.sdk_prefix_cache = assets.sdk_prefix_cache
        self.advance_epoch()

    @property
    def context_size(self) -> int | None:
        size = self.dialog_cfg.get("context", {}).get("size")
        return size if isinstance(size, int) and size > 0 else None

    @property
    def cache_namespace(self) -> str:
        """Host KV identity. Keep field boundaries even for names containing
        separators, and never fall back to the old display-name-only keys."""
        return json.dumps([self.name, self.active_model_id, self.cache_fingerprint,
                           self.active_lora_adapter, self.lora_strengths],
                          sort_keys=True, separators=(",", ":"))

    def count_tokens(self, text: str) -> int:
        """Exact token count via the model tokenizer; whitespace fallback."""
        tokenizer = self.tokenizer
        if tokenizer is not None:
            return len(encode_for_query(tokenizer, text))
        return len(text.split())

    @property
    def sdk_bos_token(self) -> int | None:
        """The BOS id libGenie prepends to every query on its own, or None.

        A bundle whose dialog context names a bos-token gets that token put in
        front of each prompt by the SDK (on a LUT-embedding bundle, by the LUT
        encoder). The chat template then must not write one too, and usage has
        to count it, because the host tokenizer never sees it."""
        token = self.dialog_cfg.get("context", {}).get("bos-token")
        return token if isinstance(token, int) and token >= 0 else None

    @property
    def saves_state(self) -> bool:
        """Whether GenieDialog_save / restore carry the whole decoding state.
        Not on a linear-attention bundle (engine.model."linear-attention",
        Qwen3.5): its conv / recurrent states are neither saved with the KV
        cache nor rewindable, so the host prefix cache is off for it."""
        return not has_linear_attention(self.dialog_cfg)

    def count_prompt_tokens(self, text: str) -> int:
        """What the SDK prefills for this prompt: count_tokens plus the BOS it
        adds itself (sdk_bos_token)."""
        return self.count_tokens(text) + (self.sdk_bos_token is not None)


# ---------------------------------------------------------------- model loading

# GenieDialog_setLoraStrength's engine names, as the SDK folds them together.
_ENGINE_ROLES = {"primary": "primary", "target": "primary",
                 "secondary": "secondary", "draft": "secondary"}


def canonical_engine_role(engine_role: str) -> str:
    """The role the SDK acts on for a name it folds together ("target" is
    "primary", "draft" is "secondary"); an unknown name is returned as is.
    Anything keyed by engine -- Slot.lora_strengths -- must use this, or one
    alpha set under both spellings is recorded twice with different values."""
    return _ENGINE_ROLES.get(engine_role, engine_role)


def lora_alpha_names(dialog_cfg: dict, engine_role: str) -> set[str] | None:
    """The names GenieDialog_setLoraStrength can act on for one engine, from
    the dialog config: each adapter's `alphas`, or the lora block's
    `alpha-tensor-name` for an adapter that lists none (which is how the SDK
    fills it in), plus the `adapter-order` names a CB multi-LoRA adapter
    takes. Empty when the engine has no LoRA at all.

    The SDK cannot be relied on to refuse any other name: on an engine with an
    inference scheduler, a name it does not recognise is kept as a CB
    adapter-order name and the call succeeds without touching any tensor.

    None when the engine cannot be found in the config (an unknown role, or a
    shape this reader does not know): the caller should leave the name to the
    SDK rather than refuse on a guess."""
    role = _ENGINE_ROLES.get(engine_role)
    engines = dialog_cfg.get("engine")
    if role is None or not isinstance(engines, (dict, list)):
        return None
    engines = engines if isinstance(engines, list) else [engines]
    matches = [e for e in engines if isinstance(e, dict)
               and _ENGINE_ROLES.get(e.get("role", "primary")) == role]
    if len(matches) != 1:
        return None
    lora = matches[0].get("model", {}).get("binary", {}).get("lora")
    if not isinstance(lora, dict):
        return set()
    names: set[str] = set()
    fallback = lora.get("alpha-tensor-name")
    for adapter in lora.get("adapters") or []:
        if not isinstance(adapter, dict):
            continue
        alphas = adapter.get("alphas")
        if isinstance(alphas, list) and alphas:
            names.update(a for a in alphas if isinstance(a, str))
        elif isinstance(fallback, str) and fallback:
            names.add(fallback)
        order = adapter.get("adapter-order")
        if isinstance(order, list):
            names.update(a for a in order if isinstance(a, str))
    order = lora.get("adapter-order")
    if isinstance(order, list):
        names.update(a for a in order if isinstance(a, str))
    return names


def _engines(dialog_cfg: dict) -> list[dict]:
    engines = dialog_cfg.get("engine", {})
    return [e for e in (engines if isinstance(engines, list) else [engines])
            if isinstance(e, dict)]


def has_linear_attention(dialog_cfg: dict) -> bool:
    """engine.model."linear-attention" (Qwen3.5): conv / recurrent state that
    GenieDialog_save does not capture. The SDK prefix cache captures it from
    QAIRT 2.53.0 (see sdk_prefix_cache_plan)."""
    return any((e.get("model") or {}).get("linear-attention") for e in _engines(dialog_cfg))


def has_sliding_window(dialog_cfg: dict) -> bool:
    """A cache group (or the engine) whose longcontext type is sliding-window."""
    def swa(lc) -> bool:
        return isinstance(lc, dict) and lc.get("type") == "sliding-window"
    for e in _engines(dialog_cfg):
        if swa(e.get("longcontext")):
            return True
        for group in e.get("cache-groups") or []:
            if isinstance(group, dict) and swa(group.get("longcontext")):
                return True
    return False


def has_perlayer_embedding(dialog_cfg: dict) -> bool:
    """dialog."perlayer-embedding" (Gemma 4): a second embedding table, whose
    rows go into the layers next to the token's main embedding."""
    return bool(dialog_cfg.get("perlayer-embedding"))


# Dialog types the SDK refuses the prefix cache for (it disables it itself).
SDK_PREFIX_CACHE_UNSUPPORTED_TYPES = ("multistream", "lhd-dec", "lade", "ssd-q1")


# The first QAIRT release whose SDK prefix cache matches a cached prefix that
# starts with BOS and captures linear-attention state (read from its sources).
SDK_PREFIX_CACHE_2_53 = (2, 53)


def _release_str(release) -> str:
    return ".".join(map(str, release)) if release else "unknown"


def sdk_prefix_cache_plan(lib, config, dialog_cfg: dict, template: str,
                          slot_name: str) -> dict | None:
    """The dialog config's "system_prompt_cache" for this slot, or None when the
    slot uses this server's own prefix cache (the default, PREFIX_CACHE_BACKEND
    "host").

    QAIRT 2.52.0's cache works inside GenieDialog_query: it keys an in-memory
    entry on the prompt up to the first prefix_boundary and restores it on a
    later query that starts the same way. The server only has to say where
    the system turn ends. It is opt-in (PREFIX_CACHE_BACKEND "sdk") because
    2.52.0's is not usable as it stands, measured with genie-app alone:

    - on a bundle whose dialog context has a bos-token it never hits: the SDK
      looks for the boundary in the tokens before it prepends BOS, then
      compares them with the tokens after;
    - where it does hit (bos-token -1), the greedy output of a hit differs
      from the uncached one: the SDK saves a prefix of any length, so the
      rest of the prompt is prefilled in other chunks than without the cache.

    QAIRT 2.53.0 (measured on boards): the first is fixed, and a
    linear-attention bundle (Qwen3.5) can use the cache, which then saves its
    conv / recurrent state too and cuts the prefix at a multiple of the prefill
    AR width; a hit gave the uncached answers. A bundle without linear
    attention still saves a prefix of any length, and a hit still changes the
    greedy output. New in 2.53.0's stock library: on a bundle compiled for
    several context lengths, a prefix longer than the smallest one is not
    restored and the dialog then fails every query until it is reloaded.
    On a sliding-window bundle, an entry saved from a request longer than the
    window is wrong and hits on it can answer wrong with no error (stock 2.53.0,
    QAIRT_VERSIONS D10); not said where the bos-token warning already rules
    out a hit. The same goes for a bundle with per-layer embeddings (Gemma 4):
    a hit drops the cached tokens from the main embeddings only, so the rest of
    the prompt gets other tokens' per-layer embeddings (measured on a small test
    model, stock 2.53.0; 2.52.0 has the same code; QAIRT_VERSIONS D11). The
    release comes from config.qairt_release, since libGenie cannot tell 2.53.0
    from 2.52.0; an unknown release is treated as 2.52.0.

    Each of those is logged at WARNING for a slot it applies to, rather than
    switching the cache off behind the setting."""
    if config.prefix_cache_backend != "sdk" or not lib.has_sdk_prefix_cache:
        return None

    def off(reason: str) -> None:
        logger.warning(f"[{slot_name}] PREFIX_CACHE_BACKEND=sdk, but the SDK prefix cache "
                       f"stays off: {reason}")
        return None

    release = getattr(config, "qairt_release", None)
    from_2_53 = release is not None and release[:2] >= SDK_PREFIX_CACHE_2_53
    boundary = templates.SDK_PREFIX_BOUNDARIES.get(template)
    if not boundary:
        return off(f"template '{template}' has no separate system turn")
    if dialog_cfg.get("type", "basic") in SDK_PREFIX_CACHE_UNSUPPORTED_TYPES:
        return off(f"dialog type '{dialog_cfg.get('type')}' is not supported by the SDK cache")
    linear = has_linear_attention(dialog_cfg)
    if linear and not from_2_53:
        return off("linear-attention state is captured by the SDK cache only from "
                   f"QAIRT 2.53.0 (this SDK: {_release_str(release)}; set "
                   "QAIRT_SDK_VERSION if the SDK path does not show it)")
    bos = (dialog_cfg.get("context") or {}).get("bos-token")
    never_hits = isinstance(bos, int) and bos >= 0 and not from_2_53
    if never_hits:
        logger.warning(f"[{slot_name}] SDK prefix cache: this bundle has bos-token {bos}; "
                       "QAIRT 2.52.0 then never hits (it matches the cached prefix "
                       "against the tokens before it prepends BOS)")
    if has_sliding_window(dialog_cfg) and not never_hits:
        logger.warning(f"[{slot_name}] SDK prefix cache on a sliding-window bundle: an "
                       "entry saved from a request longer than the window (system and "
                       "user turns together) is wrong, and hits on it can give wrong "
                       "answers with no error (measured on a stock QAIRT 2.53.0 "
                       "library). Keep every request within the window, or use "
                       "PREFIX_CACHE_BACKEND=host; a library rebuilt with the fix saves "
                       "nothing from such a request (QAIRT_VERSIONS D10)")
    if has_perlayer_embedding(dialog_cfg) and not never_hits:
        logger.warning(f"[{slot_name}] SDK prefix cache on a bundle with per-layer "
                       "embeddings: on a hit the SDK drops the cached tokens from the "
                       "main embeddings but not from the per-layer ones, so the rest of "
                       "the prompt gets other tokens' per-layer embeddings and hits can "
                       "give wrong answers with no error (measured on a small test model "
                       "with a stock QAIRT 2.53.0 library, not confirmed on a full-size "
                       "bundle). PREFIX_CACHE_BACKEND=host does not have this "
                       "(QAIRT_VERSIONS D11)")
    if from_2_53:
        logger.warning(f"[{slot_name}] SDK prefix cache: on a bundle compiled for several "
                       "context lengths, a stock QAIRT 2.53.0 library does not restore "
                       "a prefix longer than the smallest one, and the slot then fails "
                       "every request until it is reloaded")
    if linear:
        logger.warning(f"[{slot_name}] SDK prefix cache on a linear-attention bundle: "
                       "QAIRT 2.53.0 saves the conv / recurrent state with the KV "
                       "cache and cuts the prefix at a multiple of the prefill AR "
                       "width; a hit gave the uncached answers on Qwen3.5-2B. The SDK "
                       "turns the cache off itself (with a Genie log warning) for a "
                       "bundle with a prefill-only graph, a linear-attention draft, "
                       "Eaglet without the scheduler, or more than one device")
    elif from_2_53:
        logger.warning(f"[{slot_name}] SDK prefix cache on: a hit was measured to change "
                       "the greedy output on QAIRT 2.52.0 and 2.53.0, since the SDK "
                       "saves a prefix of any length rather than whole prefill chunks")
    else:
        logger.warning(f"[{slot_name}] SDK prefix cache on: on QAIRT 2.52.0 a hit was "
                       "measured to change the greedy output")
    plan = {
        "enabled": True,
        "prefix_boundary": boundary,
        "max_entries": config.sdk_prefix_cache_max_entries,
        "min_prefix_tokens": config.sdk_prefix_cache_min_tokens,
        "global_max_total_mb": config.sdk_prefix_cache_global_mb,
    }
    if config.sdk_prefix_cache_partition_mb:
        plan["partition_max_total_mb"] = config.sdk_prefix_cache_partition_mb
    return plan


def load_tokenizer_file(tok_path: str):
    """Best-effort HF tokenizer load from a tokenizer.json path; None on any
    failure. Shared with vlm.VLMSlot, whose tokenizer.json comes out of a
    GenieNode config rather than a dialog config."""
    if not HF_TOKENIZER_AVAILABLE or not tok_path:
        return None
    try:
        tok = HFTokenizer.from_file(tok_path)
        logger.info(f"HF tokenizer loaded: {tok_path}")
        return tok
    except Exception as e:
        logger.warning(f"HF tokenizer load failed: {e}")
        return None


def _load_tokenizer(dialog_cfg: dict, lib=None, backend: str = "hf"):
    """Best-effort host tokenizer for a dialog config; None on any failure.
    See load_host_tokenizer."""
    return load_host_tokenizer(dialog_cfg.get("tokenizer", {}).get("path", ""), lib, backend)


def load_host_tokenizer(tok_path: str, lib=None, backend: str = "auto"):
    """Load a text slot's tokenizer for counts, token-ID prompts and logprobs.

    "auto" tries HF then the standalone SDK tokenizer (QAIRT 2.52+).
    "genie" reverses that order. "hf" tries only HF. Return None if the
    path is missing or no selected backend can load the file.
    """
    if not tok_path:
        return None
    genie_ok = lib is not None and getattr(lib, "has_standalone_tokenizer", False)

    def genie():
        try:
            tok = lib.create_tokenizer(tok_path)
            logger.info(f"libGenie standalone tokenizer loaded: {tok_path}")
            return tok
        except Exception as e:
            logger.warning(f"libGenie standalone tokenizer load failed: {e}")
            return None

    if backend == "genie":
        if genie_ok:
            tok = genie()
            if tok is not None:
                return tok
        else:
            logger.warning("TOKENIZER_BACKEND=genie but this libGenie has no standalone "
                           "tokenizer (QAIRT 2.52.0+); using Python's tokenizers")
        return load_tokenizer_file(tok_path)
    tok = load_tokenizer_file(tok_path)
    if tok is None and backend == "auto" and genie_ok:
        tok = genie()
    return tok


def free_host_tokenizer(tok) -> None:
    """Frees a capi.GenieTokenizer; an HF tokenizer needs nothing."""
    free = getattr(tok, "free", None)
    if callable(free):
        free()


def pin_htp_device(extensions_path: str, device_id: int, slot_name: str,
                   cache_dir: Path) -> str:
    """Returns a path to a copy of the HTP backend extension config
    (dialog.engine.backend.extensions) with devices[0].device_id overridden.
    This is what actually selects cDSP0 vs cDSP1 on a dual-NSP SoC (QNN's
    htp_backend_ext_config schema). Patching a per-slot COPY means the same
    model directory can be assigned to multiple slots/devices without editing
    its config, and two slots loading the same model never fight over one
    file."""
    with open(extensions_path) as f:
        ext = json.load(f)
    devices = ext.get("devices") or [{}]
    devices[0]["device_id"] = device_id
    ext["devices"] = devices

    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"{slot_name}_{Path(extensions_path).name}"
    with open(out_path, "w") as f:
        json.dump(ext, f)
    return str(out_path)


def load_dialog_config(model_dir: Path, device_id: int | None, slot_name: str,
                       htp_ext_cache_dir: Path,
                       poll: bool | None = None,
                       config_file: str = DEFAULT_DIALOG_CONFIG,
                       system_prompt_cache=None) -> tuple[bytes, dict]:
    """Reads the dialog config under model_dir and resolves all relative
    asset paths (tokenizer, backend extensions, ctx-bins, grammar file)
    against model_dir. If device_id is given, also pins the HTP backend to
    that device; if poll is given, it overrides QnnHtp.poll. Raises on any
    problem — never exits the process, so /v1/models/switch can reuse this
    safely at runtime."""
    genie_config_path = model_dir / (config_file or DEFAULT_DIALOG_CONFIG)
    with open(genie_config_path) as f:
        genie_config_data = json.load(f)

    dcfg = genie_config_data["dialog"]
    if "tokenizer" in dcfg and "path" in dcfg["tokenizer"]:
        dcfg["tokenizer"]["path"] = resolve_and_verify(dcfg["tokenizer"]["path"], model_dir)

    # Grammar-constrained decoding (dialog.context.grammar): backend must be
    # "xgrammar" (the SDK's only implementation), type is "json-schema"
    # (default) | "regex" | "ebnf", and "file" holds the grammar definition
    # itself. It is compiled at GenieDialog_create() time and applies to every
    # query that does not bring its own: a request's response_format or
    # structured_outputs replaces it for that request (GenieDialog_setGrammar,
    # QAIRT 2.51.0+), and the next request without one gets it back.
    grammar_cfg = dcfg.get("context", {}).get("grammar")
    if grammar_cfg and grammar_cfg.get("file"):
        grammar_cfg["file"] = resolve_and_verify(grammar_cfg["file"], model_dir)
        if grammar_cfg.get("backend") != "xgrammar":
            logger.warning(
                f"[{slot_name}] {genie_config_path}: dialog.context.grammar.backend="
                f"'{grammar_cfg.get('backend')}' — the SDK only implements \"xgrammar\"; "
                "GenieDialog_create will likely fail.")

    bcfg = dcfg.get("engine", {}).get("backend", {})

    # QnnHtp.poll: busy-wait for the DSP instead of blocking. The bundles we
    # have ship true, which costs ~260% CPU on SA8255P for latency that is
    # indistinguishable from false, so it is worth being able to turn off
    # without editing someone else's model directory.
    if poll is not None:
        htp = bcfg.setdefault("QnnHtp", {})
        if htp.get("poll") != poll:
            logger.info(f"[{slot_name}] QnnHtp.poll {htp.get('poll')!r} -> {poll!r} "
                        "(overridden by config)")
        htp["poll"] = poll

    if bcfg.get("extensions"):
        bcfg["extensions"] = resolve_and_verify(bcfg["extensions"], model_dir)
        if device_id is not None:
            bcfg["extensions"] = pin_htp_device(
                bcfg["extensions"], device_id, slot_name, htp_ext_cache_dir)
    elif device_id is not None:
        logger.warning(
            f"[{slot_name}] device_id={device_id} requested but {genie_config_path} has no "
            "dialog.engine.backend.extensions file to patch — NSP pinning skipped.")

    bincfg = dcfg.get("engine", {}).get("model", {}).get("binary", {})
    if isinstance(bincfg.get("ctx-bins"), list):
        bincfg["ctx-bins"] = [resolve_and_verify(b, model_dir) for b in bincfg["ctx-bins"]]

    # LUT embeddings (dialog.embedding / dialog.perlayer-embedding): the table
    # and, for a PCQ table, its quant-param files -- see resolve_lut_paths.
    # Gemma-class bundles carry these; the Qwen3 exports do not, which is why
    # nothing needed it until then.
    for key in ("embedding", "perlayer-embedding"):
        emb = dcfg.get(key)
        if isinstance(emb, dict):
            resolve_lut_paths(emb, model_dir)

    # LoRA adapter weights (dialog.engine.model.binary.lora.adapters[].
    # bin-sections[]): same story as the LUTs and the ctx-bins -- a relative
    # path resolves against the server's working directory, and the SDK
    # rejects the whole config at create time with "Error in parsing params -
    # LoRA: Can't access adapter file", naming a path that exists in the
    # bundle. One section per ctx-bin, per adapter.
    lora_cfg = bincfg.get("lora")
    if isinstance(lora_cfg, dict):
        for adapter in lora_cfg.get("adapters") or []:
            if isinstance(adapter, dict) and isinstance(adapter.get("bin-sections"), list):
                adapter["bin-sections"] = [
                    resolve_and_verify(b, model_dir) for b in adapter["bin-sections"]]

    # Speculative decoding (dialog.type "ssd-q1") restores a prefill KV cache
    # from the directory named by forecast-prefix-name, and the SDK hands that
    # string straight to the engine's restore() -- relative means the server's
    # working directory. Getting it wrong is not a missing-file error but
    # "SSD : Loaded 0 KV$ from <name> but expected 16 KV$", which reads like a
    # corrupt cache rather than a path resolved somewhere else. The SDK's own
    # sample configs write "./ssd_forecast_prefix", i.e. they assume you run
    # from inside the bundle; this server does not.
    ssd = dcfg.get("ssd-q1")
    if isinstance(ssd, dict) and ssd.get("forecast-prefix-name"):
        ssd["forecast-prefix-name"] = resolve_and_verify(
            ssd["forecast-prefix-name"], model_dir)

    # The SDK prefix cache (QAIRT 2.52+). A callable decides from the loaded
    # dialog config; an older libGenie rejects the key, so it is only ever set
    # when the caller says so.
    # A system_prompt_cache the bundle itself carries is not used: the server
    # decides (PREFIX_CACHE_BACKEND), and a slot it keeps off must not run the
    # SDK cache anyway, nor run it alongside the server's own.
    if callable(system_prompt_cache):
        system_prompt_cache = system_prompt_cache(dcfg)
    if "system_prompt_cache" in dcfg and not system_prompt_cache:
        logger.warning(f"[{slot_name}] the bundle's dialog.system_prompt_cache is ignored: "
                       "this server sets it only with PREFIX_CACHE_BACKEND=sdk, for a "
                       "slot it can use it on")
        del dcfg["system_prompt_cache"]
    if system_prompt_cache:
        dcfg["system_prompt_cache"] = system_prompt_cache

    return json.dumps(genie_config_data).encode("utf-8"), dcfg


def _prefix_cache_summary(slot: Slot) -> str:
    """For the slot-ready log line: which prefix cache the slot uses."""
    if slot.sdk_prefix_cache:
        return f"sdk (boundary {slot.sdk_prefix_cache['prefix_boundary']!r})"
    if not slot.saves_state:
        return "off (linear-attention state)"
    return "host (on-disk, POST /v1/prefix/warmup)"


def _grammar_summary(slot: Slot) -> str:
    """For the slot-ready log line: whether requests can set a grammar."""
    support = slot.grammar_support
    if not support.supported:
        return "bundle only" if support.bundle else "unavailable"
    return "per-request" + (f" (bundle default: {support.bundle[0]})"
                            if support.bundle else "")


class SlotManager:
    """Owns every text Slot (and the VLM slot list), routes requests to
    them, and performs model hot-swaps."""

    def __init__(self, config: ServerConfig, lib):
        self.config = config
        self.lib = lib
        # One GenieLog for the whole process, bound to every dialog config
        # this manager creates (and to the VLM nodes, via bootstrap). Without
        # it libGenie logs nothing at all — see ServerConfig.genie_log_level.
        # Created here rather than per slot because the level is global and
        # the SDK reference-counts the handle against its bindings.
        self.log_handle = (lib.create_logger(config.genie_log_level)
                           if config.genie_log_level else None)
        if self.log_handle is not None:
            logger.info(
                f"Genie SDK logging enabled at level '{config.genie_log_level}' — "
                "the SDK writes its own lines to this process's stdout "
                "(\"Genie: <ms> [ LEVEL ] ...\"), not through Python logging.")
        self.slots: list[Slot] = []
        self.vlm_slots: list = []  # populated by vlm.create_vlm_slots()
        self._by_name: dict[str, Slot] = {}
        self._by_model_id: dict[str, Slot] = {}
        # Unknown 'model' names already warned about (see
        # _warn_unknown_model), capped at MAX_WARNED_MODEL_NAMES.
        self._warned_model_names: set[str] = set()
        self._warned_model_names_full = False
        # Per-slot processing phase for /v1/server/status (GIL-atomic dict
        # key assignments; VLM slots don't report phases in V1).
        self.status: dict[str, dict] = {}
        self._htp_ext_cache_dir = Path(config.prefix_cache_dir) / ".htp_ext_cache"

    # ------------------------------------------------------------ loading

    def load_model(self, model_dir: Path, device_id: int | None,
                   slot_name: str, poll: bool | None = None,
                   profile=None,
                   config_file: str = DEFAULT_DIALOG_CONFIG) -> ModelAssets:
        """Fully loads a Genie model in isolation: config + dialog handle +
        tokenizer. Does NOT touch any Slot's state — the caller decides
        whether/when to adopt the result via Slot.adopt()."""
        template = templates.detect_template(
            self.config.chat_template_override or model_dir.name)
        config_json, dcfg = load_dialog_config(
            model_dir, device_id, slot_name, self._htp_ext_cache_dir, poll,
            config_file,
            system_prompt_cache=lambda d: sdk_prefix_cache_plan(
                self.lib, self.config, d, template, slot_name))
        fingerprint = _bundle_fingerprint(model_dir, config_file, config_json,
                                          self.config, self.lib.api_version())
        handle = self.lib.create_dialog(config_json, profile, self.log_handle)
        try:
            grammar_support = grammar.probe_support(self.lib, handle, dcfg, slot_name)
        except Exception:
            self.lib.free_dialog(handle)
            raise
        sampler_cfg = dcfg.get("sampler", {}) or {}
        return ModelAssets(
            handle=handle,
            config_json=config_json,
            dialog_cfg=dcfg,
            tokenizer=_load_tokenizer(dcfg, self.lib, self.config.tokenizer_backend),
            template=template,
            tool_format=tool_formats.get(
                self.config.tool_format_override or tool_formats.detect(template)),
            model_dir=model_dir,
            cache_fingerprint=fingerprint,
            sampler_defaults=capi.sampler_defaults_from(sampler_cfg),
            grammar_support=grammar_support,
            sdk_prefix_cache=dcfg.get("system_prompt_cache"),
        )

    def load_all(self) -> None:
        """Startup initialization — one GenieDialog per configured slot.
        Raises on the first failure (startup is the only fatal path)."""
        for spec in self.config.text_slots:
            slot = Slot(name=spec.name, device_id=spec.device_id,
                        model_root=spec.model_root, poll=spec.poll,
                        config_file=spec.config_file)
            if self.config.genie_profile:
                # Must exist before the dialog config it binds to.
                slot.profile = self.lib.create_profile()
                logger.info(f"[{slot.name}] GenieProfile bound (GENIE_PROFILE=true)")
            assets = self.load_model(spec.model_root, spec.device_id, spec.name,
                                     spec.poll, slot.profile, spec.config_file)
            slot.adopt(assets)
            self.slots.append(slot)
            self.status[slot.name] = {"phase": "idle", "detail": ""}
            logger.info(
                f"Slot '{slot.name}' ready: model={slot.active_model_id} "
                f"device_id={slot.device_id if slot.device_id is not None else '(unpinned)'} "
                f"template={slot.chat_template} "
                f"sdk-bos={'none' if slot.sdk_bos_token is None else slot.sdk_bos_token} "
                f"grammar={_grammar_summary(slot)} "
                f"prefix-cache={_prefix_cache_summary(slot)}")
        self._by_name = {s.name: s for s in self.slots}
        self.reindex()

    def reindex(self) -> None:
        """Rebuilds the active_model_id -> Slot lookup. Call after any slot's
        active_model_id changes. If two slots hold models with the same id,
        the later one in `slots` order wins — route by slot name (the
        request 'slot' field) if that ambiguity matters."""
        self._by_model_id = {s.active_model_id: s for s in self.slots}

    def free_all(self, timeout: float | None = None) -> None:
        """Frees every handle at shutdown, each under its slot's lock.

        A request thread can still be inside the SDK: a disconnected client's
        worker, a warmup answered with 202, a worker whose request got its
        504. Freeing a dialog under a running GenieDialog_query is a
        use-after-free, so each slot's lock is taken first, all of them
        within one deadline (ServerConfig.shutdown_drain_timeout_s by
        default). A slot still busy at the deadline is left allocated and
        logged: the process is exiting, and a leak is the safe failure.

        Order: a dialog, then the profile bound to its config; a VLM
        pipeline, then its nodes; the logger last, and only if everything it
        is bound to was freed -- GenieLog_free does not refuse while bound
        (see GenieLib.free_logger)."""
        if timeout is None:
            timeout = self.config.shutdown_drain_timeout_s
        deadline = time.monotonic() + timeout
        left_busy = []
        for s in [*self.slots, *self.vlm_slots]:
            acquired = s.lock.acquire(blocking=False)
            if not acquired:
                # Say so before the wait: a VLM call cannot be aborted, and a
                # wedged one holds shutdown for the whole deadline.
                remaining = max(0.0, deadline - time.monotonic())
                logger.info(f"[{s.name}] busy at shutdown; waiting up to "
                            f"{remaining:.0f}s for it to finish before "
                            "freeing its handles")
                acquired = s.lock.acquire(timeout=remaining)
            if not acquired:
                left_busy.append(s.name)
                logger.warning(
                    f"[{s.name}] still busy at shutdown after {timeout:g}s; "
                    "leaving its handles allocated rather than freeing them "
                    "under a running call")
                continue
            try:
                if isinstance(s, Slot):
                    if s.handle is not None:
                        self.lib.free_dialog(s.handle)
                        s.handle = None
                    free_host_tokenizer(s.tokenizer)
                    s.tokenizer = None
                    if s.profile is not None:
                        self.lib.free_profile(s.profile)
                        s.profile = None
                else:
                    s.free()
            finally:
                s.lock.release()
        if left_busy:
            logger.warning("Not freeing the Genie logger: still bound to "
                           f"{', '.join(left_busy)}")
            return
        self.lib.free_logger(self.log_handle)
        self.log_handle = None

    # ------------------------------------------------------------ routing

    def select(self, model_name: str) -> Slot:
        """Routes by the request's 'model' field; falls back to the primary
        slot for lm_eval's fixed placeholder ("genie-local") or any name
        that doesn't match a loaded model — a single-slot deployment needs
        no client changes at all.

        A name that is neither loaded nor the placeholder is logged once at
        WARNING: the fallback is deliberate, but it also hides a typo, which
        then reaches the wrong model without an error. Warning keeps the
        fallback and makes the typo findable in the log."""
        self._require_text_slots()
        slot = self._by_model_id.get(model_name)
        if slot is not None:
            return slot
        primary = self.slots[0]
        self._warn_unknown_model(
            model_name, f"the primary slot '{primary.name}' "
            f"({primary.active_model_id})", sorted(self._by_model_id))
        return primary

    def _warn_unknown_model(self, model_name: str, routed_to: str,
                            loaded: list) -> None:
        """Logs, once per name, a 'model' that fell back because nothing
        loaded matches it. The placeholder and an empty name are expected
        and stay quiet. Past MAX_WARNED_MODEL_NAMES distinct names it says
        so once and stops, rather than remember every name forever."""
        if (not model_name or model_name == KNOWN_MODEL_ID
                or model_name in self._warned_model_names):
            return
        if len(self._warned_model_names) >= MAX_WARNED_MODEL_NAMES:
            if not self._warned_model_names_full:
                self._warned_model_names_full = True
                logger.warning(
                    f"{MAX_WARNED_MODEL_NAMES} distinct unknown model names "
                    "have been logged; further ones are routed without a "
                    "warning.")
            return
        self._warned_model_names.add(model_name)
        logger.warning(f"Unknown model {model_name!r}: routed to {routed_to}. "
                       f"Loaded: {loaded}. Logged once per name.")

    def _require_text_slots(self) -> None:
        """A VLM-only deployment ("TEXT_SLOTS": []) has no text slot to fall
        back to — say so instead of raising IndexError on self.slots[0]."""
        if not self.slots:
            raise UnknownSlotError(
                "This server has no text slots configured (VLM_SLOTS only). "
                "Send a chat request with an image_url content part to reach "
                f"a VLM slot: {sorted(s.name for s in self.vlm_slots)}")

    def select_by_name(self, name: str) -> Slot:
        """Routes by slot name ('chat', 'tool_call', ... whatever the config
        calls them) — the slot's logical address rather than a loaded model
        identity. Empty name = primary."""
        if not name:
            self._require_text_slots()
            return self.slots[0]
        slot = self._by_name.get(name)
        if slot is None:
            raise UnknownSlotError(
                f"Unknown slot '{name}'. Known slots: {sorted(self._by_name)}")
        return slot

    def select_for_request(self, body: dict, model_name: str) -> Slot:
        """An explicit body['slot'] (hardware slot name) takes priority over
        'model' matching — needed when two slots load the same model
        directory, so 'model'-based routing can't tell them apart."""
        slot_name = body.get("slot", "")
        if slot_name:
            return self.select_by_name(slot_name)
        return self.select(model_name)

    @staticmethod
    def require_loaded(slot: Slot) -> None:
        """The only way a slot has no handle post-startup is a failed
        unload_first model switch — reject with a clear 503 instead of
        letting a null handle crash into a ctypes call."""
        if slot.handle is None:
            raise SlotNotLoadedError(
                f"Slot '{slot.name}' has no model loaded (a previous unload_first "
                f"model switch failed after freeing the old model). Retry "
                f"POST /v1/models/switch for this slot.")

    # ------------------------------------------------------------ VLM routing

    def select_vlm(self, model_name: str):
        """Same convention as select(), over the VLM registry. Returns None
        when no VLM slots are configured (a "not a VLM deployment" case the
        caller distinguishes from "named VLM slot not found")."""
        if not self.vlm_slots:
            return None
        by_id = {s.active_model_id: s for s in self.vlm_slots}
        vslot = by_id.get(model_name)
        if vslot is not None:
            return vslot
        first = self.vlm_slots[0]
        # An image goes to a VLM slot whatever the name, so a loaded text
        # model's name here is expected (a client that sends one name for
        # everything). Only a name nothing loaded matches is a likely typo.
        if model_name not in self._by_model_id:
            self._warn_unknown_model(
                model_name, f"the first VLM slot '{first.name}' "
                f"({first.active_model_id})", sorted(by_id))
        return first

    def select_vlm_for_request(self, body: dict, model_name: str):
        if not self.vlm_slots:
            return None
        slot_name = body.get("slot", "")
        if slot_name:
            by_name = {s.name: s for s in self.vlm_slots}
            vslot = by_name.get(slot_name)
            if vslot is None:
                raise UnknownSlotError(
                    f"Unknown VLM slot '{slot_name}'. Known VLM slots: {sorted(by_name)}")
            return vslot
        return self.select_vlm(model_name)

    # ------------------------------------------------------------ SDK prefix cache

    def flush_sdk_prefix_cache(self, slot: Slot, handle=None) -> bool:
        """GenieDialog_flushPrefixCache for a slot on the SDK prefix cache
        (QAIRT 2.52+); False when it has none. Caller holds slot.lock. The
        flush empties the whole partition, which every dialog of the same
        model geometry shares, so a sibling slot on the same model loses its
        entries too (they are rebuilt on the next query; nothing goes stale)."""
        if not slot.sdk_prefix_cache:
            return False
        return self._flush(slot.name, handle if handle is not None else slot.handle)

    def _flush(self, slot_name: str, handle) -> bool:
        if handle is None or not getattr(self.lib, "has_sdk_prefix_cache", False):
            return False
        ret = self.lib.flush_prefix_cache(handle)
        if ret != capi.STATUS_SUCCESS:
            logger.warning(f"[{slot_name}] GenieDialog_flushPrefixCache failed: {ret}")
            return False
        logger.info(f"[{slot_name}] SDK prefix cache flushed")
        return True

    # ------------------------------------------------------------ hot-swap

    def switch_model(self, slot: Slot, model_dir: Path, unload_first: bool) -> None:
        """Hot-swaps the model loaded into one slot. Caller must hold
        slot.lock.

        Default (unload_first=True): the old handle is freed first, so the new
        model loads with the device to itself. This is the reliable order, and
        the cost is that a failed load leaves the slot with NO model until a
        later switch succeeds.

        unload_first=False loads the new model BEFORE freeing the old handle,
        so a bad model_dir leaves the slot running its previous model. It needs
        room for both on that HTP device at once, and on the SA8255P board that
        overlap is not dependable: one swap that succeeded 6 times out of 6 in
        one run failed every time in another, decided by device state the host
        cannot see. Use it only where the device has memory to spare and the
        swaps you actually perform have been tested."""
        # Allocate the new profiler before touching a working dialog. Keep
        # the old profile alive until its dialog has been freed, even when
        # loading the replacement first.
        old_profile = slot.profile
        new_profile = self.lib.create_profile() if old_profile is not None else None
        try:
            if unload_first:
                old_handle, slot.handle = slot.handle, None
                slot.advance_epoch()
                self.flush_sdk_prefix_cache(slot, old_handle)
                self.lib.free_dialog(old_handle)
                logger.info(f"[{slot.name}] Freed previous model before loading "
                            "(unload_first=true)")

            self.status[slot.name] = {"phase": "loading model", "detail": str(model_dir)}
            assets = self.load_model(model_dir, slot.device_id, slot.name, slot.poll,
                                     new_profile, slot.config_file)
        except Exception:
            if new_profile is not None:
                self.lib.free_profile(new_profile)
            if unload_first:
                logger.error(f"[{slot.name}] Slot has NO model loaded (unload_first "
                             "freed the old one before this failure) — retry the switch.")
            raise

        old_handle_to_free = None if unload_first else slot.handle
        old_sdk_cache = slot.sdk_prefix_cache
        old_tokenizer = slot.tokenizer
        slot.profile = new_profile
        slot.adopt(assets)
        self.reindex()
        if old_handle_to_free is not None and old_sdk_cache:
            self._flush(slot.name, old_handle_to_free)
        self.lib.free_dialog(old_handle_to_free)
        if old_profile is not None:
            self.lib.free_profile(old_profile)
        if old_tokenizer is not slot.tokenizer:
            free_host_tokenizer(old_tokenizer)
        logger.info(f"[{slot.name}] Model switched: model={slot.active_model_id} "
                    f"template={slot.chat_template} "
                    f"sdk-bos={'none' if slot.sdk_bos_token is None else slot.sdk_bos_token} "
                    f"grammar={_grammar_summary(slot)}")
