"""env_config.json parsing and process-environment setup.

All keys are read once at startup into an immutable ServerConfig. Unknown keys
are ignored so a config written for a newer server version still loads.
"""

import functools
import json
import logging
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = "env_config.json"
# The dialog config inside a model directory. The SDK's examples use this
# name, but genie-app takes the path on its command line, so an export is free
# to call it anything — hence the per-slot "config_file" override.
DEFAULT_DIALOG_CONFIG = "genie_config.json"

# Default generated-token cap for a VLM slot (VLM_SLOTS[].max_tokens).
# Well under a typical 4096-token context so that the prompt plus a
# runaway generation cannot exhaust it — see VLMSlotSpec.max_tokens.
DEFAULT_VLM_MAX_TOKENS = 1024

# Upper bound for TEXT_SLOTS/VLM_SLOTS device_id. Deliberately generous: the
# only target measured here exposes two HTP devices (SA8255P, cDSP0/cDSP1),
# nothing reports the count to the host before a dialog is created, and parts
# with more are plausible. So this rejects values that are certainly wrong
# without pretending to know the real limit — see _parse_device_id.
MAX_DEVICE_ID = 7

# Target platforms this server knows how to set up. The differences are not
# cosmetic: each needs a different QAIRT ABI directory and a different DSP
# skel-library search path, and Android additionally needs the DSP-side C++
# runtime staged next to the skels (see _adsp_library_path).
PLATFORM_LINUX_OE = "linux-oe"
PLATFORM_LINUX_UBUNTU = "linux-ubuntu"
PLATFORM_ANDROID = "android"
KNOWN_PLATFORMS = (PLATFORM_LINUX_OE, PLATFORM_LINUX_UBUNTU, PLATFORM_ANDROID)

# QAIRT ships one lib/ directory per ABI. Android is bionic, OE Linux is glibc;
# a library built for one will not load on the other.
QAIRT_ABI_DIR = {
    PLATFORM_LINUX_OE: "aarch64-oe-linux-gcc11.2",
    # The OE build is the SDK variant verified on the QCS9075 Ubuntu EVK.
    # Distro packages do not use an SDK ABI directory at all.
    PLATFORM_LINUX_UBUNTU: "aarch64-oe-linux-gcc11.2",
    PLATFORM_ANDROID: "aarch64-android",
}


def detect_platform() -> str:
    """Guesses the target platform for TARGET_PLATFORM: "auto".

    Android reports itself as Linux to platform.system(), so that is no help.
    CPython built for Android defines sys.getandroidapilevel(); the /system
    check catches interpreters that do not (a glibc build running under a
    compatibility layer, for instance).
    """
    import sys
    if hasattr(sys, "getandroidapilevel"):
        return PLATFORM_ANDROID
    if os.path.isdir("/system/bin") and os.path.exists("/system/build.prop"):
        return PLATFORM_ANDROID
    # The DSP layout alone is not enough: an OE image with usrmerge has the
    # same directories, and must keep the per-device /dsp/image entries.
    if (_is_ubuntu() and os.path.isdir("/lib/dsp/cdsp")
            and os.path.isdir("/usr/lib/rfsa/adsp")):
        return PLATFORM_LINUX_UBUNTU
    return PLATFORM_LINUX_OE


def _is_ubuntu(os_release: str = "/etc/os-release") -> bool:
    """True when os-release names Ubuntu as the distribution or its base."""
    try:
        with open(os_release, encoding="utf-8") as f:
            fields = dict(line.rstrip("\n").split("=", 1)
                          for line in f if "=" in line)
    except OSError:
        return False
    ids = {fields.get("ID", "").strip('"')}
    ids.update(fields.get("ID_LIKE", "").strip('"').split())
    return "ubuntu" in ids


def resolve_model_path(value, base: Path | None) -> Path:
    """Resolves a configured model location against MODELS_BASE_DIR.

    An absolute path is taken as given. A relative one is resolved against
    `base` when MODELS_BASE_DIR is set, and against the process working
    directory when it is not (the behaviour from before this key existed).
    The same rule covers TEXT_SLOTS/VLM_SLOTS `model_root` and the
    `model_dir` of POST /v1/models/switch, so one config can name every
    model by bare directory name.

    This is a base for relative paths, NOT a sandbox: an absolute path
    still resolves outside the tree, which is what keeps a one-off model
    elsewhere on the device loadable. Confining which directories a
    running server will open is a separate concern.
    """
    p = Path(value)
    if p.is_absolute() or base is None:
        return p.resolve()
    return (base / p).resolve()


# How many images at VLM_MAX_IMAGE_PIXELS the default total admits. See
# ServerConfig.vlm_max_total_pixels.
VLM_MAX_TOTAL_FRAMES_AT_MAX = 64


@dataclass(frozen=True)
class SlotSpec:
    """One GenieDialog instance to create at startup (a "text slot")."""
    name: str
    device_id: int | None
    model_root: Path
    # None = leave the model bundle's QnnHtp.poll alone. See _parse_text_slots.
    poll: bool | None = None
    # Which file in model_root holds the Genie dialog config. Bundles from the
    # export tooling do not always call it genie_config.json.
    config_file: str = DEFAULT_DIALOG_CONFIG


@dataclass(frozen=True)
class VLMSlotSpec:
    """One GenieNode/GeniePipeline-based multimodal slot to create at startup."""
    name: str
    device_id: int | None
    model_root: Path
    # The VLM family (vlm_specs.FAMILIES) to use. None = auto-detect it from
    # the bundle's own tokenizer.json and node configs — see
    # vlm_specs.detect_family. An explicit value always wins.
    spec: str | None = None
    # Hard cap on generated tokens, baked into the text-generator node config
    # as "max-num-tokens". The composable-pipeline API exposes no per-request
    # token limit and no abort, so without a cap a generation that never emits
    # EOS runs until the context is exhausted, which permanently wedges the
    # slot (see vlm.VLMSlot). 0 disables the cap (the SDK default, UINT32_MAX).
    max_tokens: int = DEFAULT_VLM_MAX_TOKENS
    # Escape hatch for a bundle layout vlm_layout.py cannot yet read on its
    # own — see vlm_layout.py's module docstring. pipeline_script names a
    # genie-app script to parse instead of searching for one by name;
    # node_configs ({role: path}) skips layout-reading entirely; static_tensors
    # ({IO name: path}) overrides whatever static tensors were otherwise found.
    # All three are relative to model_root. None (the default) reads the
    # bundle's own layout with no override.
    pipeline_script: str | None = None
    node_configs: dict | None = None
    static_tensors: dict | None = None
    # None keeps each HTP node's bundle setting; explicit null opts out of POLL.
    poll: bool | None = None

    def __post_init__(self):
        # In particular, never coerce false or a fraction to the uncapped 0.
        if (isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int)
                or not 0 <= self.max_tokens < 2**32):
            raise ValueError(f"VLM slot {self.name!r}: max_tokens must be an integer "
                             f"from 0 to {2**32 - 1}, got {self.max_tokens!r}")


@dataclass(frozen=True)
class ServerConfig:
    sdk_root: str
    hexagon_version: str = "v73"
    prefix_cache_dir: str = "./prefix_cache"
    # Optional base directory every relative model path resolves against:
    # TEXT_SLOTS/VLM_SLOTS "model_root" at startup and the "model_dir" of
    # POST /v1/models/switch. None => relative paths are CWD-relative.
    # Absolute paths ignore it either way. See resolve_model_path.
    models_base_dir: Path | None = None
    # Force the chat-template family (one of templates.TEMPLATE_FAMILIES)
    # instead of auto-detecting it from the model directory name.
    chat_template_override: str = ""
    # "" = derive each slot's tool dialect from its chat template. A name from
    # tool_formats.FORMATS forces it. See tool_formats.detect.
    tool_format_override: str = ""
    # Optional extra cap applied to unspecified max_tokens, on top of the
    # model's own context window. 0 = no extra cap (bound only by remaining
    # context space, matching Qualcomm's qai-appbuilder reference server).
    default_max_tokens_cap: int = 0
    # Watchdog limit for one GenieDialog_query call (seconds). Long
    # generations on slow targets may need this raised.
    inference_timeout_s: float = 120.0
    # Which target the process is running on: "auto", "linux-oe",
    # "linux-ubuntu" or "android".
    # Selects the QAIRT ABI directory and the DSP search-path policy. "auto"
    # is right unless you are pointing at an SDK laid out for another target.
    target_platform: str = "auto"
    # Explicit path to libGenie.so; empty = <sdk_root>/lib/<abi>/libGenie.so
    # for the resolved platform.
    genie_lib_path: str = ""
    # Prompt scoring (echo+logprobs teacher forcing for lm_eval loglikelihood)
    # enabled at startup. Also toggleable at runtime via
    # POST /v1/server/prompt_logprobs. Default off: one scoring request
    # occupies its slot for len(prompt)/decode-rate seconds.
    prompt_logprobs: bool = False
    # Which prefix cache a text slot uses: "host" (default) is this server's own
    # on-disk cache (POST /v1/prefix/warmup); "sdk" is QAIRT 2.52.0's in-memory
    # system_prompt_cache, opt-in because 2.52.0's does not work as it stands
    # (see slots.sdk_prefix_cache_plan). "sdk" on an older libGenie is "host".
    # From QAIRT 2.53.0 "sdk" also covers linear-attention bundles, which the
    # host cache cannot restore.
    prefix_cache_backend: str = "host"
    # Read model files at load time when size and mtime cannot identify
    # an in-place replacement reliably.
    prefix_cache_hash_files: bool = False
    # The QAIRT release, "2.53.0". Empty = read it from the SDK libGenie is
    # loaded from: its sdk.yaml, or else its directory name (see qairt_release). Needed because
    # libGenie itself cannot say: QAIRT 2.53.0 still reports Genie API 1.22.0
    # and exports exactly 2.52.0's symbols.
    qairt_version: str = ""
    # The SDK cache's limits (system_prompt_cache keys). global_max_total_mb is
    # mandatory for the SDK and process-wide; the others are per dialog.
    sdk_prefix_cache_max_entries: int = 8
    sdk_prefix_cache_global_mb: int = 512
    sdk_prefix_cache_partition_mb: int = 0
    sdk_prefix_cache_min_tokens: int = 128
    # Host-side tokenizer (token counts, logprob token strings, token-id
    # prompts): "auto" (default) = Python's `tokenizers` when installed, else
    # libGenie's standalone tokenizer (QAIRT 2.52+); "hf" or "genie" forces one.
    # They differ in one respect: HF's encode adds the tokenizer's special
    # tokens, libGenie's never does (the SDK adds BOS itself).
    tokenizer_backend: str = "auto"
    # Bind a GenieProfile to every text slot (SDK-side TTFT / prefill /
    # decode KPIs, read back via GET /v1/server/profile). Costs a model
    # reload to change, since the profiler binds to the dialog config.
    genie_profile: bool = False
    # Genie's own logging: "" (off, the default) or a level name from
    # capi.LOG_LEVELS ("error" | "warn" | "info" | "verbose").
    #
    # Off means OFF, not quiet: every __INFO/__ERROR inside libGenie expands
    # to _LOG(_env->logger(), ...) and does nothing at all while no logger is
    # bound, so with this unset the server never sees the SDK's own
    # diagnostics -- including the errors behind a failed load or a wedged
    # dialog. Turn it on ("error" is cheap, "info" is what shows engine setup
    # decisions such as which inference path a bundle takes) when
    # investigating anything that happens inside the SDK.
    #
    # The SDK writes the lines itself, to this process's stdout, formatted
    # "Genie:  <ms> [ LEVEL ] <text>" -- they do not pass through Python's
    # logging module. Like the profiler, this binds to the dialog config, so
    # changing it needs a restart (or a model reload per slot).
    genie_log_level: str = ""
    # Reject prompt-scoring requests longer than this many tokens.
    prompt_logprobs_max_tokens: int = 4096
    # Recover a tool call whose <tool_call> marker the model mangled or
    # omitted, by matching the JSON's "name" against the request's own tool
    # names. qwen3_4b_instruct_2507 w4a16 emits Cyrillic in place of the
    # <tool_call> token on half of its calls, and qwen3_0_6b drops the tags
    # entirely -- in both cases the JSON itself is correct and the caller
    # would otherwise get prose where their code reads message.tool_calls.
    #
    # OFF by default, because it conceals exactly the kind of defect this
    # server exists to expose: with it on, a bundle that cannot emit its own
    # marker measures as though it could, and measures differently on
    # /v1/chat/completions than on /v1/completions, which never sees the
    # recovery. Turn it on when you want the application to work despite the
    # bundle -- and read the score you took with it on as the application's,
    # not the model's.
    tool_call_recovery: bool = False
    # Refuse a VLM request whose vision tokens cannot fit the text-generator's
    # context, instead of letting it reach the SDK.
    #
    # OFF by default, for the same reason as TOOL_CALL_RECOVERY: it conceals a
    # defect this server exists to expose. What it conceals is severe, though,
    # and worth stating plainly -- on the composable-pipeline path an overrun
    # does not fail cleanly. Measured on SA8255P (QAIRT 2.49, Qwen3-VL 4B,
    # context 4096, 256 vision tokens per step), by prompt length: up to 3969
    # answers; 3970..4096 returns 0 tokens but damages nothing; past 4096 it
    # returns 0 tokens and then leaves the slot wedged for every later
    # request until the process restarts (GeniePipeline_reset does not clear
    # it); far past it the process dies outright ("free(): invalid next
    # size"). The trigger is the prompt passing the context, not the image
    # count -- 15 steps with a long question wedges exactly as 16 steps does.
    # GenieNode.h/GeniePipeline.h expose no way to ask how much room is left,
    # so arithmetic on the host is the only guard available.
    #
    # Leave it off to measure what the SDK actually does. Turn it on for a
    # deployment that has to survive a client sending too many frames, and
    # read a run taken with it on as the application's behaviour, not the
    # SDK's.
    vlm_vision_budget_guard: bool = False
    host: str = "0.0.0.0"
    port: int = 8080
    # Origins a browser page may call this server from (CORS). Empty, the
    # default, sends no CORS headers at all, so a page on another origin can
    # neither read a response nor get a preflighted request (a JSON POST, a
    # DELETE) past the browser. None of the documented clients need it: lm_eval,
    # curl and the OpenAI SDK are not browsers, and Open WebUI calls from its
    # backend -- except through its Direct Connections, where the browser calls
    # this server itself and Open WebUI's origin has to be listed here. "*"
    # allows every origin, which is what every release up to 1.4.0
    # did -- it let any web page a user on the same network happened to open
    # drive the management endpoints and read the replies.
    cors_allow_origins: tuple[str, ...] = ()
    # Ceilings on what one request can make this process hold, so a client
    # cannot exhaust the board's memory by sending enough of it. 0 turns a
    # ceiling off. They bound this server's own buffers, not what the SDK is
    # given -- a request past the vision budget still reaches the SDK unless
    # VLM_VISION_BUDGET_GUARD is on -- so they hide nothing about the SDK.
    #
    # The body is read into memory whole, then parsed into a second copy.
    max_request_body_mb: float = 64
    # An image is decoded at full size and only resized when it is fed, and
    # every frame of a request is held decoded at once: 3 bytes per pixel for
    # RGB, 4 for RGBA, CMYK and 32-bit images. A flat-colour PNG of 13000 x 13000, just under Pillow's own ceiling,
    # is about 500 KB on the wire and 483 MB decoded, so the body limit alone
    # does not bound this. Checked from the image header,
    # before anything is decoded. The encoders take far less: every spec
    # resizes to its own input size, a few hundred pixels square.
    #
    # The per-image default is 4096 x 4096, above every image the test suites
    # and probes send that we could measure (640 x 427 and 640 x 480 photos,
    # 512 x 512 frames).
    # The total is VLM_MAX_TOTAL_FRAMES_AT_MAX of those, 64 being the most any
    # of them sends in one request (the integration suite's budget-guard
    # check), so a test whose images each pass the per-image limit is never
    # stopped by the total, up to 64 of them. That is up to 4 GB decoded (3 GB
    # if every image is RGB; a 4096 x 4096 RGBA PNG of one colour is 63 KB on
    # the wire, so 64 of them fit any body limit). Set it lower for a board
    # that has less to spare.
    vlm_max_image_pixels: int = 4096 * 4096
    vlm_max_total_pixels: int = VLM_MAX_TOTAL_FRAMES_AT_MAX * 4096 * 4096
    text_slots: tuple[SlotSpec, ...] = field(default_factory=tuple)
    vlm_slots: tuple[VLMSlotSpec, ...] = field(default_factory=tuple)
    # Which kind of slot is created first at startup. Only matters when both
    # TEXT_SLOTS and VLM_SLOTS are non-empty; QAIRT 2.49 makes the choice
    # consequential in both directions:
    #
    #   "vlm-first" (default) sidesteps libGenie's process-global
    #     positional-encoding validator flags without any extra call.
    #   "text-first" needs GenieLib.reset_dialog_validator_flags() in between
    #     (bootstrap does this), but leaves the smaller model holding DSP
    #     resources first, which is what lets two models co-exist at all on a
    #     dual-NSP target -- loading a large model first makes the second
    #     GenieDialog_create fail with err 1002 regardless of device_id.
    #
    # Neither order fits a ~4B VLM alongside a text model on SA8255P; the
    # option exists for smaller VLMs where the total does fit.
    slot_load_order: str = "vlm-first"

    # Timeouts the config does not set: two follow inference_timeout_s
    # (prefix warmup, shutdown drain) and two are fixed.
    @property
    def abort_drain_timeout_s(self) -> float:
        return 5.0

    @property
    def prefix_warmup_timeout_s(self) -> float:
        return max(60.0, self.inference_timeout_s / 2)

    @property
    def warmup_join_timeout_s(self) -> float:
        return 600.0

    @property
    def shutdown_drain_timeout_s(self) -> float:
        """How long shutdown waits, in total, for the slots' locks before it
        frees their handles: long enough for the watchdog to abort a running
        text query and for that abort to drain."""
        return self.inference_timeout_s + self.abort_drain_timeout_s

    @functools.cached_property
    def platform(self) -> str:
        """The resolved target platform — never "auto". Detected once, so
        every path built from it agrees even if a mount appears later."""
        if self.target_platform == "auto":
            return detect_platform()
        return self.target_platform

    @property
    def qairt_abi_dir(self) -> str:
        """The lib/<abi> directory of the SDK that matches this target."""
        return QAIRT_ABI_DIR[self.platform]

    @property
    def qairt_release(self) -> tuple[int, int, int] | None:
        """(major, minor, patch) of the QAIRT release libGenie comes from, or
        None when unknown. QAIRT_SDK_VERSION wins. Else it is read from the SDK
        the loaded library sits in: sdk_root, or, when GENIE_LIB_PATH points
        outside it, the nearest directory above that library with a sdk.yaml or
        a name that starts with the version (/opt/qcom/aistack/qairt/2.53.0.261127).
        A library outside any recognisable SDK has no known release."""
        source = self.qairt_release_source
        if source == "QAIRT_SDK_VERSION":
            return parse_qairt_release(self.qairt_version)
        if source == "GENIE_LIB_PATH":
            return qairt_release_above(self.genie_lib_path)
        return qairt_release_of(self.sdk_root) if self.sdk_root else None

    @property
    def qairt_release_source(self) -> str:
        """Which setting qairt_release comes from: "QAIRT_SDK_VERSION",
        "GENIE_LIB_PATH" (a library outside QAIRT_SDK_ROOT) or "QAIRT_SDK_ROOT"."""
        if self.qairt_version:
            return "QAIRT_SDK_VERSION"
        lib = self.genie_lib_path
        if lib and os.sep in lib and not _is_under(lib, self.sdk_root):
            return "GENIE_LIB_PATH"
        return "QAIRT_SDK_ROOT"

    def resolved_genie_lib_path(self) -> str:
        if self.genie_lib_path:
            return self.genie_lib_path
        if self.platform == PLATFORM_LINUX_UBUNTU and not self.sdk_root:
            # The qairt-libs package registers libGenie with the system loader.
            return "libGenie.so"
        return os.path.join(self.sdk_root, "lib", self.qairt_abi_dir, "libGenie.so")

    def _skel_dir(self) -> str:
        """The SDK's DSP-side skel directory. Named "unsigned" after the
        protection domain the skels run in, not after their signing state."""
        return f"{self.sdk_root}/lib/hexagon-{self.hexagon_version}/unsigned"

    def _adsp_library_path(self) -> str:
        """Builds ADSP_LIBRARY_PATH for the resolved platform.

        This is a DSP-side skel-library SEARCH path, not itself a device
        selector — device_id in the HTP backend extension config is what
        actually pins execution to a core (slots.pin_htp_device).

        The two platforms need genuinely different values:

        linux-oe: the SDK skels, the rootfs skel directory, and every cdspN
        image directory in use. The cdspN entries are built from the slots'
        device_ids rather than hardcoding cdsp0.

        android: the vendor skel directory FIRST, then the SDK skels. Order
        matters here. This is the layout Qualcomm documents for Android
        Automotive, and it is also where the DSP-side C++ runtime has to be:
        libc++.so.1 and libc++abi.so.1 must be copied into the SDK skel
        directory or the HTP backend fails to bring up a device at all
        ("Failed to create device: 14001"). On this platform they live in the
        QNX primary VM, or in the Linux guest under /dsp/image/dsp/cdsp0/.
        There are no cdspN entries: the guest reaches the DSP through virtio
        fastrpc and has no /dsp mount of its own.
        """
        if self.platform == PLATFORM_ANDROID:
            return f"/vendor/lib/rfsa/adsp;{self._skel_dir()};"
        slots = (*self.text_slots, *self.vlm_slots)
        device_ids = sorted({s.device_id for s in slots if s.device_id is not None})
        if self.platform == PLATFORM_LINUX_UBUNTU:
            # Ubuntu names device 0's DSP library directory cdsp and the rest
            # cdspN. An unpinned slot runs wherever its bundle says, so keep
            # both cores of the QCS9075 in the path for it.
            if not slots or any(s.device_id is None for s in slots):
                device_ids = sorted({0, 1, *device_ids})
            paths = [self._skel_dir()] if self.sdk_root else []
            paths.append("/usr/lib/rfsa/adsp")
            paths.extend(f"/lib/dsp/cdsp{d or ''}" for d in device_ids)
            return ";".join(paths) + ";"
        cdsp_paths = ";".join(f"/dsp/image/dsp/cdsp{d}" for d in device_ids) \
            or "/dsp/image/dsp/cdsp0"
        return f"{self._skel_dir()};/usr/lib/rfsa/adsp;{cdsp_paths}"

    def apply_process_env(self) -> None:
        """Sets QAIRT/QNN/ADSP environment variables for libGenie and the DSP."""
        if self.sdk_root:
            os.environ["QAIRT_SDK_ROOT"] = self.sdk_root
            os.environ["QNN_SDK_ROOT"] = self.sdk_root
        else:
            # Never let libGenie pick up an SDK the config does not name,
            # e.g. one exported by the shell that launched the server.
            os.environ.pop("QAIRT_SDK_ROOT", None)
            os.environ.pop("QNN_SDK_ROOT", None)
        os.environ["ADSP_LIBRARY_PATH"] = self._adsp_library_path()
        if self.platform == PLATFORM_ANDROID:
            # libGenie pulls in vendor libraries (libcdsprpc.so and friends)
            # that are not in the default bionic search path for a binary run
            # out of /data. Setting this here is too late for the current
            # process's own loader, so the launcher must already have it —
            # this keeps child processes and dlopen() consistent with it.
            parts = [f"{self.sdk_root}/lib/{self.qairt_abi_dir}", "/vendor/lib64"]
            existing = os.environ.get("LD_LIBRARY_PATH", "")
            if existing:
                parts.append(existing)
            os.environ["LD_LIBRARY_PATH"] = ":".join(parts)


def _parse_target_platform(raw) -> str:
    value = raw.get("TARGET_PLATFORM", "auto")
    if value != "auto" and value not in KNOWN_PLATFORMS:
        raise ValueError(
            f"TARGET_PLATFORM must be \"auto\" or one of {list(KNOWN_PLATFORMS)}, "
            f"got {value!r}")
    return value


def _parse_device_id(value, slot_name: str) -> int | None:
    """Validates a slot's "device_id" (which HTP device the slot loads on).

    None (absent) leaves the slot unpinned — the bundle's own
    devices[0].device_id applies. Anything else must be a non-negative
    integer within MAX_DEVICE_ID, which is a typo guard, not a hardware
    probe: how many HTP devices this SoC actually has is only known to QNN
    at dialog-create time, so device_id 1 on a single-NSP target still fails
    there (GenieDialog_create, err 1002). Catching the shape here keeps the
    obvious mistakes (a string, a float, a negative, "device_id": 10) from
    reaching slots.pin_htp_device, which writes the value into the HTP
    backend extension config unchecked.
    """
    if value is None:
        return None
    # bool is an int subclass; "device_id": true is a mistake, not device 1.
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"slot {slot_name!r}: device_id must be an integer, got {value!r}")
    if not 0 <= value <= MAX_DEVICE_ID:
        raise ValueError(
            f"slot {slot_name!r}: device_id must be between 0 and "
            f"{MAX_DEVICE_ID}, got {value}")
    return value


def _parse_poll(value) -> bool | None:
    """None (absent) means "do not touch the bundle's setting"."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    raise ValueError(f"poll must be true or false, got {value!r}")


def _parse_text_slots(raw_cfg: dict,
                      models_base_dir: Path | None = None) -> tuple[SlotSpec, ...]:
    """TEXT_SLOTS — one entry per text model to keep resident.

    Multi-NSP, e.g. on SA8255P (two HTP devices, cDSP0/cDSP1). "name" is a
    logical address clients route to; "device_id" picks the core:
        "TEXT_SLOTS": [
          {"name": "tool_call", "device_id": 0, "model_root": "/models/tool-model"},
          {"name": "chat", "device_id": 1, "model_root": "/models/general"}
        ]
    Each slot gets its own GenieDialog handle, lock, and KV state, and — if
    device_id is set — is pinned to that HTP device by patching a per-slot
    copy of its model's HTP backend extension config (slots.pin_htp_device).

    Only "model_root" is required. A single-slot deployment is therefore
        "TEXT_SLOTS": [{"model_root": "/models/general"}]
    which names the slot "slot0" and leaves it unpinned. A relative
    model_root resolves under MODELS_BASE_DIR — see resolve_model_path.

    Each slot may also set "config_file" to name the dialog config inside
    model_root. It defaults to "genie_config.json", which is what the SDK's
    own examples use, but an export can name it after the model
    ("acme-7b-htp.json") — genie-app takes the path on the command
    line, so nothing forces the name. Point the slot at the file rather than
    copying it.

    Each slot may also set "poll": true/false to override
    dialog.engine.backend.QnnHtp.poll in that model's genie_config.json, or
    the top-level "POLL" key can set the default for every slot. Omitted
    (the default) leaves the bundle's own value untouched. poll:true makes
    the HTP backend busy-wait for the DSP: measured on SA8255P it costs
    ~260% CPU for latency indistinguishable from poll:false.

    Absent or empty means no text slots, which is a valid VLM-only
    deployment — the only shape that fits a target which cannot hold a VLM
    and a text model at once. load_config rejects a config with neither
    TEXT_SLOTS nor VLM_SLOTS.
    """
    default_poll = raw_cfg.get("POLL")
    raw = raw_cfg.get("TEXT_SLOTS") or []
    return tuple(
        SlotSpec(
            name=s.get("name", f"slot{i}"),
            device_id=_parse_device_id(s.get("device_id"), s.get("name", f"slot{i}")),
            model_root=resolve_model_path(s["model_root"], models_base_dir),
            poll=_parse_poll(s.get("poll", default_poll)),
            config_file=s.get("config_file") or DEFAULT_DIALOG_CONFIG,
        )
        for i, s in enumerate(raw)
    )


def _parse_vlm_slots(raw_cfg: dict,
                     models_base_dir: Path | None = None) -> tuple[VLMSlotSpec, ...]:
    """VLM_SLOTS — a separate, parallel key to TEXT_SLOTS (VLM slots use a
    completely different handle type and are never mixed into text slots):
        "VLM_SLOTS": [
          {"name": "vision", "device_id": 0, "model_root": "/models/qwen3-vl"}
        ]
    model_root follows the same MODELS_BASE_DIR rule as TEXT_SLOTS.
    poll follows TEXT_SLOTS too: a slot value overrides POLL, absent inherits
    it, and explicit null leaves the bundle alone. Only existing QnnHtp
    backends on text-generator nodes are patched; encoder nodes do not
    accept poll and are unaffected.

    "spec" names the VLM family explicitly (vlm_specs.FAMILIES); omitted, it
    is auto-detected from the bundle (vlm_specs.detect_family). Most
    deployments need nothing else — vlm_layout.py reads the rest (which node
    configs, how they connect, which static tensors) from the bundle's own
    genie-app script or metadata.json. "pipeline_script" / "node_configs" /
    "static_tensors" are the escape hatch for a layout it cannot yet read on
    its own; see VLMSlotSpec and vlm_layout.py's module docstring.
    """
    raw = raw_cfg.get("VLM_SLOTS") or []
    return tuple(
        VLMSlotSpec(
            name=s.get("name", f"vlm{i}"),
            device_id=_parse_device_id(s.get("device_id"), s.get("name", f"vlm{i}")),
            model_root=resolve_model_path(s["model_root"], models_base_dir),
            spec=s.get("spec") or None,
            max_tokens=s.get("max_tokens", DEFAULT_VLM_MAX_TOKENS),
            pipeline_script=s.get("pipeline_script") or None,
            node_configs=s.get("node_configs") or None,
            static_tensors=s.get("static_tensors") or None,
            poll=_parse_poll(s.get("poll", raw_cfg.get("POLL"))),
        )
        for i, s in enumerate(raw)
    )


SLOT_LOAD_ORDERS = ("vlm-first", "text-first")


def _parse_slot_load_order(raw: dict) -> str:
    """SLOT_LOAD_ORDER: "vlm-first" (default) | "text-first". See
    ServerConfig.slot_load_order for what the choice costs either way."""
    order = str(raw.get("SLOT_LOAD_ORDER", "vlm-first")).strip().lower()
    if order not in SLOT_LOAD_ORDERS:
        raise ValueError(
            f"SLOT_LOAD_ORDER must be one of {SLOT_LOAD_ORDERS}, got {order!r}")
    return order


def _parse_limit(raw: dict, key: str, default, kind):
    """A non-negative size ceiling; 0 means no limit. A bool or a string is
    refused rather than coerced: "64" might be meant as MB or as bytes, and
    true would read as 1. So are NaN and Infinity, which Python's json
    accepts: NaN passes a "< 0" test, and either one fails later, far from
    the key that caused it (int(nan) when the app is built)."""
    value = raw.get(key, default)
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or (kind is int and value != int(value)) or value < 0):
        raise ValueError(
            f"{key} must be a non-negative {kind.__name__} (0 = no limit), "
            f"got {value!r}")
    return kind(value)


def _parse_cors_allow_origins(raw: dict) -> tuple[str, ...]:
    """CORS_ALLOW_ORIGINS: a list of origins such as
    ["http://localhost:3000"], or ["*"]. A bare string is refused rather than
    split, so "http://a, http://b" fails at startup instead of matching
    nothing."""
    origins = raw.get("CORS_ALLOW_ORIGINS", [])
    if not isinstance(origins, list) or not all(
            isinstance(o, str) and o.strip() for o in origins):
        raise ValueError(
            "CORS_ALLOW_ORIGINS must be a list of origin strings, e.g. "
            f'["http://localhost:3000"] or ["*"], got {origins!r}')
    return tuple(o.strip().rstrip("/") for o in origins)


def _parse_genie_log_level(raw: dict) -> str:
    """GENIE_LOG_LEVEL: "" (off) or a name from capi.LOG_LEVELS. Validated
    here rather than at GenieLog_create time so a typo fails at startup
    instead of after the SDK is already loaded."""
    # Local import: capi owns the SDK's level names, but importing it at
    # module scope would pull ctypes into config before apply_process_env
    # runs. The module itself opens nothing (GenieLib.load does), so this is
    # safe where a top-level import would blur bootstrap's ordering rule.
    from .capi import LOG_LEVELS
    level = str(raw.get("GENIE_LOG_LEVEL", "")).strip().lower()
    if level and level not in LOG_LEVELS:
        raise ValueError(
            f"GENIE_LOG_LEVEL must be \"\" (off) or one of "
            f"{sorted(LOG_LEVELS)}, got {level!r}")
    return level


# A release as written in sdk.yaml or QAIRT_SDK_VERSION: "2.53.0", optionally
# with the build id ("2.53.0.261127"), nothing else.
_RELEASE_RE = re.compile(r"(\d+)\.(\d+)\.(\d+)(?:\.\d+)?")
# An SDK directory name: the release, then anything ("2.53.0.261127", "2.52.0-patched").
_RELEASE_DIR_RE = re.compile(r"(\d+)\.(\d+)\.(\d+)(?![\d])")


def parse_qairt_release(text: str) -> tuple[int, int, int] | None:
    """"2.53.0" / "2.53.0.261127" -> (2, 53, 0); None for anything else
    ("2.53.0-rc1", "v2.53.0", "2.53")."""
    m = _RELEASE_RE.fullmatch(text.strip()) if isinstance(text, str) else None
    return (int(m[1]), int(m[2]), int(m[3])) if m else None


def _release_of_name(name: str) -> tuple[int, int, int] | None:
    m = _RELEASE_DIR_RE.match(name)
    return (int(m[1]), int(m[2]), int(m[3])) if m else None


def _release_of_sdk_yaml(sdk_root: str) -> tuple[int, int, int] | None:
    """The top-level "version:" of <sdk_root>/sdk.yaml, read as text (no YAML
    parser needed): indented keys belong to a nested component and are skipped,
    quotes are dropped, an unreadable file is no answer."""
    try:
        with open(os.path.join(sdk_root, "sdk.yaml"), encoding="utf-8",
                  errors="replace") as f:
            for line in f:
                if line[:1].isspace():
                    continue
                key, _, value = line.partition(":")
                if key == "version":
                    return parse_qairt_release(value.split("#", 1)[0].strip().strip("'\""))
    except OSError:
        pass
    return None


def qairt_release_of(sdk_root: str) -> tuple[int, int, int] | None:
    """The release of the SDK at sdk_root: its sdk.yaml, else the directory
    name. A copy of the SDK on a target often keeps only lib/, so the name is
    the fallback. Read each time it is asked (cheap), so a retargeted symlink
    is seen."""
    return _release_of_sdk_yaml(sdk_root) or \
        _release_of_name(os.path.basename(os.path.normpath(sdk_root)))


def qairt_release_above(path: str) -> tuple[int, int, int] | None:
    """The release of the nearest directory above path that is an SDK (has a
    sdk.yaml) or is named for a release. None when there is none."""
    d = os.path.dirname(os.path.abspath(path))
    while True:
        release = _release_of_sdk_yaml(d) or _release_of_name(os.path.basename(d))
        if release:
            return release
        parent = os.path.dirname(d)
        if parent == d:
            return None
        d = parent


def _is_under(path: str, root: str) -> bool:
    if not root:
        return False
    try:
        return os.path.commonpath([os.path.abspath(path), os.path.abspath(root)]) \
            == os.path.abspath(root)
    except ValueError:
        return False


def _parse_qairt_version(raw: dict) -> str:
    value = raw.get("QAIRT_SDK_VERSION", "")
    if value in ("", None):
        return ""
    if not isinstance(value, str) or parse_qairt_release(value) is None:
        raise ValueError(f'QAIRT_SDK_VERSION must look like "2.53.0", got {value!r}')
    return value


PREFIX_CACHE_BACKENDS = ("host", "sdk")
TOKENIZER_BACKENDS = ("auto", "hf", "genie")


def _parse_positive_int(raw: dict, key: str, default: int) -> int:
    """An integer >= 1 (the SDK refuses 0 for these keys)."""
    value = raw.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{key} must be a positive integer, got {value!r}")
    return value


def _parse_bool(raw: dict, key: str, default: bool = False) -> bool:
    """A JSON true/false. bool() read the string "false" as True, which for
    TOOL_CALL_RECOVERY or VLM_VISION_BUDGET_GUARD silently turned on a
    workaround that hides what the SDK or the bundle does."""
    value = raw.get(key, default)
    if not isinstance(value, bool):
        # ValueError, not TypeError: load_config reports every bad value
        # in the file that way (see _parse_poll).
        raise ValueError(f"{key} must be true or false, got {value!r}")  # noqa: TRY004
    return value


def _parse_choice(raw: dict, key: str, allowed, unset: str) -> str:
    """A name from `allowed`, ignoring case and surrounding spaces, or ""
    when the key is absent, empty or null. Any other type is refused: 0 or
    false used to pass as "unset" while 3 was an error."""
    value = raw.get(key)
    if value is None:
        return ""
    name = value.strip().lower() if isinstance(value, str) else None
    if name is None or (name and name not in allowed):
        raise ValueError(f"{key} must be one of {tuple(allowed)} "
                         f"(or unset to {unset}), got {value!r}")
    return name


def _parse_chat_template(raw: dict) -> str:
    """CHAT_TEMPLATE: "" (detect per slot) or a family name. A typo used to
    fall through detection to chatml, which renders any model's prompt in
    the wrong turn markers without an error anywhere."""
    from .templates import TEMPLATE_FAMILIES
    return _parse_choice(raw, "CHAT_TEMPLATE", TEMPLATE_FAMILIES, "detect it")


def _parse_tool_format(raw: dict) -> str:
    """TOOL_FORMAT: "" (derive from the template) or a dialect name. A typo
    used to fall back to hermes."""
    from .tool_formats import FORMATS
    return _parse_choice(raw, "TOOL_FORMAT", FORMATS, "derive it")


def _check_slot_names(specs) -> None:
    """Slot names are unique across TEXT_SLOTS and VLM_SLOTS together.

    A name is a key in more places than it looks: request routing and
    /v1/server/status (one slot of a pair would be unreachable), the custom
    sampler's callback name (the second slot's registration is skipped, so
    its logits reach the first slot's collector -- corrupting a logprobs
    request running there), and the per-slot copy of the HTP extension
    config (one slot's device_id pin would overwrite the other's). It also
    names a file, so it may not contain a path separator.

    Nor a control character: the callback name reaches the SDK as a C
    string, so "a\\x00b" would reach it as "a": the same callback name as
    slot "a", the clash this check exists to prevent. Nor "|", which separates the fields of the prefix
    cache namespace. Nor surrounding whitespace, which a request naming
    the slot would not send, and would then get a puzzling 404."""
    seen: dict[str, str] = {}
    for spec in specs:
        kind = "VLM_SLOTS" if isinstance(spec, VLMSlotSpec) else "TEXT_SLOTS"
        name = spec.name
        if (not isinstance(name, str) or not name.strip()
                or name != name.strip() or name in (".", "..")
                or any(c in "/\\|" or ord(c) < 32 or ord(c) == 127
                       for c in name)):
            raise ValueError(
                f"{kind}: slot name must be a non-empty string with no "
                f"surrounding whitespace, path separator, '|' or control "
                f"character, got {name!r}")
        if name in seen:
            raise ValueError(
                f"slot name {name!r} is used twice ({seen[name]} and {kind}); "
                "every slot, text or VLM, needs its own name")
        seen[name] = kind


def load_config(path: str = DEFAULT_CONFIG_PATH) -> ServerConfig:
    """Loads and validates env_config.json. Raises FileNotFoundError /
    json.JSONDecodeError / KeyError on a broken config file."""
    with open(path) as f:
        raw = json.load(f)

    models_base = raw.get("MODELS_BASE_DIR", "")
    models_base_dir = Path(models_base).resolve() if models_base else None
    text_slots = _parse_text_slots(raw, models_base_dir)
    vlm_slots = _parse_vlm_slots(raw, models_base_dir)
    _check_slot_names([*text_slots, *vlm_slots])
    if not text_slots and not vlm_slots:
        raise ValueError(
            f"{path}: no models configured. Set TEXT_SLOTS, VLM_SLOTS, or both. "
            'A single text model is TEXT_SLOTS: [{"model_root": "/path/to/model"}].')
    return ServerConfig(
        sdk_root=raw.get("QAIRT_SDK_ROOT", ""),
        hexagon_version=raw.get("HEXAGON_VERSION", "v73"),
        prefix_cache_dir=raw.get("PREFIX_CACHE_DIR", "./prefix_cache"),
        models_base_dir=models_base_dir,
        chat_template_override=_parse_chat_template(raw),
        tool_format_override=_parse_tool_format(raw),
        default_max_tokens_cap=int(raw.get("DEFAULT_MAX_TOKENS", 0)),
        inference_timeout_s=float(raw.get("INFERENCE_TIMEOUT", 120)),
        target_platform=_parse_target_platform(raw),
        genie_lib_path=raw.get("GENIE_LIB_PATH", ""),
        prompt_logprobs=_parse_bool(raw, "PROMPT_LOGPROBS"),
        genie_profile=_parse_bool(raw, "GENIE_PROFILE"),
        qairt_version=_parse_qairt_version(raw),
        prefix_cache_backend=(_parse_choice(
            raw, "PREFIX_CACHE_BACKEND", PREFIX_CACHE_BACKENDS, "host") or "host"),
        prefix_cache_hash_files=_parse_bool(raw, "PREFIX_CACHE_HASH_FILES"),
        sdk_prefix_cache_max_entries=_parse_positive_int(
            raw, "SDK_PREFIX_CACHE_MAX_ENTRIES", 8),
        sdk_prefix_cache_global_mb=_parse_positive_int(
            raw, "SDK_PREFIX_CACHE_GLOBAL_MB", 512),
        sdk_prefix_cache_partition_mb=_parse_limit(
            raw, "SDK_PREFIX_CACHE_PARTITION_MB", 0, int),
        sdk_prefix_cache_min_tokens=_parse_limit(
            raw, "SDK_PREFIX_CACHE_MIN_TOKENS", 128, int),
        tokenizer_backend=(_parse_choice(
            raw, "TOKENIZER_BACKEND", TOKENIZER_BACKENDS, "auto") or "auto"),
        genie_log_level=_parse_genie_log_level(raw),
        prompt_logprobs_max_tokens=int(raw.get("PROMPT_LOGPROBS_MAX_TOKENS", 4096)),
        tool_call_recovery=_parse_bool(raw, "TOOL_CALL_RECOVERY"),
        vlm_vision_budget_guard=_parse_bool(raw, "VLM_VISION_BUDGET_GUARD"),
        host=raw.get("HOST", "0.0.0.0"),
        port=int(raw.get("PORT", 8080)),
        cors_allow_origins=_parse_cors_allow_origins(raw),
        max_request_body_mb=_parse_limit(raw, "MAX_REQUEST_BODY_MB", 64, float),
        vlm_max_image_pixels=_parse_limit(raw, "VLM_MAX_IMAGE_PIXELS",
                                          4096 * 4096, int),
        vlm_max_total_pixels=_parse_limit(raw, "VLM_MAX_TOTAL_PIXELS",
                                          VLM_MAX_TOTAL_FRAMES_AT_MAX * 4096 * 4096,
                                          int),
        text_slots=text_slots,
        vlm_slots=vlm_slots,
        slot_load_order=_parse_slot_load_order(raw),
    )
