"""Token logprobs via the SDK's custom-sampler hook.

The Genie SDK exposes no logits through GenieDialog — but its custom sampler
(GenieSampler_registerUserDataCallback + sampler config {"type": "custom"})
hands the host the full dequantized float32 logits vector at every
generation step and lets the host choose the emitted token. That enables:

- **Sample mode** (OpenAI `logprobs` / `top_logprobs`): sampling moves into
  this module (greedy / temperature / top-k / top-p over the logits), and
  each step's chosen-token logprob plus the top-N alternatives is recorded.
- **Force mode** (lm_eval loglikelihood, `echo=true` + `logprobs`): the
  callback ignores the distribution for *choosing* and instead returns the
  next prompt token (teacher forcing), recording P(token_i | tokens_<i) for
  every prompt position. Exact, but runs the whole prompt at decode speed —
  which is why the server gates it behind an explicit switch (see
  /v1/server/prompt_logprobs).

Costs (sample mode): one log-softmax over the vocab per token (~1-2 ms on
target-class Arm cores with numpy) versus tens of ms of NPU decode — a
single-digit-percent overhead, and zero for requests that don't ask for
logprobs (they stay on the SDK's basic sampler).

numpy is required; without it logprobs requests are rejected upfront.
"""

import ctypes
import logging
import math

logger = logging.getLogger(__name__)

try:
    import numpy as np
    LOGPROBS_AVAILABLE = True
except ImportError:
    LOGPROBS_AVAILABLE = False


class LogprobsCollector:
    """Per-request logprobs state. One collector per generation, wired up by
    the engine under the slot lock.

    Two ways to fill it, both on the SDK's inference thread:

    - native (QAIRT 2.52+, sample mode only): the SDK's own sampler picks the
      token and GenieSampler_registerLogprobsCallback reports it through
      on_native(). Nothing is sampled here, so the request keeps the SDK's
      sampling exactly as a request without logprobs would (penalties, grammar
      and all), and numpy is not needed.
    - custom sampler (on_logits): the SDK hands over the logits and this class
      chooses the token. Prompt scoring (forced_tokens) always works this
      way. For sample mode it is the pre-2.52 fallback, deprecated."""

    def __init__(self, top_n: int = 0, temperature=None, top_p=None, top_k=None,
                 seed=None, forced_tokens: list[int] | None = None,
                 status_entry: dict | None = None, native: bool = False,
                 first_token_id: int | None = None):
        if native and forced_tokens is not None:
            raise ValueError("native logprobs cannot force tokens; prompt scoring "
                             "needs the custom sampler")
        self.top_n = int(top_n)
        self.forced_tokens = forced_tokens  # None => sample mode
        self.first_token_id = first_token_id
        self.scoring_error: str | None = None
        self.native = native
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self._rng = None if native else np.random.default_rng(seed)
        self.step = 0
        # Per step: (token_id, logprob, [(alt_id, alt_logprob), ...])
        self.results: list[tuple[int, float, list[tuple[int, float]]]] = []
        self._status_entry = status_entry

    def token_ids(self):
        """All spellings needed for this result, including an echoed first ID."""
        if self.first_token_id is not None:
            yield self.first_token_id
        for token_id, _, alternatives in self.results:
            yield token_id
            for alt_id, _ in alternatives:
                yield alt_id

    # -------------------------------------------------------- native hook

    def on_native(self, token_id: int, logprob: float,
                  top: list[tuple[int, float]]) -> None:
        """GenieSampler_LogprobsCallback_t, through GenieLib.register_logprobs_callback.
        The SDK's values are the raw distribution's (log-softmax at
        temperature 1, before penalties), the same quantity on_logits records.
        The alternatives come out of a heap, so they are ordered here, and cut
        to the request's top_n in case the sampler still has a larger setting."""
        alts = sorted(top, key=lambda t: t[1], reverse=True)[:self.top_n] \
            if self.top_n > 0 else []
        self.results.append((int(token_id), float(logprob), alts))
        self.step += 1
        if self._status_entry is not None and self.step % 16 == 0:
            self._status_entry["detail"] = f"{self.step} tokens scored"

    # -------------------------------------------------------- sampler hook

    def on_logits(self, logits_addr, n_floats: int, num_tokens: int) -> list[int]:
        if self.scoring_error:
            return [0]
        forced = None
        if self.forced_tokens is not None and self.step < len(self.forced_tokens):
            forced = int(self.forced_tokens[self.step])
        # The first ID was prefilled as text, so it is absent from the
        # forced list. Check it as soon as the model's logits width is known.
        for token_id in (self.first_token_id if self.step == 0 else None, forced):
            if token_id is not None and not 0 <= token_id < n_floats:
                # The C callback must supply a token even on failure. Never
                # score this placeholder or resume scoring after it.
                self.scoring_error = (
                    f"prompt scoring token {token_id} out of vocabulary ({n_floats})")
                logger.error(self.scoring_error)
                return [0]

        logits = np.ctypeslib.as_array(
            ctypes.cast(logits_addr, ctypes.POINTER(ctypes.c_float)), (n_floats,))

        # log-softmax normalizer (one pass; float32 in, float64 accumulate)
        m = float(logits.max())
        log_z = m + math.log(float(np.exp(logits - m, dtype=np.float64).sum()))

        if self.forced_tokens is None:
            token = self._sample(logits)
        elif forced is not None:
            token = forced
        else:  # Optional greedy token after the scored prompt.
            token = int(logits.argmax())

        top = []
        if self.top_n > 0:
            k = min(self.top_n, n_floats)
            idx = np.argpartition(logits, -k)[-k:]
            idx = idx[np.argsort(logits[idx])[::-1]]
            top = [(int(i), float(logits[i]) - log_z) for i in idx]

        self.results.append((token, float(logits[token]) - log_z, top))
        self.step += 1
        if self._status_entry is not None and self.step % 16 == 0:
            self._status_entry["detail"] = f"{self.step} tokens scored"
        return [token]

    def _sample(self, logits) -> int:
        """Greedy / temperature / top-k / top-p sampling — mirrors the SDK's
        basic sampler semantics (custom mode bypasses it entirely)."""
        temp = self.temperature
        if temp is None:
            temp = 1.0
        if temp <= 0.0 or self.top_k == 1:
            return int(logits.argmax())

        scaled = logits.astype(np.float64) / temp
        # A top-k as large as the vocab keeps everything. Larger, it made
        # argpartition raise, and the callback then emitted token 0 at every
        # step. Now that a genie_config.json default reaches here too, an
        # oversized value can come from the model, not only the request.
        if self.top_k and 0 < self.top_k < scaled.shape[0]:
            keep = np.argpartition(scaled, -self.top_k)[-self.top_k:]
        else:
            keep = np.arange(scaled.shape[0])
        probs = np.exp(scaled[keep] - scaled[keep].max())
        probs /= probs.sum()

        if self.top_p is not None and 0.0 < self.top_p < 1.0:
            order = np.argsort(probs)[::-1]
            cum = np.cumsum(probs[order])
            cut = int(np.searchsorted(cum, self.top_p) + 1)
            order = order[:cut]
            keep, probs = keep[order], probs[order]
            probs /= probs.sum()

        return int(self._rng.choice(keep, p=probs))


# ---------------------------------------------------------------- rendering

def _token_str(tokenizer, token_id: int) -> str:
    try:
        return tokenizer.decode([token_id], skip_special_tokens=False)
    except TypeError:  # tokenizer without the kwarg
        return tokenizer.decode([token_id])


def _token_bytes(tokenizer, token_id: int) -> list[int]:
    """OpenAI's `bytes`: exact when the tokenizer can say what a token stands
    for (capi.GenieTokenizer.token_bytes, which keeps a partial UTF-8
    sequence), else the UTF-8 of its decoded text."""
    exact = getattr(tokenizer, "token_bytes", None)
    if exact is not None:
        return list(exact(token_id))
    return list(_token_str(tokenizer, token_id).encode("utf-8"))


def completions_logprobs(tokenizer, results, first_token_id: int | None = None) -> dict:
    """OpenAI text_completion `logprobs` object. In echo/force mode,
    `first_token_id` prepends one entry with a null logprob (the first
    echoed token's probability is undefined — same as OpenAI's echo
    behavior; lm_eval's ctxlen slicing skips it)."""
    tokens, token_logprobs, top_logprobs, offsets = [], [], [], []
    offset = 0
    if first_token_id is not None:
        text = _token_str(tokenizer, first_token_id)
        tokens.append(text)
        token_logprobs.append(None)
        top_logprobs.append(None)
        offsets.append(offset)
        offset += len(text)
    for token_id, lp, top in results:
        text = _token_str(tokenizer, token_id)
        tokens.append(text)
        token_logprobs.append(round(lp, 8))
        top_logprobs.append(
            {_token_str(tokenizer, i): round(v, 8) for i, v in top} if top else {})
        offsets.append(offset)
        offset += len(text)
    return {
        "tokens": tokens,
        "token_logprobs": token_logprobs,
        "top_logprobs": top_logprobs,
        "text_offset": offsets,
    }


def chat_logprobs(tokenizer, results) -> dict:
    """OpenAI chat.completion `logprobs` object ({"content": [...]})."""
    content = []
    for token_id, lp, top in results:
        text = _token_str(tokenizer, token_id)
        content.append({
            "token": text,
            "logprob": round(lp, 8),
            "bytes": _token_bytes(tokenizer, token_id),
            "top_logprobs": [
                {"token": _token_str(tokenizer, i),
                 "logprob": round(v, 8),
                 "bytes": _token_bytes(tokenizer, i)}
                for i, v in top
            ],
        })
    return {"content": content}
