# Host-side integration tests

*English | [日本語](./README.ja.md)*

Runs from a **host PC** against a live open-genie-server on a device (over the
REST API), exercises every feature area, and writes a Markdown + JSON report.
If the server dies mid-run, the report records which test it died in, the
request that was in flight, and the last passing test; the remaining tests
are marked ABORTED.

## Setup

On the host PC:

```bash
pip install requests
cp test_config.sample.json test_config.json   # edit paths / toggles
```

On the device: start open-genie-server with one of the sample configs from
[examples/config/](../../examples/config/) (or your own `env_config.json`).

## Run

```bash
python3 run_integration_tests.py --config test_config.json
# override the target address without editing the config:
python3 run_integration_tests.py --config test_config.json --base-url http://192.168.1.2:8080

python3 run_integration_tests.py --list          # list test ids
python3 run_integration_tests.py --only C01,L03  # run a subset
```

Reports land in `./reports/integration_report_<timestamp>.{md,json}`.
Exit code 0 = all green, 1 = failures or server down, 2 = server unreachable
at startup.

## What is covered

| IDs | Area |
|---|---|
| S01-S04 | health, model listing (+`/v1`-less aliases), per-slot status, idle wait |
| C01-C07 | completions: sync/echo/batch/streaming/stop sequences/greedy determinism/`finish_reason` |
| CH01-CH05 | chat: sync/streaming+usage/`enable_thinking=false`/prefix KV cache warmup+hit/function calling round-trip |
| CH06, CH07 | the SDK's prefix cache (`PREFIX_CACHE_BACKEND: "sdk"`): a miss and hits are served; requests longer than a sliding window get right answers and leave the slot working (D10) — **skipped unless a slot uses it**, see below |
| D01 | a mid-stream client disconnect aborts the generation instead of leaving it to run out |
| E01 | OpenAI error envelope: malformed JSON, `n>1`, `stream`+`logprobs`, unknown slot |
| L01-L03 | logprobs (chat + completions) and prompt scoring (lm_eval loglikelihood shape, incl. the disabled→400 gate) |
| P01, P02 | performance policy: one round-trip, then all nine `Genie_PerformancePolicy_t` values plus rejection of an unknown name. Whether a policy changes anything is measured separately by `measure_perf_policy.py`, which reads the SDK's own KPIs and needs `GENIE_PROFILE=true` |
| M01, M02 | model hot-swap (+restore), LoRA apply/release — **config-gated** |
| V01-V07 | VLM: image chat, streaming SSE, stream-vs-sync parity, usage accounting, slot recovery after a disconnect (no abort API, so the generation finishes), video input (every frame counted: two more frames add the same prompt tokens each time, however many frames the spec packs into a step), and the vision budget guard's 400 — **config-gated**; V07 additionally needs the server started with `VLM_VISION_BUDGET_GUARD` on |
| G01-G08 | grammar-constrained decoding: JSON Schema (sync/streaming/repeat), logprobs under masking, regex, EBNF, unsupported-backend rejection, restore — **config-gated**, see below |
| Z01 | final server health |

Feature areas without config (`switch`/`lora`/`vlm`) are reported as SKIP,
never FAIL. Model-dependent behaviors (whether the model actually emits a
tool call, `<think>` handling) pass with a note rather than failing the
server.

## Local dry-run (no device)

`fake_server.py` serves the same FastAPI app against the fake SDK used by
the unit tests — useful for developing the harness itself:

```bash
python3 fake_server.py --port 18080 &
python3 run_integration_tests.py --base-url http://127.0.0.1:18080
```

## Grammar tests (G01-G08)

These tests exercise the bundle's own grammar, which is set per model, so each
grammar kind needs its own model directory. Build them on the target (they are a few KB each — every heavy
asset is referenced by absolute path back into the base bundle):

```bash
adb push setup_grammar_models.py /home/root/
adb shell "cd /home/root && .venv/bin/python3 setup_grammar_models.py \
    --base /home/root/models/qwen3_0_6b-genie-w4a16-qualcomm_sa8775p \
    --out  /home/root/grammar_test"
```

Then set `grammar.enabled: true` in `test_config.json`. Each G0x test switches
the slot to the directory it needs, and G08 switches
`grammar.restore_model_dir` back.

**These tests need a `libGenie.so` that has the grammar backend.** Qualcomm's
prebuilt library does: `GrammarBackend::create` is declared in
`qualla/grammar.hpp` but defined nowhere in the shipped sources, so a library
rebuilt from `examples/Genie/` has no grammar support unless you supply the
backend yourself ([D3](../../docs/QAIRT_VERSIONS.md#d3--a-library-you-rebuild-has-no-grammar)).
Without it every G0x model load fails with `GenieDialog_create failed: -1`
plus `"Grammar backend configured but qualla was built without
ENABLE_GRAMMAR"` in the server log.

**On a stock library G01, G03, G05 and G06 fail**: the output is constrained
correctly but ends with the model's end-of-sequence token as text, an SDK
defect the tests report rather than excuse
([D4](../../docs/QAIRT_VERSIONS.md#d4--grammar-leaks-the-terminal-token-into-the-text)).
**G02 can fail on any library** with a small model: on `qwen3_0_6b` one of its
two prompts gets `{` followed by whitespace until `max_tokens`, which XGrammar's
JSON grammar allows. Measured on stock 2.49.40, 2.50.0 and 2.51.0, and on a
2.51.0 library rebuilt with the backend and the D4 fix (where G01-G08 otherwise
pass).

These tests cover the bundle's grammar only. A per-request grammar
(`response_format`, `structured_outputs`, QAIRT 2.51.0 and later) is not in the
suite yet; the offline suite covers the server side (`tests/test_request_grammar.py`).

## SDK prefix cache tests (CH06, CH07)

They run when a slot uses the SDK's prefix cache (`PREFIX_CACHE_BACKEND: "sdk"`,
QAIRT 2.52+), and are skipped otherwise; every request goes to that slot (set
`sdk_prefix_cache.slot` when several use it). Each asks greedy questions about a
table of code words in the system turn, with a new table (a new cache key) each
time. The first question about a table is never a hit: if its answer is already
wrong, the model cannot read the table and the test is skipped.

- **CH06** checks that a miss and two more requests are served; whether they hit
  shows only in the server log (`sys_prompt_cache: HIT`). Whether they give the
  same answer is only noted: a hit can change the greedy output on some prompts
  ([MANUAL § The SDK's prefix cache](../../docs/MANUAL.md#the-sdks-prefix-cache-qairt-252)).
- **CH07** is for a sliding-window bundle; set `sdk_prefix_cache.window_tokens` to
  its window. It checks
  [D10](../../docs/QAIRT_VERSIONS.md#d10--the-sdks-prefix-cache-saves-a-sliding-window-bundle-wrongly-once-the-window-has-slid):
  a table inside the window asked in a request past it and then briefly, a
  table longer than the window, then that the slot still answers. It checks only
  answers that a library which saves nothing from such a request computes
  without the cache, so a hit that changes the output for other reasons cannot
  fail it. On a bundle compiled for several context lengths, set `past_tokens`
  above the smallest one, so that the long table is also restored past it
  ([D9](../../docs/QAIRT_VERSIONS.md#d9--2530s-prefix-cache-cannot-restore-past-the-smallest-context-length)).
  Every part runs and every failure is reported; CH07 passes only if both
  window cases ran (it is skipped if the model misread either table uncached).

On an SA8255P with QAIRT 2.53.0, CH07 failed with the stock library (Gemma 4 E2B,
window 512: wrong answers, no error) and with a library rebuilt without the D10
fix (also LFM3-1.7B, window 256, context lengths 2048-8192: HTTP 500 on every
request after the long table), and passed with one rebuilt with it.

`rows` (default 25) sets the table size; keep it inside the window. `max_tokens`
(default 48) must leave room for a model that thinks before it answers.
