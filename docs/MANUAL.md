# open-genie-server Manual

*English | [日本語](./MANUAL.ja.md)*

Start with [one slot](../README.md#quick-start), then [select the model or slot](#routing) and send a [chat request](./API.md#post-v1chatcompletions). Check the response's `model` and `usage`. For SDK timing, enable [profiling](#profiling-sdk-side-kpis). See [API.md](./API.md) for all endpoints.

## Table of Contents

1. [Glossary](#glossary) — **HTP, NSP, cDSP and "Hexagon NPU" all name the same silicon at different levels; start here if that is new**
2. [Architecture Overview](#architecture-overview)
3. [SDK Compatibility](#sdk-compatibility) — how many context lengths to export at
    - → [**QAIRT Version Issues**](./QAIRT_VERSIONS.md) — **the SDK defects, per version. Read this before deploying**
4. [Multi Text Slots](#multi-text-slots)
    - → [**Platform Notes**](./PLATFORM_NOTES.md) — **how many NSP cores you may use is licensed per SKU. Read this before assuming a second slot exists**
    - [Loading two models at once](#loading-two-models-at-once) — **read this before configuring a second slot**
    - [More slots than cores buys nothing](#more-slots-than-cores-buys-nothing) — **read this before configuring a third**
5. [Configuration (env_config.json)](#configuration-env_configjson)
6. [Starting the Server](#starting-the-server)
7. [Running on Android](#running-on-android) — what a non-OE-Linux target changes
8. [Chat Template Selection Rules](#chat-template-selection-rules)
9. [Prefix KV Cache](#prefix-kv-cache)
10. [Grammar-Constrained Decoding](#grammar-constrained-decoding)
11. [Profiling (SDK-side KPIs)](#profiling-sdk-side-kpis)
12. [VLM (Multimodal) Support](#vlm-multimodal-support)
13. [Feature dependencies](#feature-dependencies) and [token counting](#token-counting)
14. [Logprobs](#logprobs) — generated-token logprobs and prompt scoring
15. [Open WebUI](#open-webui)
16. [Switching Models and LoRA](#switching-models-and-lora)
17. [Integration Testing](#integration-testing)
18. [lm_eval Integration](#lm_eval-integration)
19. [Performance policy](#performance-policy)
20. [Benchmarking](#benchmarking)
21. [Troubleshooting](#troubleshooting)
22. [Limitations](#limitations)

**The endpoint reference lives in [API.md](./API.md)** — every request and
response shape, the status codes, and the error envelope.

---

## Glossary

Qualcomm's stack names one piece of hardware three ways, and this document uses all three because the SDK, the config files and the device paths do. They are not synonyms for each other at the same level. The "Hexagon NPU" of the README is the outward name for that same silicon; the **NPU** and **Hexagon** rows say how it lines up with the three:

| Term | What it means here |
|---|---|
| **HTP** | Hexagon Tensor Processor — the accelerator, and the name of the QNN **backend** that drives it. Everything named after it is backend machinery: `libQnnHtp.so`, `htp_backend_ext_config.json`, `QnnHtp.poll`. "The HTP" is the *kind* of processor, not a particular one. |
| **NSP** | **One HTP device** — one core. A dual-NSP SoC has two of them. Used when counting cores or talking about which one a model lands on. |
| **cDSP0 / cDSP1** | The same cores under their OS-level names, which is how they appear in device paths (`/dsp/image/dsp/cdsp0`). Qualcomm's own docs write "CDSP/NSP ID" and "CDSP0/NSP0" — **cDSP*n* and NSP*n* are the same core**. Lowercase `cdsp0` in this document is always a literal device path, never a slot name — slots are named for their role (see **slot** below). |
| **`device_id`** | The number that selects which one: `0` = cDSP0/NSP0, `1` = cDSP1/NSP1. It is the QNN HTP backend's `devices[0].device_id`, and it is the only thing that actually decides placement. |
| **NPU** | Neural Processing Unit — the generic industry word for this class of accelerator. Qualcomm's marketing name for the silicon above is the **Hexagon NPU**, and that is the sense in which the README uses it: "runs on a Hexagon NPU" means "runs on the HTP, through the QNN HTP backend, on one of its NSP cores". It is a *product* name, not a level in the stack — no config key, log line or device path is named after it. Prefer HTP / NSP / cDSP whenever you need to be precise about which. |
| **Hexagon** | The Qualcomm DSP architecture the whole family is built on, and the token you see in version strings and paths: `HEXAGON_VERSION: "v73"`, `lib/hexagon-v73/unsigned` in `ADSP_LIBRARY_PATH`. "Hexagon *NPU*" is the accelerator; "Hexagon *v73*" is the instruction-set version of the DSP cores in it. The two are not interchangeable. |
| **slot** | **This server's own concept**, not a Qualcomm term: one resident model plus its `GenieDialog` handle, its lock, and its KV state. A slot's `name` is a logical address clients use (e.g. `chat`, `tool_call`, `vision`); `device_id` pins it to a physical core. |

The rest is Qualcomm's or ours:

| Term | What it means here |
|---|---|
| **QAIRT** | Qualcomm AI Runtime — the SDK this server links against. Supplies QNN and Genie. |
| **Genie** | The QAIRT C API for running LLMs (`libGenie.so`): `GenieDialog_*` for text, `GenieNode_*`/`GeniePipeline_*` for multimodal. |
| **`GenieDialog`** | One Genie conversation handle: a loaded model, its KV cache, and its sampler. One per slot. |
| **qualla** | The layer inside `libGenie.so` between the Genie C API and the QNN backend. Appears in SDK log lines and error messages. |
| **model bundle** | A directory holding a model compiled for the device: `genie_config.json`, the `.bin` context binaries, the tokenizer, and the HTP backend extension config. What `model_root` points at. |
| **`ctx-bin`** | A pre-compiled QNN context binary — the `.bin` files in a bundle. Compiled for one SoC and one context length; not portable between them. |
| **context length (CL)** | The token window a bundle was compiled for. A bundle may carry several compiled variants; the request picks the smallest it fits in. |
| **prefill / decode** | The two phases of a generation: prefill processes the whole prompt at once, decode emits one token at a time. They have very different speed characteristics, so measurements separate them. |
| **TTFT** | Time To First Token — wall time from request to the first emitted token. In practice, prefill. |
| **KV cache** | The attention key/value state a `GenieDialog` accumulates. Its size bounds how much context a slot has left. |
| **prefix cache** | This server's reuse of a KV cache for a repeated prompt prefix (typically a system prompt), so the same prefill is not paid twice. |
| **hot-swap** | Replacing the model in a slot at runtime via `POST /v1/models/switch`, without restarting the server. |
| **co-residency** | Keeping two models loaded at once on the same device. Whether it fits is not predictable from any number you can read off the bundles — it depends on how they were exported, and it must be measured. See [Loading two models at once](#loading-two-models-at-once). |
| **w4a16** | A quantization scheme: 4-bit weights, 16-bit activations. Describes how a bundle was compiled. |
| **LoRA** | A small adapter applied on top of a loaded model to change its behaviour without loading a different one. |
| **VLM** | Vision-Language Model — a model that takes images as well as text. Runs through Genie's composable pipeline rather than `GenieDialog`, which is why VLM slots are configured separately. |
| **GVM** | Guest VM — the target runs as a guest under a hypervisor rather than on bare metal. Relevant because some device-level controls do not reach the hardware from inside one. |

## Architecture Overview

The `genie-server` command and `genie-server.py` launcher start the same package in `src/genie_server/`. The request path depends on the input.

```text
app.py → SlotManager → text slot → engine.py → GenieDialog
                     → VLM slot  → vlm.py    → GeniePipeline
```

| Module | Role |
|---|---|
| `genie_server/config.py` | `env_config.json` parsing, process-environment setup |
| `genie_server/capi.py` | ctypes bindings for the GenieDialog C API (`GenieLib`) + SDK constants |
| `genie_server/templates.py` | chat-template rendering (chatml/qwen3_5/llama3/llama2/gemma/gemma4), prefix splitting, `/no_think` |
| `genie_server/tool_parser.py` | the streaming parser shared by the tool-call dialects: separates text, reasoning and calls |
| `genie_server/tools.py` | OpenAI `tools` (function calling), Hermes dialect: prompt rendering, call parsing, marker recovery |
| `genie_server/tool_formats.py` | the registry of tool-call dialects (Hermes, gemma4, Qwen3.5's XML) and which one a slot uses |
| `genie_server/slots.py` | `Slot`/`SlotManager`: model loading, request routing, hot-swap |
| `genie_server/prefix_cache.py` | on-disk KV-cache snapshots |
| `genie_server/engine.py` | the generation engine: lock, watchdog, SDK params, prefix cache, `finish_reason` |
| `genie_server/vlm.py` | `VLMSlot`, image/video requests and `GeniePipeline` execution |
| `genie_server/genie_node.py` | ctypes bindings for the `GenieNode`/`GeniePipeline` composable pipeline API |
| `genie_server/vlm_layout.py` | VLM bundle layout auto-read (node configs, connections, static tensors) |
| `genie_server/vlm_specs/` | per-VLM-family specs (preprocessing, node topology defaults, prompt template) |
| `genie_server/logprobs.py` | native logprobs, custom sampling and prompt scoring |
| `genie_server/protocol.py` | OpenAI wire-format builders and the error envelope |
| `genie_server/app.py` | all FastAPI routes (`create_app`) |
| `genie_server/bootstrap.py` / `asgi.py` | startup wiring / uvicorn entry point |
| `tests/` | offline test suite (`FakeGenieLib` — runs without an NPU or `libGenie.so`) |

- Configure at least one text or VLM slot. Omitting `TEXT_SLOTS` gives a VLM-only server. If you omit names, the first text slot is `slot0` and the first VLM slot is `vlm0`. Each text slot has its own `GenieDialog`, lock, tokenizer, template and LoRA state.
- Inference uses an explicit `slot` first, then matches `model`. Unmatched names such as `genie-local` use the first slot of the appropriate kind. See [Routing](#routing) for management operations.
- Inference, parameter changes, LoRA operations, and model switching within a slot are all serialized by **that slot's own** `threading.Lock`. **Operations on other slots are never blocked** — a 2-NSP configuration can genuinely process two requests at once.
- Send conversation history in `messages`. Each text query starts with `GenieDialog_reset`. Each VLM request resets its pipeline and supports a single turn.
- Streaming uses a worker thread and an `asyncio.Queue`. A stream disconnect cancels queued work on either kind of slot.
- **Text** — A disconnect during an active query signals `GenieDialog_signal(ACTION_ABORT)`. The watchdog starts after the slot lock is acquired, before reset and prefix restore. A watchdog abort returns HTTP 504 or a stream error followed by `[DONE]` without a success chunk.
- **VLM** — Once `GeniePipeline_execute` starts, a disconnect or HTTP timeout leaves it running with the slot lock held until it returns. The text watchdog does not run on this path.

## SDK Compatibility

open-genie-server is a thin client of `libGenie.so`. Its behaviour — and its
failure modes — therefore depend on which QAIRT SDK build you run it against.

> [!IMPORTANT]
> **The known SDK defects, which build carries each of them, how to test your own
> SDK, and how to choose between a stock and a rebuilt library are collected in
> [QAIRT Version Issues](./QAIRT_VERSIONS.md).** Read that page before you pick
> an SDK build or decide how to export a model. In short:
>
> - **2.53.0.261127** needs this server's 1.10.0 or later to be recognised. It
>   adds the SDK's prefix cache for linear-attention bundles (Qwen3.5), but its
>   stock library writes past a KV buffer on a split bundle whose parts pass
>   `hidden_states` (a Qwen3.5 bundle answers differently after a reset, two
>   LFM3 bundles crash while loading;
>   [D8](./QAIRT_VERSIONS.md#d8--2530-writes-past-a-kv-buffer-on-some-split-bundles)),
>   and its prefix cache cannot restore a prefix longer than the smallest
>   context length of a bundle compiled for several
>   ([D9](./QAIRT_VERSIONS.md#d9--2530s-prefix-cache-cannot-restore-past-the-smallest-context-length))
>   and, on a sliding-window bundle, an entry it saves from a request longer
>   than the window is wrong ([D10](./QAIRT_VERSIONS.md#d10--the-sdks-prefix-cache-saves-a-sliding-window-bundle-wrongly-once-the-window-has-slid)).
>   On a bundle with per-layer embeddings (Gemma 4) hits on it can answer wrong
>   ([D11](./QAIRT_VERSIONS.md#d11--a-hit-on-the-sdks-prefix-cache-uses-the-wrong-per-layer-embeddings)).
> - **2.52.0.261104 is the build we recommend**, with this server's 1.9.0 or
>   later. On top of what 2.51.0 fixes, it saves and restores a long prefix on a
>   sliding-window bundle (Gemma 4) correctly. It still leaks grammar's terminal
>   token, and a concat-format sliding-window group (LFM3-style bundles) still
>   goes wrong past that group's context length. On those bundles a request
>   that ends on a stop sequence also leaves the slot failing every later
>   request until it is reloaded
>   ([D7](./QAIRT_VERSIONS.md#d7--a-stop-sequence-breaks-a-sliding-window-dialog-on-the-batching-scheduler)).
> - **2.51.0.260929 fixes the slot wedge and the other two reset defects.** A
>   stock 2.51.0 library is a reasonable default, and it has grammar, including
>   the new per-request grammar. It still leaks grammar's terminal token, and
>   it still cannot save and restore a long prefix on a sliding-window bundle
>   (Gemma 4).
> - A **stock 2.49.x or 2.50.x library wedges a slot** when `prompt_tokens + max_tokens`
>   crosses `context_length − AR_N`. The request that does it returns 200 and
>   looks fine; every request after it on that slot fails until the model is
>   reloaded. **This server does not guard against it.**
> - **Exporting at a single context length does not remove that** — it only
>   raises the budget from 384 to 3968 on a `[4096]` / AR-128 bundle.
> - **On 2.49.x and 2.50.x, rebuilding the library fixes it but loses
>   grammar-constrained decoding.** Those SDKs supply no build that has both.
> - **2.49.1.260821 is newer than 2.49.40.260810** despite the smaller number,
>   and fixes none of the above.
> - **2.50.0.260828 fixes none of it either**, though it is a drop-in swap —
>   byte-identical public headers and the same 118 exports. Note that this
>   server's integration suite passes on a **stock** 2.50.0: it runs on a
>   single-context bundle whose budget nothing in it approaches, so a green
>   suite says nothing about the wedge.

**Verified against:** QAIRT **2.49.40.260810**, **2.49.1.260821**,
**2.50.0.260828**, **2.51.0.260929** and **2.52.0.261104**,
`aarch64-oe-linux-gcc11.2`, on an SA8255P board, with Qwen3 w4a16 context
binaries (`qwen3_0_6b`, `qwen3_4b_instruct_2507`); and **2.48.40.260702**,
`aarch64-android`, on the Android guest of the same board
([Running on Android](#running-on-android)). **2.48 and 2.51.0 carry none of the
three reset defects** — they arrived with 2.49's scheduler and were fixed in
2.51.0 — so those are the builds here on which a stock library is not a
liability. Bundles exported with 2.49.40 run on the 2.51.0 runtime unchanged,
and bundles exported with 2.51.0 on the 2.52.0 runtime.

The rest of this section is about an export choice that is *not* a defect: how
many context lengths to compile into a bundle.

### What several context lengths buy you

Compiling at several context lengths is not just the thing that exposes the
wedge. **The SDK runs the smallest compiled variant a request fits in, and a
smaller variant decodes faster.** A single-context-length bundle pays the
full-context rate from its first token.

Measured on the board, streaming so that prefill (TTFT) and the per-token decode
rate are separated, 120-token generations, median of three:

`qwen3_0_6b` — `context_lengths: [512, 1024, 4096]`:

| prompt | + generated | active CL | TTFT | decode |
|---:|---:|---|---:|---:|
| 34 | 154 | **512** | 82 ms | **68.91 tok/s** |
| 378 | 498 | **512** | 169 ms | **68.84 tok/s** |
| 548 | 668 | **1024** | 253 ms | **59.66 tok/s** |
| 807 | 927 | **1024** | 344 ms | **59.87 tok/s** |
| 980 | 1100 | 4096 | 424 ms | 35.85 tok/s |
| 1754 | 1874 | 4096 | 831 ms | 29.29 tok/s |
| 3903 | 4023 | 4096 | 2017 ms | 29.31 tok/s |

`qwen3_1_7b` — `context_lengths: [4096]`:

| prompt | TTFT | decode |
|---:|---:|---:|
| 33 | 141 ms | **20.49 tok/s** |
| 377 | 330 ms | **20.44 tok/s** |
| 1754 | 1319 ms | **20.42 tok/s** |
| 3904 | 2853 ms | **20.44 tok/s** |

The multi-context-length bundle holds a plateau per variant and steps down at
each boundary — **2.35x between its best and worst**. The single-context-length
bundle moves 0.3% across a prompt range of 33 to 3904 tokens.

The two models are different sizes, so read the shape, not the absolute rates.
The 0.6B also varies within its 4096 variant (35.9 → 29.3) as `n_past` grows;
the 1.7B does not, because weight traffic dominates its decode and the KV
contribution is buried. That difference is why the step pattern, not the drift,
is the thing to read.

So the trade-off is:

| | several context lengths | one context length |
|---|---|---|
| decode on short requests | **faster** (2.35x here) | pays the full-context rate always |
| memory | one set of buffers per variant | one set |
| slot wedge budget on a stock library | **384 tokens** | **3968** — raised, not removed |
| as the *first* of two resident models | leaves less room | leaves more |

Short conversations on a **fixed** library are the case where several context
lengths is the better export; on a stock library they are also the case that
reaches the wedge in a few hundred tokens. Everything else points the other way —
see [Choosing a library](./QAIRT_VERSIONS.md#choosing-a-library).

## Multi Text Slots

On a target with more than one *usable* Hexagon NSP core, setting `TEXT_SLOTS` in `env_config.json` keeps an independent model resident on each NSP core, so requests to different slots are processed concurrently instead of queueing behind one lock.

A slot is a dialog, not a core. Two slots may name the same `device_id`, and both load and answer independently — but only the cores give you concurrency, so slots past the core count queue rather than overlap. See [More slots than cores buys nothing](#more-slots-than-cores-buys-nothing) before adding a third.

> [!IMPORTANT]
> **Two cores is not a property of the SoC's part number.** How many you may
> use is gated by your SKU's licence, so an otherwise identical board may
> expose one — in which case nothing in this section applies to it, and a slot
> at `device_id: 1` has nothing to bind to. The measurements below come from
> one machine whose guest was also given more memory than the image it started
> from. See [Platform Notes](./PLATFORM_NOTES.md) before reading any number
> here as a specification.

**What that is worth, measured** on the bench in [Platform Notes](./PLATFORM_NOTES.md). Two slots, the same `qwen3_0_6b` w4a16 on cdsp0 and cdsp1, 8 identical chat requests (SA8255P, QAIRT 2.49):

| | wall clock | vs. serial |
|---|---|---|
| one at a time, one slot | 8.06 s | — |
| two at a time, **same** slot | 8.09 s | 1.00× — the slot lock serializes them, as designed |
| two at a time, **one per slot** | 6.13 s | **1.31×** |

So the slots really do overlap — the same-slot row is the control, and it shows
no gain at all — but a second NSP buys about a third more throughput, not
double. Per-request latency rises from 1.0 s to 1.5 s while both are busy. The
ratio held at 1.33× with longer generations, at 1.38× with the two slots pinned
to disjoint CPU masks (`0x30` / `0xc0` instead of both inheriting `0xe0`), and
at 1.31× again with `poll: false`, which drops the server's CPU use from ~260%
to ~12% (see [`QnnHtp.poll`](#qnnhtppoll-costs-260-cpu-and-buys-nothing-here)).
Host CPU is therefore not the ceiling; the two NSPs share something below the
API, memory bandwidth being the obvious candidate.

**Where the missing throughput goes.** Splitting each request into prefill
(time to first token) and decode (the rest) shows the two halves behave
completely differently under concurrency — `qwen3_0_6b`, 64 generated tokens,
median of 5:

| prompt tokens | | TTFT | prefill | decode |
|---|---|---|---|---|
| 33 | solo | 0.048 s | 686 tok/s | 68.7 tok/s |
| 33 | both slots busy | 0.058 s | 570 tok/s | 44.1 tok/s |
| 121 | solo | 0.053 s | 2263 tok/s | 68.8 tok/s |
| 121 | both slots busy | 0.065 s | 1863 tok/s | 44.1 tok/s |
| 249 | solo | 0.093 s | 2668 tok/s | 69.1 tok/s |
| 249 | both slots busy | 0.110 s | 2264 tok/s | 43.9 tok/s |

Under concurrency each slot keeps **83-85% of its prefill rate but only 64% of
its decode rate**, at every prompt length. That is the signature of a memory
bandwidth limit: prefill reuses each weight across all prompt positions
(compute-bound), while decode streams the entire weight set for every single
token (bandwidth-bound), so two decoders contend and two prefills mostly do
not. Back of the envelope: ~0.3 GB of 4-bit weights per token at 68.7 tok/s is
~21 GB/s for one slot, and the pair tops out around ~26 GB/s.

It predicts the end-to-end numbers: 2 × 0.64 = 1.28× for a decode-dominated
workload (measured 1.31×) and 2 × 0.83 = 1.66× for a prefill-dominated one.
Testing that prediction directly — a 249-token prompt with `max_tokens: 1` —
gives **1.64×**.

**So the shape of your workload decides what a second slot is worth.** Long
prompts and short answers (classification, extraction, scoring, RAG re-ranking)
scale close to 1.6×. Chat-style short prompts and long answers scale ~1.3×.
`tests/integration/measure_ttft_tps.py` reproduces the table.

Size a deployment on ~1.3×, and treat the second slot primarily as a way to
keep two *different* models resident (or to stop one long request from
blocking every other client) rather than as a throughput doubling.

```json
{
  "QAIRT_SDK_ROOT": "/home/root/qairt/2.51.0.260929",
  "HEXAGON_VERSION": "v73",
  "MODELS_BASE_DIR": "/home/root/models",
  "PREFIX_CACHE_DIR": "/home/root/prefix_cache",
  "TEXT_SLOTS": [
    {"name": "tool_call", "device_id": 0, "model_root": "qwen3_0_6b-genie-w4a16-qualcomm_sa8775p"},
    {"name": "chat", "device_id": 1, "model_root": "qwen3_4b_instruct_2507-genie-w4a16-qualcomm_sa8775p"}
  ]
}
```

- `name`: the slot's logical identifier (used for routing and logs; e.g. `tool_call`, `chat`). Referenced by `POST /v1/models/switch`'s `slot` field and the `?slot=`/`?model=` query params.
- `device_id`: the QNN HTP backend's `devices[0].device_id` (0 = cDSP0, 1 = cDSP1, ...). SA8255P is `dsp_arch: v73`.
- `model_root`: the model directory (containing `genie_config.json`) this slot loads at startup.

> **Two slots do not always fit.** Whether the configuration above starts at all
> depends on which model each slot loads and, crucially, on their **load order** in the
> array — for example, with the bundles measured below, a smaller model (such as 0.6B)
> must load first if paired with 4B, whereas single-CL 1.7B → single-CL 1.7B fits while
> 1.7B → 4B or 4B → 0.6B fails with `err 1002` at startup.
> Read the next subsection before settling on a two-slot config.

### Loading two models at once

Configuring a second slot — two `TEXT_SLOTS` entries, or `TEXT_SLOTS` plus
`VLM_SLOTS` — can fail at startup with:

```
[ERROR] "Could not create context from binary for context index = N : err 1002"
[ERROR] Startup failed: GenieDialog_create failed: -1
```

`err 1002` is `QNN_COMMON_ERROR_MEM_ALLOC`, so it reads as "the DSP ran out of
memory". It is not: the allocation that fails is a **host-side mapping** of a
context's weights, against a budget that is not DSP memory and not guest memory
([Platform Notes](./PLATFORM_NOTES.md#where-the-err-1002-budget-actually-lives)).
The first slot loads fine; the second one fails partway through creating its
contexts. **The server cannot predict this** — there is no API that reports the
budget, so the failure surfaces only when you try the combination.

Everything below was measured on one board (SA8255P / dual NSP / 12.3 GB,
QAIRT 2.49.40.260810, `libGenie.so` with the `0001`+`0003` patches). Treat the
specific model sizes as illustrative of the shape of the limit, not as portable
numbers.

> **The limit moves with how the bundle was exported, not just with the model.**
> Two of these models were later re-exported at a single context length, and
> pairs that had failed began to load. Both tables are kept below, and which
> bundle each row was measured on is stated. Do not carry a row over to a bundle
> it was not measured on.

#### What is established

**Load order decides it, for two text models.** Nine startup configurations
were run against bundles compiled at **three context lengths each**
(`context_lengths: [512, 1024, 4096]`); the same pair of models succeeds or
fails depending only on which one is created first:

| Loaded first → second | `device_id` | Total params | Result |
|---|---|---|---|
| 0.6B → 0.6B | 0, 1 | 1.2B | OK |
| 0.6B → 0.6B | 0, **0** | 1.2B | **err 1002** |
| 0.6B → 1.7B | 0, 1 | 2.3B | OK |
| **1.7B** → 0.6B | 0, 1 | 2.3B | **err 1002** |
| 0.6B → 1.7B | **1, 0** | 2.3B | OK |
| 1.7B → 1.7B | 0, 1 | 3.4B | **err 1002** |
| **4B** → 0.6B | 1, 0 | 4.6B | **err 1002** |
| 0.6B → **4B** | 0, 1 | 4.6B | OK |
| **1.7B** → 4B | 0, 1 | 5.7B | **err 1002** |

Read together these give four statements that hold across every run:

1. **Total size is not the criterion.** 0.6B + 4B (4.6B) loads; 1.7B + 1.7B
   (3.4B) does not. The larger pair is the one that works.
2. **`device_id` is not the criterion.** Swapping which NSP each model is
   pinned to changes nothing (rows 3 and 5 are the same pair on opposite
   cores, both OK). Pinning selects a core; it does not partition a budget.
3. **What the *first* model is decides the outcome.** Every configuration that
   loaded a 0.6B first succeeded, and every configuration that loaded anything
   larger first failed — whatever the second model was. **On these bundles** the
   threshold lay somewhere between 0.6B and 1.7B; only three model sizes were
   tried, so it was not pinned down further. **The threshold is not a property
   of the model alone — see the next table.**
4. **The second model must go on the other NSP — on these bundles.** The one same-device
   configuration in the table failed, and because it also loaded the *same*
   model twice — the generated HTP extension config carries
   `"context": {"weight_sharing_enabled": true}` — a weight-sharing conflict
   was initially not excluded as the cause. **It has since been excluded.**
   Re-run with two *different* models, from a power cycle: 0.6B then 1.7B at
   `device_id` 0 and **0** fails at `context index = 2 : err 1002`, and the
   same pair at 0 and **1** loads and answers on both slots. The second
   model's allocation sequence is byte-identical in the two runs
   (276,431,360 across 8 buffers); the only difference is the `device_id`. So
   this is a per-core limit, not weight sharing. With the multi-context-length 0.6B
   loaded first, a second 0.6B and a 1.7B fail alike on one core. For two
   multi-context-length 0.6Bs, the failure was traced to fragmentation of that
   core's 4 GiB IOVA window (see [Platform Notes](./PLATFORM_NOTES.md#where-the-err-1002-budget-actually-lives)),
   and the 0.6B + 1.7B failure is consistent with the same cause.
   **A per-core limit is not "one model per core":**
   a 0.6B exported at a single context length of 1024 puts four on one core, so
   how many fit moves with the export exactly as the threshold in statement 3
   does — see [How many slots of one small model fit](#how-many-slots-of-one-small-model-fit-and-what-each-costs).

**A single-context-length export raises the threshold.** The 1.7B and the 4B
were later re-exported at one context length (`context_lengths: [4096]`, and
with a newer export toolchain: QAIRT 2.45.0 → 2.49.0). The 0.6B was left as it
was. Re-running the same startup configurations:

| Loaded first → second | first bundle | second bundle | Total params | Before | Now |
|---|---|---|---|---|---|
| 0.6B → 0.6B | multi-CL | multi-CL | 1.2B | OK | OK |
| 0.6B → 1.7B | multi-CL | single-CL | 2.3B | OK | OK |
| 0.6B → 4B | multi-CL | single-CL | 4.6B | OK | OK |
| **1.7B → 0.6B** | **single-CL** | multi-CL | 2.3B | **err 1002** | **OK** |
| **1.7B → 1.7B** | **single-CL** | single-CL | 3.4B | **err 1002** | **OK** |
| 1.7B → 4B | single-CL | single-CL | 5.7B | err 1002 | err 1002 |
| 4B → 0.6B | single-CL | multi-CL | 4.6B | err 1002 | err 1002 |

The rule keeps its shape — a bigger first model leaves room for less — but the
threshold moved. Where it used to be "the first model must be the 0.6B", it is
now:

- first model 0.6B → a 4B fits alongside it
- first model 1.7B → up to a 1.7B fits; a 4B does not
- first model 4B → nothing fits, not even a 0.6B

The two rows that changed are exactly the two where the re-exported 1.7B is
loaded first, which is consistent with a single-context-length bundle reserving
less as the first model. **It is not proof.** The re-export changed the toolchain
version as well as the context-length count, the 4B went single-context-length
too and still cannot be first, and `Allocated total size` for the 1.7B went *up*
slightly across the change (264 MB → 276 MB) while the behaviour improved. A
bundle exported at one context length also [raises the slot-wedge
budget](./QAIRT_VERSIONS.md#a-single-context-length-raises-the-budget-but-does-not-remove-the-defect),
so there is reason to prefer one regardless.

**Verified working, not just loading:** with two single-context-length 1.7Bs
resident, both slots answer, routing by `"slot"` is correct, and two concurrent
requests finish in 8.32 s against 5.90 s for one alone — 1.42x, in line with the
[parallelism measurement](#multi-text-slots).

**It is not host memory, and not fragmentation** — at least for two text
models. At the moment of failure:

```
/proc/buddyinfo order-10 = 993 free 4 MB blocks  (~4 GB contiguous)
MemAvailable  12.29 GB / 12.66 GB
CmaFree       95 MB / CmaTotal 100 MB            (CMA untouched)
```

A 276 MB allocation failed with 4 GB of contiguous memory free. This was also
re-tested on a **freshly rebooted** board — where 4 MB blocks are ~18× more
plentiful (2818 vs 156 after a long test session) — and the same pair failed at
the same point. So the exhausted resource is outside the Linux guest (the
hypervisor's SMMU page-table pool or context-bank IOVA space, not cDSP RAM —
see [Platform Notes](./PLATFORM_NOTES.md#where-the-err-1002-budget-actually-lives)).

**Large models do consume real host memory, though.** Loaded alone:

| Model alone | `MemAvailable` | order-10 blocks |
|---|---|---|
| 0.6B text | 12.27 GB | 179 |
| 1.7B text | 12.29 GB | 993 |
| **4B text** | **7.87 GB** | **0** |
| **~4B VLM** | **6.91 GB** | **15** |

The 4B-class models take 4–5 GB that is *not* reclaimable and drain the
large-block pool, while the small ones cost nothing measurable. None of it
shows up in the server process's RSS (170 MB with the VLM loaded) because the
allocations come from DMA-BUF. So for a 4B-class pair, host exhaustion is a
plausible contributor even though it demonstrably is not the cause for the
small-model pairs.

**A text model and a ~4B VLM do co-exist — if the text bundle is
single-context-length and the two sit on different cores.** This is a reversal:
with multi-context-length text bundles the pair failed in either order, with or
without the positional-encoding validator flags cleared, and that is still true
today. Re-running it with the 0.6B re-exported at one context length:

| Text bundle | `SLOT_LOAD_ORDER` | text `device_id` | VLM `device_id` | Result |
|---|---|---|---|---|
| **single-CL `[4096]`** | `text-first` | 0 | 1 | **OK — both slots ready, both answer** |
| **single-CL `[4096]`** | `vlm-first` | 0 | 1 | **OK** |
| single-CL `[4096]` | `text-first` | 0 | **0** | `err 1002` at context index 1 |
| multi-CL `[512,1024,4096]` | `text-first` | 0 | 1 | `err 1002` at context index 3 |

Load order does not matter here; **a different `device_id` does**, which is the
same same-core rule the two-text-model table shows. Verified working, not just
loading: four interleaved text/VLM rounds and one concurrent pair, all correct.

**This is the controlled comparison the section below used to be missing.** The
0.6B exists in both bundle shapes, so everything except the context-length count
is held constant — same VLM, same cores, same order, same library, same board
session — and the outcome flips. Better still, the two text bundles allocate
*byte-identical* amounts:

```
single-CL 0.6B :  Allocated total size = 275120640 across 3 buffers  -> VLM loads
multi-CL  0.6B :  Allocated total size = 275120640 across 3 buffers  -> err 1002
```

The VLM's own sequence is identical in both runs too (348,520,576 across 8
buffers). So **whatever `err 1002` is counting, it is not the bytes that log
line reports** — it grows with the number of context-length variants in the
bundle (two graphs versus six here). That also means it is not something you
can read off a bundle's size.

**The mechanism has since been traced, and one step of the reading above was
wrong** *(corrected)*: the multi-context-length bundle does not create more QNN
contexts. It creates the same two, with more graphs inside them. What the
graphs add is mapped memory that the log line leaves out — each graph's I/O
tensors, spill-fill and op data, and, while a context loads, one I/O buffer as
large as all of them together. The budgets `err 1002` runs into count exactly
that: how much a slot maps, and where in the DSP's address space it has to go.
So the same total in the log line can leave different room behind it. Which of
the two budgets this particular pair ran into was not measured. What the
budgets are, and why they are a property of how the board was integrated rather
than of the SoC, is in
[Platform Notes](./PLATFORM_NOTES.md#where-the-err-1002-budget-actually-lives).

> **Measure this only on the first startup after a power cycle.** A failed
> startup does not clean up the device — the log fills with
> `Failed to deregister opPackages ... err 6020` and
> `Failed to teardown transport layer: 1004`, once per pdId — and later attempts
> do worse. The same configuration that succeeded first after a power cycle
> failed at context index 1 once two failed startups had accumulated behind it.
> Every row above was taken as the first startup after a power cycle.

See [Slot creation order](#slot-creation-order-slot_load_order) and
[`examples/config/env_config.text-vlm.sample.json`](../examples/config/env_config.text-vlm.sample.json).

#### How many slots of one small model fit, and what each costs

The tables above pair *different* models. Sweeping *one* small model across
slot counts isolates the load-order rule from everything else, because the
model and the per-slot cost are then held equal and only the arrangement
varies. Fourteen startup configurations of a `qwen3_0_6b` bundle exported at a
single context length of 1024, `(cdsp0 count) + (cdsp1 count)`, one restart
each:

| Slots | Core that loads first | Total | Ready | Result |
|---|---|---|---|---|
| 4+0 | cdsp0 | 4 | 4 | OK |
| 5+0, 6+0 | cdsp0 | 5, 6 | 4 | `err 1002` |
| 0+4 | cdsp1 | 4 | 4 | OK |
| 0+5 | cdsp1 | 5 | 4 | `err 1002` |
| 4+1 | cdsp0 | 5 | 5 | OK |
| 1+5, 2+4, 3+3, 4+2 | cdsp0 | 6 | 6 | OK |
| 4+3, 4+4 | cdsp0 | 7, 8 | 6 | `err 1002` |
| **5+1** | **cdsp0** | 6 | **4** | **`err 1002`** |
| **5+1** | **cdsp1** | 6 | **6** | **OK** |

Every row follows one rule: **at most six slots in total, and at most four on
whichever core creates a context first.**

The last two rows are the same configuration — five slots on cdsp0, one on
cdsp1 — differing only in which entry comes first in `TEXT_SLOTS`. Put the
cdsp0 entries first and the fifth one fails; put the cdsp1 entry first and
cdsp0 takes all five. So the four-slot cap is not a property of a core. It
follows whichever core is loaded first, which is the same rule the two-model
tables show, with the model held constant so only order can explain it.

Note that 4+0 works here while the two-model table above has two 0.6B on one
core failing. Those were multi-context-length bundles; this one is single-CL at
1024. The threshold moves with the export, as that section says — do not carry
a row across bundles.

**What a slot costs is measurable, before it fails.** The allocations are
DMA-BUF, so they are absent from RSS but they *are* mapped: the `/dmabuf:` lines
in `/proc/<server pid>/maps`. Sum their `Size` — not their `Rss`, which totals a
few tens of kB because the CPU never touches them:

```sh
pid=$(pgrep -f genie-server)
awk '/dmabuf/ {split($1,a,"-"); t += strtonum("0x" a[2]) - strtonum("0x" a[1])}
     END {print t/1048576 " MB"}' /proc/$pid/maps
```

For the bundle above that is **924 MB per slot**, in six large mappings and a
few small ones — and the `Allocated total size` the libGenie log prints
(98,173,440 bytes here) covers only the I/O buffers libGenie allocates: three
of them here, one 93 MiB mapping among those six and two small ones.
*(Corrected: an earlier revision called it one of the six.)* Do not read that
log line as what a model costs.

Every size class scales strictly with the slot count (3 slots 2,773 MB, 4 slots
3,698 MB, 6 slots 5,548 MB), so nothing is shared between slots, weights
included. Two slots on the same model directory cost exactly twice one.

This measures demand, not the budget. On its own it does not predict
`err 1002` — load order changes the answer at a fixed byte total — but it does
tell you what a candidate model will ask for before you try the combination.

The budgets themselves are no longer invisible. On the bench these numbers come
from there are two. A fixed page-table pool caps how much all slots map
together — **2,048 KB per slot of this bundle**, which makes the six-slot
ceiling above arithmetic rather than an empirical surprise. And each DSP
protection domain has its own address space, which, together with the budget
that spreads contexts over domains, explains the load-order reversal.
*(Corrected: an earlier revision said the pool is charged 1 unit per QNN
context. It is charged by how much is mapped; one unit per context held for
this bundle only.)* Both are platform-integration properties, so they live in
[Platform Notes](./PLATFORM_NOTES.md#where-the-err-1002-budget-actually-lives).

> The sweep itself was run without power cycling between configurations, but six
> of these rows were then re-measured **one power cycle per configuration**, the
> protocol the rest of this section uses — 4+0, 5+0, 4+2, 4+3 and both
> orderings of 5+1. Verdict, ready count and dmabuf total all matched, so the
> counts are not depressed by accumulated state, and the load-order reversal
> holds when each half is its own first startup after its own power cycle.
>
> That agreement is evidence about **demand**: the dmabuf totals a sweep with
> eight failures behind it reports match a run power-cycled before every
> configuration, to the megabyte. It is **not** evidence that a failed startup
> leaves nothing held — the budget the allocation runs into is accounted
> elsewhere and is *not* returned. See the corrected guidance below.

#### What is not established

- **There is no formula.** None of parameter count, on-disk size, total size,
  or `Allocated total size` from the libGenie log predicts the outcome. The log
  line in particular is misleading: it reports 262 MB for the 0.6B and 264 MB
  for the 1.7B — nearly identical — for models that behave completely
  differently as the first load. It counts I/O buffers, not weights. The
  strongest case is the text + VLM pair above, where two bundles of the *same
  model* report the identical figure to the byte and yet one leaves room for a
  VLM and the other does not.
- ~~**The mechanism is unknown.**~~ **Now traced.** `err 1002` here is not a
  DSP-side allocation failure at all: it is the **host side** failing to map a
  context's shared-weights buffer into a DSP protection domain, and the budget
  it exhausts is accounted outside the guest — which is why nothing in the
  guest's `/proc` ever added up. The mapping error, the numbers, and the rule
  that decides which protection domain a context lands on are in [Platform
  Notes](./PLATFORM_NOTES.md#where-the-err-1002-budget-actually-lives). Turn
  `GENIE_LOG_LEVEL` to `"info"` to see the real error on your own board.
- **Why load order matters is now explained, for the bundles measured.**
  *(Corrected: an earlier revision said the protection domain follows only
  from how many contexts the process has created. It follows a byte budget.)*
  A context goes to the first protection domain whose budget still has room,
  that budget is shared by both cores, and each domain's address space
  fragments with how mappings are placed — so the order decides which domain a
  context lands in, and whether a large mapping still finds room there. On the
  reference bench the outcomes of four new orderings were predicted from these
  rules before they were measured, and all four matched. Why a *smaller* first
  model helps in general is still inference: the rules were fitted on Qwen3
  0.6B bundles, and larger bundles have not been re-measured against them.
- ~~**The context-length count's role is not isolated.**~~ **Now isolated, for
  the text + VLM pair.** The 0.6B was exported both ways and kept both bundles,
  which holds the toolchain version and everything else constant; the
  context-length count alone decides whether the VLM loads beside it (table
  above). For the *two text model* rows this is still indirect — those bundles
  were re-exported with a newer toolchain and no equivalent A/B exists.
- **Whether the exact numbers transfer to another SoC, another memory size, or
  another QAIRT version is unknown.** They were measured on one board.
- ~~**Whether the caps count slots or bytes.**~~ **Bytes.** The page-table
  pool follows the address space a slot maps, and the domain budget follows
  its weights, I/O tensors, spill-fill and op data; "four slots on the first
  core" and "six in total" are what those come to for this one bundle. See
  [Platform Notes](./PLATFORM_NOTES.md#where-the-err-1002-budget-actually-lives).
- **Whether the core that loads second stops at five.** The six-slot total cap
  binds first, so it cannot be pushed further.

#### Practical guidance

- **Order your slots smallest-first.** For `TEXT_SLOTS`, put the smallest model
  first in the array. For a text + VLM deployment, set
  `"SLOT_LOAD_ORDER": "text-first"` so the (smaller) text model is created
  first.
- **Prefer bundles exported at a single context length.** Two 1.7Bs co-exist
  that way and did not before, and it is what makes a text model and a VLM fit
  together at all. Re-measure after any re-export: the pairs that fit changed
  when these bundles were rebuilt.
- **For a text + VLM deployment**, use a single-context-length text bundle and
  put the two slots on different `device_id`. Start from
  [`env_config.text-vlm.sample.json`](../examples/config/env_config.text-vlm.sample.json).
- **Judge co-residency on the first startup after a power cycle.** A failed
  startup leaves the device dirty and biases everything you try afterwards.
- **Give each slot a different `device_id`** on a dual-NSP part — it is what
  makes two slots overlap at all, and on the bundles in the table above it is
  what makes the second one load. It is not an absolute rule about loading:
  small enough slots do co-reside on one core, they just do not run
  concurrently there.
- **Expect to determine the limit empirically** unless you can read your
  platform's mapping budget, which is **not visible from inside the guest**.
  Try the combination; if the server starts and both slots report `ready`, it
  works. Where the budget can be read from outside the guest — as it can on
  this bench — the ceiling can be computed instead: see [Platform
  Notes](./PLATFORM_NOTES.md#where-the-err-1002-budget-actually-lives).
- **`err 1002` at startup is not a wedged DSP, but it is not free either.**
  *(Corrected — an earlier revision of this page called it a clean failure that
  leaves nothing held. The DSP allocations are released; the mapping budget
  behind them is not.)* The process exits and its dmabuf allocations go away, so
  reordering the slots and restarting **once** is the right first move. Do not
  loop on it: each failed startup consumes mapping budget it never returns, and
  a run of them ends with startup failing at `Failed to create device: 14001`
  instead — at which point the process may not exit even under `SIGKILL` and the
  board needs a power cycle. If you are sweeping configurations that fail on
  purpose, **power-cycle between them**.
- **Measuring the cost of a model:** sum the `Size` of the `/dmabuf:` mappings in
  `/proc/<server pid>/maps` — see [How many slots of one small model
  fit](#how-many-slots-of-one-small-model-fit-and-what-each-costs) for the
  one-liner. That is the allocation itself, per slot, and it scales exactly with
  the slot count. Do **not** use RSS (the pages are never touched by the CPU),
  `MemFree` deltas (model files land in the page cache and swamp the signal — a
  0.6B can appear to cost more than a 1.7B), or the `Allocated total size` the
  libGenie log prints (it covers only libGenie's I/O buffers). `MemAvailable` and
  `/proc/buddyinfo` still show what a large model does to the host, but they do
  not isolate one slot.

### More slots than cores buys nothing

Nothing stops two slots from naming the same `device_id`, and with a small
enough context they both load: four `qwen3_0_6b` at `"size": 1024`, two per
core, each allocating 98,173,440 bytes across 3 buffers, all four answering
with independent KV. What they do not do is overlap. Same total work, varying
only how many run at once (SA8255P, QAIRT 2.49, 16 identical chat requests per
row, `max_tokens: 64`):

| at a time | slots | wall clock | median latency | vs. serial |
|---|---|---|---|---|
| 1 | one | 17.65 s | 1.10 s | — |
| 2 | **both on cdsp0** | 16.63 s | **2.07 s** | **1.06×** |
| 2 | one per core | 13.16 s | 1.64 s | 1.34× |
| 4 | all four, two per core | 12.56 s | 3.11 s | **1.41×** |

Two slots on one core is the striking row: latency doubles exactly, wall clock
barely moves, and the 1.06× left over is host-side overlap (HTTP, tokenizing),
not the NPU. **A core does not interleave two dialogs at all** — a different
mechanism from the bandwidth contention above, and the one that sets the
ceiling: the ~1.3× a second *core* buys is the whole of what concurrency is
worth here, and a fourth slot adds 0.07× on top of that second core's 0.34×.

**So size `TEXT_SLOTS` by what you need resident, not by throughput.** Four
slots are worth having to hold four independent conversations, models, or LoRA
variants at once, and to keep a slow request off another caller's slot. They
will not make the same work finish sooner.
`tests/integration/measure_slot_scaling.py` reproduces this table; it skips any
row your slot layout cannot show.

### Pinning a device (`slots.pin_htp_device`)

Each model's `genie_config.json` points at an HTP backend extension config file via `dialog.engine.backend.extensions` (e.g. `htp_backend_ext_config.json`, following QNN's `"devices":[{"device_id":N,...}]` schema). **Without touching the model itself**, this file is copied per slot, its `device_id` overridden, and the copy saved as `PREFIX_CACHE_DIR/.htp_ext_cache/<slot-name>_<original-filename>` — the startup Genie config is then rewritten to reference that copy. As a result:

- Assigning the same model directory to multiple slots never pollutes the original config file.
- If a model's `genie_config.json` has no `extensions` (e.g. it doesn't use the HTP backend), the `device_id` setting is ignored, a warning is logged, and the server still starts (no NSP pinning happens — the backend uses whatever device it defaults to).
- If no `device_id` is given (`TEXT_SLOTS` not used, or `"device_id": null`), this step is skipped entirely and the model's own config file is used as-is (same as before).
- `device_id` is validated at startup: it must be an integer between 0 and 7, or absent. A string, a float, or a negative value is refused with the slot name in the message rather than written into the HTP config. **This is a typo guard, not a hardware check** — how many HTP devices a part actually has is only known to QNN when the dialog is created, so `"device_id": 1` on a single-NSP target still fails there (`GenieDialog_create ... err 1002`).

### ADSP_LIBRARY_PATH

The DSP-side skel library search path is built dynamically from the set of `device_id`s actually in use (e.g. if both 0 and 1 are in use, it includes `/dsp/image/dsp/cdsp0;/dsp/image/dsp/cdsp1`). Without `TEXT_SLOTS` set, it's just `cdsp0`, as before.

### Routing

| Operation | Slot selection | Fallback if unspecified/no match |
|---|---|---|
| `/v1/completions`, text chat | `slot` in the body, else `model` | primary text slot |
| Chat with images or video | `slot` in the body, else `model` | first VLM slot |
| `/v1/prefix/warmup`, `/v1/lora/*` (POST), `POST /v1/server/performance_policy` | body's `slot` (slot **name**), else `model` | primary slot |
| `GET /v1/server/performance_policy` | query param `?slot=` (slot **name**), else `?model=` | primary slot |
| `/v1/lora/current` | query param `?slot=` (slot **name**), else `?model=` | primary slot |
| `/v1/server/idle`, `/v1/server/profile` | `?slot=` (text slot name) | primary text slot |
| `/ready`, `/v1/ready` | `?slot=` (text or VLM slot name) | all slots |
| `POST /v1/models/switch` | `slot` (text slot name) | primary text slot |

Where supported, `model` matches the current `active_model_id` (the model
directory name). If several slots match, the last one in configuration
order wins. Use `"slot": "<name>"` to pick one explicitly. An unknown
slot name returns `404`.

A switch replaces the model on a particular text slot. Supply `slot` for
the target and `model_dir` for the replacement. The server rejects
`model` on this endpoint with `400` before unloading anything. See
[Selecting a slot](./API.md#selecting-a-slot).

---

## Configuration (env_config.json)

An `env_config.json` is required in the server's startup (current) directory. The server exits at startup if it's missing.

| Key | Required | Default | Description |
|---|---|---|---|
| `QAIRT_SDK_ROOT` | required for SDK layouts | `""` | Root path of the QAIRT SDK. Leave unset when using Ubuntu's `qairt-*` packages; otherwise also used for `QNN_SDK_ROOT`/`ADSP_LIBRARY_PATH`. |
| `QAIRT_SDK_VERSION` | optional | (from `QAIRT_SDK_ROOT`) | The QAIRT release, e.g. `"2.53.0"`. By default it is read from the SDK `libGenie.so` is loaded from: `QAIRT_SDK_ROOT/sdk.yaml`, or else a directory name that starts with it; when `GENIE_LIB_PATH` points outside `QAIRT_SDK_ROOT`, from the nearest directory above that library with a `sdk.yaml` or such a name, and otherwise it is unknown (treated as 2.52.0). libGenie cannot report it (2.53.0 has 2.52.0's API version), and only the [SDK prefix cache](#the-sdks-prefix-cache-qairt-252) depends on it. |
| `HEXAGON_VERSION` | optional | `"v73"` | Hexagon version used in `ADSP_LIBRARY_PATH` (e.g. `hexagon-v73`). |
| `TARGET_PLATFORM` | optional | `"auto"` | `"linux-oe"`, `"linux-ubuntu"`, `"android"`, or `"auto"` to detect. Selects the library and `ADSP_LIBRARY_PATH` layout — see [Ubuntu with QAIRT packages](#ubuntu-with-qairt-packages) and [Running on Android](#running-on-android). |
| `TEXT_SLOTS` | required unless `VLM_SLOTS` is set | (unset) | One entry per text model to keep resident: `[{"model_root", "name", "device_id", "poll", "config_file"}, ...]`. Only `model_root` is required — `name` defaults to `slot<i>` (names must be unique across `TEXT_SLOTS` and `VLM_SLOTS` together and may not contain a path separator, `|`, a control character or surrounding whitespace; a clash is a startup error) and an unset `device_id` leaves the model on whichever core its own HTP config names, so a single-model server is `[{"model_root": "..."}]`. See [Multi Text Slots](#multi-text-slots), and note that a second slot does not always fit — and that two slots sharing a `device_id` is allowed but does not run them concurrently. `poll` overrides that model's `QnnHtp.poll` for this slot — see `POLL` below. `config_file` names the dialog config inside `model_root`, default `genie_config.json`: an export is free to call it after the model (`acme-7b-htp.json`) because genie-app takes the path on its command line, and pointing a slot at that file beats copying it. Both `poll` and `config_file` belong to the slot, so they survive a `/v1/models/switch`. A config with neither `TEXT_SLOTS` nor `VLM_SLOTS` is rejected at startup. |
| `POLL` | optional | (unset) | Default for every slot's `poll`: `true`/`false` overrides `dialog.engine.backend.QnnHtp.poll` in each model bundle, unset leaves each bundle as it is. **`false` is usually what you want** — polling costs ~260% CPU on SA8255P for latency indistinguishable from blocking (see [`QnnHtp.poll`](#qnnhtppoll-costs-260-cpu-and-buys-nothing-here)). A per-slot `poll` wins over this. Applies to text slots and existing `engine.backend.QnnHtp` backends in VLM text-generator nodes. A slot's explicit `"poll": null` opts out of `POLL` and keeps its bundle settings. |
| `SLOT_LOAD_ORDER` | optional | `"vlm-first"` | Which slot kind is created first when both `TEXT_SLOTS` and `VLM_SLOTS` are set: `"vlm-first"` or `"text-first"`. See [Slot creation order](#slot-creation-order-slot_load_order) and [Loading Two Models at Once](#loading-two-models-at-once). Any other value is rejected at startup. |
| `VLM_SLOTS` | optional | (unset) | A separate, parallel multimodal (`GenieNode`/`GeniePipeline`) slot configuration alongside `TEXT_SLOTS`. `[{"name","device_id","model_root","spec","max_tokens","poll","pipeline_script","node_configs","static_tensors"}, ...]`. Only `model_root` is required — the bundle layout is read from the bundle itself and `spec` (the VLM family) is auto-detected when omitted; the last three are an escape hatch for a layout `vlm_layout.py` cannot read on its own. Can be set independently of `TEXT_SLOTS` (see [VLM (Multimodal) Support](#vlm-multimodal-support)). `max_tokens` caps generation for that slot (default `1024`, `0` = uncapped) — see [Limiting generation length](#limiting-generation-length). |
| `PREFIX_CACHE_DIR` | optional | `"./prefix_cache"` | Directory for the prefix KV cache and HTP extension config copies (`.htp_ext_cache/`). A relative value is resolved against the server's working directory, so an absolute path is worth setting if the server may be started from anywhere but its own directory. |
| `PREFIX_CACHE_BACKEND` | optional | `"host"` | `"host"` uses warmed disk snapshots. `"sdk"` also requests in-memory caching on eligible QAIRT 2.52+ slots (linear attention from 2.53). Host hits take priority. Review the [SDK limitations](#the-sdks-prefix-cache-qairt-252) before enabling it, especially on 2.52.0. The slot checks support at model load. |
| `PREFIX_CACHE_HASH_FILES` | optional | `false` | Set to `true` to read and hash model assets at load time for the host prefix cache. This detects replacements with unchanged size and modification time, at the cost of reading large files on every load. |
| `SDK_PREFIX_CACHE_MAX_ENTRIES` / `SDK_PREFIX_CACHE_GLOBAL_MB` / `SDK_PREFIX_CACHE_PARTITION_MB` / `SDK_PREFIX_CACHE_MIN_TOKENS` | optional | `8` / `512` / `0` / `128` | With `PREFIX_CACHE_BACKEND: "sdk"`: the SDK prefix cache's `max_entries`, `global_max_total_mb` (process-wide host memory for all entries; the SDK requires it), `partition_max_total_mb` (per model; `0` = no limit) and `min_prefix_tokens` (a shorter system turn is not cached). |
| `TOKENIZER_BACKEND` | optional | `"auto"` | Text slots only. `"auto"` tries Python Hugging Face (HF) then the standalone SDK tokenizer. `"genie"` reverses the order. `"hf"` tries only HF. See [Token counting](#token-counting). |
| `MODELS_BASE_DIR` | optional | (unset) | Base directory every **relative** model path resolves against: `TEXT_SLOTS`/`VLM_SLOTS` `model_root` at startup, and `POST /v1/models/switch`'s `model_dir`. An **absolute** path ignores it and is used as given. Unset, a relative path is resolved against the server's working directory. Set this and a config can name each model by bare directory name. Note it is a base, not a sandbox — an absolute `model_dir` still loads from outside the tree. |
| `CHAT_TEMPLATE` | optional | (unset = auto-detect) | Pins the chat template to `"llama3"` / `"llama2"` / `"chatml"` / `"qwen3_5"` / `"gemma"` / `"gemma4"`. Overrides for every slot. If unset, each slot auto-detects it from its model directory name (see [the relevant section](#chat-template-selection-rules)). |
| `TOOL_FORMAT` | optional | (unset) | Which tool-call dialect the models speak: `hermes` (JSON in `<tool_call>` tags — Qwen3 and everything else we have) or `gemma4` (`<\|tool_call>call:NAME{...}<tool_call\|>`, values in gemma4's own notation rather than JSON) or `qwen3_xml` (Qwen3.5: `<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>`). Unset derives it per slot from that slot's chat template, which is what you want unless a bundle's name misleads the template detection. A dialect decides how declarations are rendered into the system turn, how a call is parsed out of the reply, and how an assistant turn's `tool_calls` are rendered back for the follow-up. |
| `DEFAULT_MAX_TOKENS` | optional | `0` (disabled) | Extra cap applied to `/v1/completions`/`/v1/chat/completions` requests that don't specify `max_tokens`/`max_completion_tokens`, on top of the model's own remaining context space (see `max_tokens` under [API Reference](./API.md)). `0` means no extra cap — bound only by context size, matching Qualcomm's own qai-appbuilder reference server. Set a positive value if a specific model/deployment is known to run away and you want a smaller safety margin (see [Troubleshooting](#troubleshooting)). Explicit client-provided `max_tokens` always overrides this. |
| `INFERENCE_TIMEOUT` | optional | `120` | Text watchdog and `GET /v1/server/idle` wait limit in seconds. Prompt scoring raises the watchdog budget to at least 0.5 s per input token. Non-streaming requests wait up to twice the applicable budget per generation, including queue time. A timeout cannot interrupt a running VLM pipeline. Shutdown waits up to this setting plus 5 s for busy slots, even after a second Ctrl+C, and leaves any still-busy handles allocated. |
| `HOST` / `PORT` | optional | `"0.0.0.0"` / `8080` | Listen address / port. The `--host` / `--port` CLI flags override these. |
| `CORS_ALLOW_ORIGINS` | optional | `[]` | Origins a browser page may call this server from, e.g. `["http://localhost:3000"]`; `["*"]` allows any. **Empty by default, which sends no CORS headers**: none of the documented clients needs them (`lm_eval`, `curl` and the OpenAI SDK are not browsers, and [Open WebUI](#open-webui) calls from its backend, except through its [Direct Connections](#direct-connections-need-cors_allow_origins)). List an origin only for a page that calls this server straight from the browser, and remember that the page then has every endpoint, model switching included. Up to 1.4.0 every origin was allowed. |
| `MAX_REQUEST_BODY_MB` | optional | `64` | Largest request body, in MB; a larger one is `413`. `0` = no limit. The body is held whole and then parsed into a second copy, so this bounds what one request can make the server allocate. A long `video_url` is the only thing that gets near it: 64 MB is several hundred frames at the sizes the encoders take. |
| `VLM_MAX_IMAGE_PIXELS` / `VLM_MAX_TOTAL_PIXELS` | optional | `16777216` / `1073741824` | Largest image or frame, and largest total across one request's images and frames, in pixels; over either is a `400`. `0` = no limit. Images are decoded at full size and all held at once (3 bytes per pixel for RGB, 4 for RGBA, CMYK and 32-bit images) before the spec resizes each, and a flat-colour PNG of 13000 × 13000 (just under Pillow's own ceiling) is about 500 KB on the wire and 483 MB decoded — so the body limit does not bound this. Checked from the headers, before decoding. Defaults are 4096 × 4096, above every image the test suites and probes send, and 64 times that, 64 being the most images any of them sends in one request — so a test within the per-image limit is never stopped by the total. That total is up to 4 GB decoded (3 GB if every image is RGB; a one-colour 4096 × 4096 RGBA PNG is 63 KB on the wire, so 64 of them fit any body limit). Set it lower for a board with less to spare. They bound the server's own memory, not what reaches the SDK: a request past the context still reaches it unless `VLM_VISION_BUDGET_GUARD` is on. |
| `GENIE_LIB_PATH` | optional | (unset) | Explicit path to `libGenie.so`. Default: `<QAIRT_SDK_ROOT>/lib/<abi>/libGenie.so`, or the system loader's `libGenie.so` on `linux-ubuntu` without an SDK root. Genie loads `libQnnSystem.so` from the directory `libGenie.so` is in, so that directory must also hold the rest of the QAIRT runtime libraries (symlinks are fine); otherwise every model load fails with `GenieDialog_create failed: -1`. |
| `GENIE_PROFILE` | optional | `false` | Binds a `GenieProfile` to every text slot; read the SDK's own TTFT / prefill / decode KPIs from `GET /v1/server/profile` (see [Profiling](#profiling-sdk-side-kpis)). Needs a restart to change. |
| `GENIE_LOG_LEVEL` | optional | `""` (off) | Turns on libGenie's own logging at `"error"`, `"warn"`, `"info"` or `"verbose"`, by creating a `GenieLog` and binding it to every dialog, node and pipeline config the server creates. **Off is not "quiet", it is silent**: every `__INFO`/`__ERROR` inside the SDK is gated on a bound logger, so with this unset you see none of the SDK's own diagnostics — not even the errors behind a failed load. `"error"` is cheap; `"info"` also shows engine setup decisions, such as which inference path a bundle takes — and is noisy: a four-slot 0.6B startup measured **1,836 lines**, most of them per-buffer memory registration. The useful ones are few and near the top, such as `qnn-htp-engine: inference scheduler created: 1 slot(s), ar_max=128`, which tells you how the engine set itself up for a bundle. The SDK writes the lines itself, to this process's stdout (`Genie:  <ms> [ LEVEL ] ...`) on Linux and to logcat on Android — they do not pass through Python logging, so they are not in the server's own log format. Binds to the config, so a change needs a restart. |
| `PROMPT_LOGPROBS` | optional | `false` | Enables prompt scoring (`echo`+`logprobs` teacher forcing, used by lm_eval loglikelihood tasks) at startup. Also toggleable at runtime via `POST /v1/server/prompt_logprobs` — see [Logprobs](#logprobs). |
| `PROMPT_LOGPROBS_MAX_TOKENS` | optional | `4096` | Reject prompt-scoring requests longer than this many tokens (each request runs its whole prompt at decode speed). |
| `TOOL_CALL_RECOVERY` | optional | `false` | Recover a tool call the model marked badly. Hermes has two repairs: a call whose opening marker was mangled or omitted (matched by the JSON's `name` against the tool names the request itself declared), and a call the model opened, filled in correctly, and never closed. Gemma 4 has only the second, and Qwen3.5 has neither. `qwen3_4b_instruct_2507` w4a16 emits Cyrillic in place of the `<tool_call>` token on about half its calls and `qwen3_0_6b` omits the tags altogether, and in both cases the call body is correct — so with this off, the caller gets prose with `finish_reason: "stop"` while their code reads `message.tool_calls`. **Off by default anyway**: it conceals a defect in the bundle you are measuring, and it applies only to `/v1/chat/completions`, so the same model scores differently there than on `/v1/completions`, which has no recovery to apply. Turn it on when you want the application to work in spite of the bundle, and read the result as the application's rather than the model's. `qwen3_1_7b` marks its calls reliably and needs nothing. See [Function calling](API.md#function-calling-tools). |
| `VLM_VISION_BUDGET_GUARD` | optional | `false` | Refuse a VLM request whose vision tokens cannot fit the text-generator's context, with a `400` naming how many encoder steps fit and why, instead of letting it reach the SDK. **Off by default**, for the same reason as `TOOL_CALL_RECOVERY`: it conceals a defect this server exists to expose. What it conceals is severe — a prompt past the context leaves the slot wedged until the process restarts (see [Limiting visual input](#limiting-visual-input)) — so an oversized request is logged at WARNING before being passed through. Turn it on for a deployment that has to survive a client sending too many frames, and read a run taken with it on as the application's behaviour, not the SDK's. |

[examples/config/](../examples/config/) has single-slot, dual-NSP and text+VLM configurations with SA8775P model paths. The single-slot example below uses a fixed QAIRT 2.51.0 installation. Set the root to your installed release and check [SDK Compatibility](#sdk-compatibility) when choosing a version.

```json
{
  "QAIRT_SDK_ROOT": "/home/root/qairt/2.51.0.260929",
  "HEXAGON_VERSION": "v73",
  "MODELS_BASE_DIR": "/data/models",
  "TEXT_SLOTS": [{"model_root": "qwen3-4b-htp"}],
  "PREFIX_CACHE_DIR": "/data/prefix_cache"
}
```

See [Multi Text Slots](#multi-text-slots) for a 2-slot (e.g. SA8255P) configuration example.

### Where model paths resolve

A **relative** `model_root` resolves under `MODELS_BASE_DIR`; the example above loads `/data/models/qwen3-4b-htp`. An **absolute** one ignores the base and is used as given, which is how you load a bundle that lives outside it. With `MODELS_BASE_DIR` unset, a relative path resolves against the server's working directory — which depends on where the server was launched from, so set the base if you use relative paths at all.

`POST /v1/models/switch`'s `model_dir` follows the same rule, so `{"model_dir": "llama3-8b-htp"}` and a `model_root` of `"llama3-8b-htp"` mean the same directory. One bare name, one model, whether it is loaded at startup or switched in later.

The base is not a sandbox. An absolute `model_dir` still loads from outside it, deliberately — `MODELS_BASE_DIR` shortens paths, it does not restrict which directories a running server will open.

That was a decision, not an oversight: a bench instrument has to be able to point at a bundle someone just dropped in `/tmp`, and confining it would mean registering every model before it could be measured. The consequence is worth stating plainly, since there is no authentication either — **anyone who can reach the port can make the server open any path the process can read.** Run it on a network you control, as [the README says](../README.md#what-this-is-for).

### Relationship to genie_config.json

Each slot's `model_root`'s `genie_config.json` is passed as-is to the Genie SDK's `GenieDialogConfig_createFromJson` (with `device_id` set, only the HTP extension config copy is swapped in). The server only resolves and verifies the existence of the following paths, relative to the model directory (`slots.load_dialog_config`):

- `dialog.tokenizer.path`
- `dialog.engine.backend.extensions`
- `dialog.engine.model.binary.ctx-bins` (an array)
- `dialog.context.grammar.file` (if set — see [Grammar-Constrained Decoding](#grammar-constrained-decoding))
- `dialog.embedding.lut-path` and `dialog.perlayer-embedding.lut-path` (if set — Gemma-class bundles carry these; the Qwen3 exports do not)
- `dialog.engine.model.binary.lora.adapters[].bin-sections[]` (if set — the adapter weights)
- `dialog.ssd-q1.forecast-prefix-name` (if set — the speculative-decoding forecast prefix; note this one sits directly under `dialog`, not under `engine.model.binary`)

If any of these files is missing, the startup load calls `sys.exit(1)`; a load via `/v1/models/switch` returns an HTTP 500 instead (the server itself keeps running).

**Why the server resolves them at all**: the SDK opens each of these with a plain file handle, so a *relative* path in the bundle resolves against the server's working directory rather than the model directory — and the resulting error names neither. A missing LUT is `"Embedding File not present."`, and a forecast prefix that cannot be opened reports a corrupt cache. Resolving them against `model_root` first means a bundle works wherever the server was started from.

#### `QnnHtp.poll` costs ~260% CPU and buys nothing here

The bundles we have ship `"poll": true` in `dialog.engine.backend.QnnHtp`,
which makes the HTP backend busy-wait for the DSP instead of blocking. Measured
on SA8255P (QAIRT 2.49), 25 identical 64-token chat requests, one slot:

| model | `poll` | latency (median) | throughput | server process CPU |
|---|---|---|---|---|
| `qwen3_0_6b` | `true` | 0.961 s | 66.6 tok/s | **~263%** |
| `qwen3_0_6b` | `false` | 0.951 s | 67.3 tok/s | **~12%** |
| `qwen3_4b_instruct_2507` | `true` | 5.738 s | 10.6 tok/s | **~260%** |
| `qwen3_4b_instruct_2507` | `false` | 5.731 s | 10.6 tok/s | **~3-12%** |

Same latency to within noise, ~20× less CPU. Two slots at once are unaffected
too: the 1.31× figure in [Multi Text Slots](#multi-text-slots) is identical with
`poll: false`, which also rules out host CPU as that ceiling's cause.

**Set polling off unless you can measure a reason not to** — on a shared
device those three saturated cores are taken from everything else on the
system. Either edit the bundle, or let the server do it without touching
someone else's model directory:

```json
{
  "MODELS_BASE_DIR": "/home/root/models",
  "POLL": false,
  "TEXT_SLOTS": [
    {"name": "tool_call", "device_id": 0, "model_root": "qwen3_0_6b-genie-w4a16-qualcomm_sa8775p"},
    {"name": "chat", "device_id": 1, "model_root": "qwen3_4b_instruct_2507-genie-w4a16-qualcomm_sa8775p", "poll": true}
  ]
}
```

`POLL` sets the default for every slot and a slot's own `poll` overrides it;
leaving both unset changes nothing, so an existing deployment behaves exactly
as before. The override is a property of the *slot*, so it survives
`/v1/models/switch` onto a different text model. VLM slots apply it to each
existing text-generator HTP backend. Encoder nodes are left alone because
their SDK configuration does not accept `poll`. Explicit `"poll": null`
on either kind of slot keeps the bundle settings even when `POLL` is set.
Overrides are made in memory; the original bundle files are never rewritten.

One caveat we saw once and could not reproduce: a single request right after
startup took 2× the median with `poll: false`; the following 26 requests were
all within 0.01 s of each other. If your workload is latency-critical at the
tail, measure it rather than trusting this table.


## Starting the Server

Install it first, or don't — both work, but **the dependencies have to be
installed either way**:

```bash
pip install .[logprobs,vlm]      # or -e . while developing
```

> [!NOTE]
> **On the device, use a virtualenv.** On our board's Linux guest the root
> filesystem is read-only, the only persistent place for your files is
> `/home/root` (the same directory as `/data/root`), and the system `python3`
> has no pip. So the package and its dependencies go into
> `python3 -m venv /home/root/.venv`, and the server runs from that venv. See
> [Installing on the device](./PLATFORM_NOTES.md#installing-on-the-device) for
> what is writable there and how to install without network access.

The distribution is `open-genie-server`, the import package is `genie_server`,
and the install adds a `genie-server` command. Without an install, the
repository-root launcher puts `src/` on `sys.path` itself, so a plain checkout
runs without installing the package; so does a deployment where `genie_server/` was copied next to
`genie-server.py`. The launcher looks in that order — installed package, then
a sibling `genie_server/`, then `src/` — so a device set up either way keeps
working. Our own board runs the released wheel in a virtualenv, started
through the `genie-server` command; **keeping a directory copy beside it as
well is the one arrangement to avoid**, since the copy shadows the installed
package and you can no longer tell which one answered.

```bash
genie-server                     # if installed
python3 genie-server.py          # from a checkout; on the device, the venv's python3
# listens on 0.0.0.0:8080 by default
python3 genie-server.py --config /path/to/env_config.json --host 0.0.0.0 --port 8080
```

Or under uvicorn directly (the config path comes from `GENIE_SERVER_CONFIG`, default `./env_config.json`):

```bash
GENIE_SERVER_CONFIG=env_config.json uvicorn genie_server.asgi:app --host 0.0.0.0 --port 8080 --workers 1
```

**Always keep `--workers` at 1.** Each slot's `GenieDialog` handle is process-global state; splitting across multiple worker processes would have them fight over separate NPU contexts and break.

## Ubuntu with QAIRT packages

On a QCS9075 Ubuntu target with the `qairt-*` packages installed, set
`TARGET_PLATFORM` to `"linux-ubuntu"` (or leave it at `"auto"`, which picks
it when `/etc/os-release` names Ubuntu and `/lib/dsp/cdsp` and
`/usr/lib/rfsa/adsp` exist; the startup log prints the platform it chose).
The packaged `libGenie.so` is found through the system loader, so
`QAIRT_SDK_ROOT` and `GENIE_LIB_PATH` are unnecessary, and any
`QAIRT_SDK_ROOT`/`QNN_SDK_ROOT` inherited from the shell is cleared. The
startup log prints the file the loader actually picked:

```json
{
  "TARGET_PLATFORM": "linux-ubuntu",
  "TEXT_SLOTS": [{"model_root": "/path/to/compatible/model"}]
}
```

This profile sets `ADSP_LIBRARY_PATH` to `/usr/lib/rfsa/adsp` and the DSP-side
library directory of each cDSP in use: `/lib/dsp/cdsp` for `device_id` 0 and
`/lib/dsp/cdspN` for the others. An unpinned slot runs on whichever core its
bundle names, so with one both `/lib/dsp/cdsp` and `/lib/dsp/cdsp1` are
listed. `HEXAGON_VERSION` only matters together with `QAIRT_SDK_ROOT`, where
it names the SDK skel directory. Use a model bundle built for the
installed QAIRT version; a newer binary may be rejected at dialog creation.
Verified on a QCS9075 Ubuntu 24.04 target with `qairt-libs` 2.46.0 and the
[Qwen3-0.6B GENIE bundle for IQ-9075](https://aihub.qualcomm.com/models/qwen3_0_6b)
(built with QAIRT 2.45): startup, `/health`, `/v1/models`, and a chat
completion succeeded.

To use a separate SDK, set `QAIRT_SDK_ROOT` to its root. On the QCS9075 Ubuntu
target the SDK's `aarch64-oe-linux-gcc11.2` libraries are used, and its
`lib/hexagon-v73/unsigned` directory is searched before the system DSP paths.
`LD_LIBRARY_PATH` is not needed for this: the SDK's `libGenie.so` carries
`RPATH=$ORIGIN` (checked in 2.45.41, 2.48.40, 2.49.x and 2.50.x), so the QNN backends it
loads (`libQnnHtp.so`, `libQnnSystem.so`, the stub) come from its own
directory even with the `qairt-libs` package installed. With QAIRT 2.50.40 on
the QCS9075 Ubuntu target, the libraries mapped into the process were the
same with and without the SDK directory on `LD_LIBRARY_PATH`.

## Running on Android

The server runs unchanged on an Android target — the only code that had to
learn about the platform is which QAIRT ABI directory to load `libGenie.so`
from and how to build `ADSP_LIBRARY_PATH`. Set `TARGET_PLATFORM` (or leave it
`"auto"`) and the rest of the configuration is the same.

Verified on an SA8255P Android guest (Android 15, arm64-v8a, root shell) with
stock QAIRT 2.48 `aarch64-android` and a Qwen3-0.6B w4a16 bundle: the hardware
integration suite returns **22 pass / 3 fail / 14 skip**, the three failures
being logprobs requests. This 2.48 runtime needs the custom sampler and the
test installation lacked NumPy (see [What is missing](#what-is-missing-on-android)).

### What the platform changes

| | `linux-oe` | `linux-ubuntu` | `android` |
|---|---|---|---|
| `libGenie.so` | SDK `lib/aarch64-oe-linux-gcc11.2` | System package, or SDK `lib/aarch64-oe-linux-gcc11.2` | SDK `lib/aarch64-android` |
| `ADSP_LIBRARY_PATH` | SDK skels, `/usr/lib/rfsa/adsp`, one `/dsp/image/dsp/cdspN` per `device_id` in use | SDK skels if selected, `/usr/lib/rfsa/adsp`, `/lib/dsp/cdsp` (device 0) and one `/lib/dsp/cdspN` per other `device_id` in use; both cores for an unpinned slot | `/vendor/lib/rfsa/adsp` **first**, then the SDK skels. No `cdspN` entries |
| `LD_LIBRARY_PATH` | not set by the server | not set by the server (not needed: `libGenie.so` loads its backends through `RPATH=$ORIGIN`) | SDK ABI directory + `/vendor/lib64` |

A library built for one ABI will not load on the other, so a `libGenie.so` you
rebuilt for OE Linux cannot be used on Android and vice versa.

> [!IMPORTANT]
> **On an automotive target the DSP-side C++ runtime has to be staged by hand.**
> `libc++.so.1` and `libc++abi.so.1` must be copied into the SDK's
> `lib/hexagon-<ver>/unsigned/` directory. Without them every dialog fails at
> creation with `Failed to create device: 14001` and nothing else in the log
> says why. They live in the QNX primary VM; on a board that also runs a Linux
> guest they can be taken from that guest's `/dsp/image/dsp/cdsp0/`, which is
> the same file. This is Qualcomm's documented requirement for Android
> Automotive, not something this server introduces.

### Getting a Python runtime onto the device

Android ships no Python, and python.org's official Android release is an
**embedding** distribution: it contains `libpython3.x.so` and the standard
library but no interpreter executable. A ~5 kB launcher that calls
`Py_BytesMain()`, cross-compiled with the NDK against that `libpython`,
turns it into an ordinary command-line interpreter.

The guest typically has no network route, so collect wheels on a host and
install with `pip install --no-index --find-links=<dir>`. `ensurepip` works
offline and is enough to bootstrap pip itself.

### What is missing on Android

`tokenizers`, `numpy` and `pillow` lack Android wheels. Since the base package
depends on `tokenizers`, install it with `--no-deps` and install available
dependencies separately. See [Feature dependencies](#feature-dependencies)
before choosing which packages to build. A compatible SDK can provide both
the standalone text tokenizer and native generated-token logprobs.

`pydantic-core` also publishes no Android wheel. pip will silently resolve
around it by falling back to pydantic 1.x, which then fails at import because
current FastAPI needs pydantic v2 — so a resolution that pip calls successful
is not enough here. Cross-building `pydantic-core` for
`aarch64-linux-android` with the NDK and maturin produces a working wheel; the
same approach should work for `tokenizers`, which is also Rust.


## Chat Template Selection Rules

The template (`llama3` / `llama2` / `chatml` / `qwen3_5` / `gemma` / `gemma4`) used by `format_chat_prompt` / `split_prompt_for_prefix_cache` is decided **not by the request's `model` field, but by the model actually loaded in the selected slot** (`slot.chat_template`).

Determination order (`_detect_template`, run once per slot at startup/switch time):

1. If `env_config.json`'s `CHAT_TEMPLATE` is set, use it (shared by every slot).
2. Otherwise, lowercase that slot's model directory name:
   - contains `"llama3"` or `"llama-3"` → `llama3`
   - contains `"llama2"` or `"mistral"` → `llama2`
   - contains `"gemma4"` or `"gemma-4"` → `gemma4` (checked first — see below)
   - contains `"gemma"` → `gemma` (Gemma 2/3 family — no system role; system text is prepended to the first user turn, assistant role is `model`)
   - contains `"qwen3_5"`, `"qwen3.5"`, `"qwen3-5"` or `"qwen35"` → `qwen3_5` (see below)
   - otherwise → `chatml` (Qwen etc. fall here)

> The selected slot determines the chat template. The request's `model` field helps select the slot. The response reports the ID of the model that answered, even if the request used a placeholder such as `genie-local`.

Prompt format per template:

| Template | Format | Prefix cache splitting |
|---|---|---|
| `llama3` | `<\|begin_of_text\|><\|start_header_id\|>role<\|end_header_id\|>\n\ncontent<\|eot_id\|>...` | possible (only the system message is prefixed) |
| `llama2` | `<s>[INST] <<SYS>>...<</SYS>>...content [/INST] ... </s>` | **not possible** (system gets folded into `[INST]`) |
| `chatml` | `<\|im_start\|>role\ncontent<\|im_end\|>\n...` | possible |
| `qwen3_5` | ChatML, ending in `<\|im_start\|>assistant\n<think>\n\n</think>\n\n` (thinking off) or `...<think>\n` (on) | the prompt splits, but a linear-attention bundle has no prefix cache (see below) |
| `gemma` | `<bos><start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n` | **not possible** (system folded into the first user turn) |
| `gemma4` | `<bos><\|turn>system\n...<turn\|>\n<\|turn>user\n...<turn\|>\n<\|turn>model\n` | possible (system is its own turn) |

> **The leading BOS is written only when the SDK will not add one.** A bundle
> whose `genie_config.json` names `dialog.context.bos-token` has libGenie
> prepend that token to every query itself (on a LUT-embedding bundle, the LUT
> encoder does it). For such a slot the server leaves out the template's own
> `<bos>` / `<|begin_of_text|>` / first `<s>`: writing both put two in front of
> every gemma4 prompt — `[2, 2, 105, …]` in the SDK's verbose log. The bundle's
> setting is not changed, and the startup log shows it as `sdk-bos=<id>`. A
> bundle whose `bos-token` is a token its chat format does not have (the Qwen3
> exports name `<|endoftext|>`) still gets that token in front of every prompt:
> that is what the bundle declares, and the server does not remove it.

> **Why gemma4 is a separate family.** Two differences from Gemma 2/3, both
> load-bearing:
>
> 1. **Turns are marked with `<\|turn>` and `<turn\|>`** (ids 105 and 106), not
>    `<start_of_turn>` / `<end_of_turn>` — and **the Gemma 2/3 spelling is not in
>    its vocabulary at all**, so writing it splits into roughly nine ordinary
>    tokens per marker. Measured on `gemma4-e2b-it`: the same question costs 39
>    prompt tokens under the `gemma` template against 22 under `gemma4`, and the
>    answers get worse — one test prompt degenerated into an unterminated list
>    under the old spelling and was answered normally under the new one.
> 2. **`system` is its own turn**, not folded into the first user turn. That is
>    what Google's own template does, and it is why gemma4 can split a cacheable
>    prefix where Gemma 2/3 cannot.
>
> These bundles also need `106` in `genie_config.json`'s `eos-token` array, or
> generation runs past the end of the model's turn and `<turn\|>` leaks into the
> content. `eos-token` is the bundle's to set, not the server's — if you see
> repeated `<turn\|>` in replies, that array is the place to look.
>
> **gemma4's tool markers are its own, and the server speaks them.** Tool
> calls are `<\|tool_call>call:NAME{...}<tool_call\|>`, declarations
> `<\|tool>declaration:NAME{...}<tool\|>`, responses
> `<\|tool_response>response:NAME{...}<tool_response\|>`, and a string
> argument is wrapped in `<\|"\|>` rather than quoted as JSON. A slot on this
> template declares, parses and re-renders tool calls in that dialect instead
> of the Hermes `<tool_call>` JSON form — see [`TOOL_FORMAT`](#configuration-env_configjson)
> and [Function calling](./API.md#function-calling-tools).
>
> One marker family is still unused: reasoning
> (`<\|channel>thought...<channel\|>`). `enable_thinking` is Qwen3's
> `/no_think` soft switch and has no gemma4 equivalent in this server, so a
> gemma4 bundle is left in whatever thinking mode it defaults to.

> **Why Qwen3.5 is a separate family.** Its turns are ChatML, but three things
> in its own `chat_template.jinja` differ from Qwen3. The `qwen3_5` template
> matches the `transformers` rendering byte for byte for the tested turns
> with complete reasoning blocks.
>
> 1. **Thinking is off unless asked for, and there is no `/no_think`.** The
>    template ends the prompt with an empty `<think>\n\n</think>\n\n` block;
>    `enable_thinking: true` ends it with `<think>\n` instead, so the model's
>    output begins inside its reasoning. The server then puts that `<think>\n`
>    in front of the reply (streamed or not), so a client sees the same
>    `<think>...</think>` pair a Qwen3 reply carries. For assistant turns before
>    the last user query, the server drops a complete leading reasoning block.
>    If you supply history from elsewhere without `reasoning_content`, include
>    both tags. A lone `</think>` stays in the answer so a literal mention
>    of the tag cannot erase earlier text.
> 2. **Tools have their own dialect** (`qwen3_xml`): the declarations go in a
>    `# Tools` block *before* the system text, and a call is
>    `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>`.
>    VALUE is plain text, so the server reads it back with the request's tool
>    schema: a parameter declared `integer` comes back as a number, one
>    declared `string` stays a string even when it looks like one (`"007"`).
>    Consecutive tool results are sent as one user turn, as the template does.
> 3. **A system message is accepted only as the first message**; another one
>    is a `400`, because the template refuses it too.
>
> The bundles this was written for are Qwen3.5 exports with linear-attention
> layers. Their prefix cache is off — see [Prefix KV Cache](#prefix-kv-cache).

## Prefix KV Cache

The default host cache stores snapshots on disk. `PREFIX_CACHE_BACKEND: "sdk"` also enables automatic in-memory caching on supported text slots. To interpret TTFT logs, follow the host lookup first.

| Operation | What the server sends to the SDK |
|---|---|
| `POST /v1/prefix/warmup` | Prefills the system prefix and saves a host snapshot if absent. An existing entry returns `already_cached` without testing restore. |
| Eligible text chat, `HIT` | Restores the host snapshot and sends only the remainder. A restore failure fails the request before generation. |
| Eligible text chat, `MISS` | Sends the full prompt. A normal request never creates a host snapshot. |
| Other text generation, including `/v1/completions` | Skips host lookup and sends the full prompt. The log shows `SDK` when SDK caching is enabled and `NONE` otherwise. |

The SDK can cache or reuse a prefix while processing a full prompt, including a host `MISS`. Neither `SDK` nor `MISS` reports an SDK hit. VLM uses neither cache.

### The SDK's prefix cache (QAIRT 2.52+)

QAIRT 2.52.0 added a prefix cache to libGenie itself (`system_prompt_cache` in the
dialog config). **It is off unless you set `PREFIX_CACHE_BACKEND: "sdk"`**,
because 2.52.0's does not work as it stands. Both of the following were
reproduced with the SDK's own `genie-app`, without this server, on a Qwen3-0.6B
bundle on an SA8255P:

- **On a bundle whose dialog context has a `bos-token`, it never hits.** The SDK
  looks for the end of the system turn in the prompt's tokens before it prepends
  BOS, and then compares what it found with the tokens after, so the two never
  match. Every bundle we have sets a `bos-token`.
- **Where it does hit (`bos-token` -1), a hit changes the output.** The same
  prompt at greedy, three times with a reset between: without the cache all three
  answers were the same and correct; with it, the two hits gave a different
  answer from the first (miss) one. Capturing synchronously made no difference.
  **The restore is exact**: a hit gives bit-identical logits to sending the same
  prompt without the cache as a `SENTENCE_BEGIN` system turn followed by a
  `SENTENCE_END` remainder, and the restored KV matches the miss's byte for byte.
  What changes the output is that the SDK keeps the whole system turn rather than
  a multiple of the prefill chunk (AR, 128 tokens on that bundle), so the
  remainder starts a new chunk where a miss would not, and that bundle's output
  depends on where chunks start: splitting the prompt at 700 or 823 tokens changes
  the answer even without a cache, at 640 or 768 it does not. With a system turn
  of exactly 768 tokens, a hit, a miss and no cache gave bit-identical logits.
  The captured length is the SDK's choice; neither the config nor the API sets it.

With `"sdk"`, the server adds `system_prompt_cache` to the dialog config with
`prefix_boundary` set to the string that closes the system turn in the slot's
template (`<|im_end|>\n` for chatml and qwen3_5, `<|eot_id|>` for llama3,
`<turn|>\n` for gemma4). When a query contains the boundary, the SDK can save
the KV through that boundary in memory and restore it for a matching prefix.
This happens automatically, independently of host warmup and disk storage.
The slot-ready log line says `prefix-cache=sdk (...)`, and
`GET /v1/prefix/cache` lists the slots on it under `sdk`. The server logs each of
the defects above that applies to the slot at WARNING, and for a sliding-window
bundle a third: an entry saved from a request longer than the window is wrong,
and hits on it can answer wrong with no error, so on such a bundle keep the SDK
cache off or every request within the window
([D10](./QAIRT_VERSIONS.md#d10--the-sdks-prefix-cache-saves-a-sliding-window-bundle-wrongly-once-the-window-has-slid)).
For a bundle with per-layer embeddings (Gemma 4) it logs a fourth: a hit pairs the
rest of the prompt with the wrong per-layer embeddings and can answer wrong with
no error
([D11](./QAIRT_VERSIONS.md#d11--a-hit-on-the-sdks-prefix-cache-uses-the-wrong-per-layer-embeddings)).
A warning never turns the cache off.

It stays off, with a WARNING, for a template without a separate system turn
(llama2, gemma), a linear-attention bundle on 2.52.0 or an unknown release
(Qwen3.5: 2.52.0 does not save that state), and a dialog type the SDK refuses
(`ssd-q1`, `lhd-dec`, `lade`, `multistream`).

**On 2.53.0** (measured on boards): a bundle with a `bos-token` can hit, and a
linear-attention bundle can use the cache, which then saves its conv and
recurrent state and cuts the prefix at a multiple of the prefill AR width. On
Qwen3.5-2B a hit gave the uncached answers and cut the time to first token to
about a third. That makes it the only prefix cache such a bundle can have. Other
bundles still save a prefix of any length, and a hit still changes the greedy
output. Three more things to know, each logged at WARNING where it applies:

- **A stock 2.53.0 library cannot restore a prefix longer than the smallest
  context length of a bundle compiled for several**, and the slot then fails every
  request until it is reloaded
  ([D9](./QAIRT_VERSIONS.md#d9--2530s-prefix-cache-cannot-restore-past-the-smallest-context-length)).
- **On a sliding-window bundle, an entry saved from a request longer than the
  window (system and user turns together) is wrong.** On Gemma 4 E2B some hits
  on it answered wrong, with no error, on a stock library; a library rebuilt with
  the fix saves nothing from such a request
  ([D10](./QAIRT_VERSIONS.md#d10--the-sdks-prefix-cache-saves-a-sliding-window-bundle-wrongly-once-the-window-has-slid)).
- **On a bundle with per-layer embeddings (Gemma 4), a hit uses the wrong ones for
  the rest of the prompt**, and can answer wrong with no error. Measured on a small
  test model, not confirmed on a full-size bundle; use the host cache there
  ([D11](./QAIRT_VERSIONS.md#d11--a-hit-on-the-sdks-prefix-cache-uses-the-wrong-per-layer-embeddings)).

The server takes the release from `QAIRT_SDK_VERSION`, else from the SDK
(`QAIRT_SDK_ROOT`, or above `GENIE_LIB_PATH` when that is outside it), because
libGenie reports the same API version as 2.52.0; see
[QAIRT_VERSIONS § What 2.53.0 changed](./QAIRT_VERSIONS.md#what-2530-changed).
The SDK keys an entry by the system text and the applied LoRA adapter's name and
strengths (read from the 2.52.0 sources); the server also flushes the cache
(`GenieDialog_flushPrefixCache`) when a strength changes. The cache is shared by
every dialog of the same model geometry, so a flush on one slot empties a sibling
slot on the same model too. A model switch requests a flush of the old dialog's
SDK cache. `DELETE /v1/prefix/cache?scope=all` requests a flush on every
SDK-enabled slot. Check `sdk_flushed` for the slots actually flushed.

### The server's own prefix cache

A text chat can use a host snapshot when the prepared messages start with a single system turn, the template can split it off and the slot supports saving its full state. Llama2/Mistral and Gemma 2/3 fold the system prompt into the first user turn and skip host lookup.

**Not on a linear-attention bundle.** A bundle whose `genie_config.json` sets `dialog.engine.model.linear-attention` (Qwen3.5) keeps per-layer recurrent and convolution state besides its KV cache, and `GenieDialog_save` / `GenieDialog_restore` do not carry that state: a restored prefix would continue from the state of whatever ran last. The server sends the entire prompt and returns `422` for `POST /v1/prefix/warmup`. With the default backend the startup log says `prefix-cache=off (linear-attention state)`. On QAIRT 2.53.0, `PREFIX_CACHE_BACKEND: "sdk"` gives it the SDK's prefix cache instead (see above). See [PLATFORM_NOTES](./PLATFORM_NOTES.md#qwen35-linear-attention-bundles).

- The key is the first 16 hex digits of `sha256(f"{namespace}\x1f{prefix_prompt}")`. The namespace covers the slot, model name, bundle fingerprint, LoRA adapter and strengths. Switching models leaves snapshots on disk. Reloading the same bundle on the same slot can reuse a matching prefix if the namespace is unchanged. A different fingerprint prevents reuse even when the model name matches.
- On load, the fingerprint combines the resolved model and config paths, effective dialog and backend settings, Genie API version, QAIRT release when known, and asset paths. Tokenizer, context binaries, LoRA sections and embedding tables use size and modification time by default, or file contents with `PREFIX_CACHE_HASH_FILES`. Reload the model after changing its files. A runtime rebuild reporting the same versions may require clearing the cache manually.
- Storage format: the file (or directory) written by `GenieDialog_save`/`GenieDialog_restore` is managed as `PREFIX_CACHE_DIR/prefix_<key>.geniestate`. Next to it, `prefix_<key>.json` records the namespace, which is what lets `DELETE /v1/prefix/cache?scope=unreachable` find the entries a model or LoRA change has orphaned (see [API](./API.md#prefix-kv-cache)). The server deletes the random generator the SDK saves with it (`sampler.*.rng`), which a restore would put in place of the request's `seed`. The SDK restores without the file, but the Genie log then has an error line for it on every hit.
- After upgrading from display-name keys, warm the prefixes again. On startup the server removes abandoned `.prefix-save-*` directories only if marked by this server and exclusively locked for cleanup. Older unmarked directories and published entries remain on disk. Cleanup is skipped when directory locking is unavailable.

Flow:

```
MISS: GenieDialog_reset → query(full_prompt, SENTENCE_COMPLETE, cb)   (no host save)
HIT:  GenieDialog_reset → GenieDialog_restore → query(remaining, SENTENCE_END, cb)
Warm-up (POST /v1/prefix/warmup only): GenieDialog_reset → query(prefix, SENTENCE_BEGIN, noop) → GenieDialog_save
```

If a host cache entry exists but its restore fails, the dialog may already
have changed. The request fails before the query runs. Repeating warmup
only checks for the entry's presence and can return `already_cached` again.

To rebuild a broken entry, find its 16-digit hexadecimal key in the server's
`GenieDialog_restore failed` log. Send `DELETE /v1/prefix/cache/{key}` for that
key only. If the entry is in use (`409`), wait for the save or restore to
finish and retry the deletion. Retry the original request as a cache miss.

**If the full prompt still fails**, the dialog may need to be recreated.
With QAIRT 2.53.0, a missing KV file caused subsequent queries to fail even
after a successful reset. Reloading the same model on the affected slot
restored service. When the slot is idle, use `POST /v1/models/switch` with
its explicit `slot`, original `model_dir` and `config_file`. The default
`unload_first: true` leaves the slot empty if loading fails. Reapply any
LoRA adapter and strengths, then verify that the full prompt succeeds.

To rebuild the cache, send `POST /v1/prefix/warmup` with the same slot,
`system_prompt` and `enable_thinking` while that model and adapter are active.

For a cold measurement, check both `entries` and `sdk` in [GET /v1/prefix/cache](./API.md#get-v1prefixcache). An empty disk cache alone cannot establish a cold SDK cache.

> **On a LUT-embedding bundle a hit carries a second BOS.** libGenie's LUT
> encoder prepends the bundle's `bos-token` to whatever text it is given,
> whatever the sentence code, so the `SENTENCE_END` remainder of a hit gets one
> too and the model sees `[BOS, system…, BOS, user…]` — measured on gemma4 with
> verbose SDK logging: the warmed prefix `[2, 105, 9731, …]`, the remainder
> `[2, 105, 2364, …]`. A bundle whose embedding lives inside the context binary
> does not do this: there the SDK adds its BOS only on `SENTENCE_COMPLETE`,
> `BEGIN` and `REWIND`. It is the SDK's behaviour and the server leaves it
> visible; `usage.prompt_tokens` on a hit does not count the second BOS.
> **QAIRT 2.52.0 fixes this** (measured with the SDK's reproducer on Gemma 4 E2B).
>
> **On a sliding-window bundle (Gemma 4) the stock SDK (2.49.40 through 2.51.0) cannot restore a prefix longer than about
> 640 tokens**: the output of a hit goes wrong, and a longer prefix can kill the process. Keep the
> warmed system prompt under about 600 tokens, or do not warm that model up. Details and
> measurements: [Platform Notes](./PLATFORM_NOTES.md#prefix-cache-on-a-sliding-window-bundle-gemma-4).
> **QAIRT 2.52.0 fixes this as well**: a 1,540-token prefix restored on Gemma 4 E2B gives the same
> logits as the unrestored dialog.
> An SDK patched for these defects also removes the second BOS above.

> **A hit can change the output, for the same reason as the SDK's cache.** A hit
> restores the system turn and prefills the rest from there, so the rest starts a
> new prefill chunk where a miss, which runs the prompt whole, would not. On the
> Qwen3-0.6B bundle measured for the SDK's cache, splitting a prompt at a token
> position that is not a multiple of the prefill chunk (AR, 128 there) changed the
> greedy answer even with no cache involved, and a split at a whole number of
> chunks did not; on 2.52.0 the restore itself is exact (see the note above). We
> have not measured this through this server's cache. To keep hits identical to
> misses, make the warmed system prompt a whole number of AR-length chunks in
> tokens, counting the BOS the SDK adds, if any.

### What it costs, and when it pays

The SDK does not profile `GenieDialog_save`/`_restore` at all — there is no
such profile event type, and `apply-engine-state` covers a different path
(`qualla/dialog.cpp:2653`) — so the server times both calls itself and reports
them under `host_measured` in
[`GET /v1/server/profile`](./API.md#get-v1serverprofile), kept apart from the
SDK's own numbers.

Measured on SA8255P with `qwen3_4b_instruct_2507` (median of 3, `max_tokens: 4`):

| system prompt | TTFT on a miss | TTFT on a hit | saved | restore | save (once, at warmup) |
|---|---|---|---|---|---|
| 36 tokens | 183.5 ms | 181.8 ms | 1.7 ms | 2.7 ms | 20 ms |
| 72 tokens | 185.1 ms | 184.9 ms | 0.2 ms | 3.8 ms | 47 ms |
| 135 tokens | 360.4 ms | 183.7 ms | **176.7 ms** | 5.4 ms | 95 ms |
| 270 tokens | 537.3 ms | 184.1 ms | **353.2 ms** | 9.0 ms | 198 ms |
| 477 tokens | 712.2 ms | 183.5 ms | **528.7 ms** | 14.7 ms | 353 ms |

**Restoring is nearly free** — 3-15 ms, growing slowly with the state size.
What decides whether caching pays is not the restore cost but the AR-128
prefill batch (see [Profiling](#profiling-sdk-side-kpis)): a hit removes whole
batches of prefill, so

> **The prefix cache pays off once the system prompt is long enough to occupy
> a prefill batch of its own — about 128 tokens on these models.** Below that
> the system turn shares a batch with the rest of the prompt, a hit saves
> nothing measurable, and the few ms of restore make it a small net loss.

Note the asymmetry: saving costs 5-25x more than restoring (20-353 ms), but it
happens once per prefix, in warmup, off the request path.

## Grammar-Constrained Decoding

The Genie SDK (qualla) supports grammar-constrained decoding (the XGrammar backend) on two dialog types: `basic` — the type most bundles declare — and `eaglet`. Output can be constrained by JSON Schema, regex, or EBNF, with invalid tokens excluded via logit masking (including jump-forward acceleration).

There are two places a grammar can come from:

- **The request** (QAIRT 2.51.0 and later): `response_format` or `structured_outputs`. The server puts it on the slot's dialog with `GenieDialog_setGrammar` before the query. Field reference: [API § Structured output](./API.md#structured-output-response_format-structured_outputs).
- **The bundle**: a `grammar` block in `genie_config.json`. It applies to every request that does not bring its own, and works on every QAIRT version. Before 2.51.0 it is the only way, and changing it means reloading the model.

> [!NOTE]
> **A dialog type that does not implement grammar refuses it rather than
> ignoring it.** `Dialog::create()` gates on a `supportsGrammar()` virtual that
> only `basic` and `eaglet` override, so a `grammar` block on any other type —
> `ssd-q1`, for one — fails the load with `Dialog type '<type>' does not
> support grammar-constrained decoding. Supported types: "basic", "eaglet".`
> The SDK's own comment says the gate is there to stop a grammar block being
> silently ignored, so you get a startup failure (or an HTTP 500 from
> `/v1/models/switch`) rather than quietly unconstrained output.

### Per-request grammar

`response_format` (OpenAI) and `structured_outputs` (vLLM) are accepted on `/v1/chat/completions` and `/v1/completions`. JSON Schema, `json_object`, regex, a list of choices and an EBNF grammar are supported; the [API reference](./API.md#structured-output-response_format-structured_outputs) has the mapping.

**Whether a slot can take one is decided when its model loads.** It needs:

- QAIRT 2.51.0 or later (the API is new there);
- a `libGenie.so` with the grammar backend: the stock library has it, a rebuilt one does not up to 2.52.0 (on 2.53.0 it does if you supply XGrammar; [D3](./QAIRT_VERSIONS.md#d3--a-library-you-rebuild-has-no-grammar));
- a `basic` or `eaglet` dialog.

The symbol alone does not settle it: a rebuilt 2.51.0 library exports `GenieDialog_setGrammar` and fails every call. So the server calls it once, to disable grammar, and reads the result. It skips that call when the bundle has its own grammar, which proves the backend is there and which the call would remove. The startup log line `Slot '<name>' ready: ... grammar=...` says `per-request`, `bundle only` or `unavailable`, and `GET /v1/server/status` reports it per slot. A request with a grammar on a slot that cannot take one gets a `400` with `code: "grammar_not_supported"` and the reason. It is never answered unconstrained.

**What the dialog holds.** A request's grammar replaces the bundle's for that request; the next request without one gets the bundle's back, or none. A grammar identical to the one the dialog already holds is not compiled again.

**Compiling a grammar takes time**, and it happens under the slot's lock before the query. Measured on SA8255P with QAIRT 2.51.0 and a Qwen3-0.6B bundle:

| Call | Time |
|---|---|
| The first grammar in the process | about 0.5 s |
| Any later grammar (JSON Schema, regex, EBNF, choice) | **about 0.26 s** |
| Restoring the bundle's grammar | about 0.28 s |
| Removing the grammar | about 2 ms |

The size of the grammar hardly matters: a 40-property schema took as long as a one-line regex. Clients that alternate between different grammars pay this on every switch; clients that repeat one pay it once.

**A grammar the SDK cannot compile fails the request** with a `400` (on a stream, an `invalid_request_error` event), and the query does not run. The SDK's own message, for example XGrammar's `EBNF parser error at line 1, column 11`, is in the server's log, not in the response.

**Things to know before you rely on it:**

- **The grammar applies from the first generated token.** On Qwen3, a JSON object grammar makes the reply start with `{` even with thinking enabled.
- **Qwen3.5 text chat** opens the reasoning block in the template. With thinking enabled, a JSON grammar returns HTTP 400. `structured_outputs.choice` is allowed, and the reply includes `<think>\n` before the chosen text. Set `chat_template_kwargs.enable_thinking` to `false` for JSON or to compare the reply directly with a choice.
- **A small model can produce whitespace until `max_tokens`.** XGrammar's JSON Schema grammar allows any amount of whitespace between tokens, and Qwen3-0.6B sometimes emits newlines after `{` until it hits the limit (`finish_reason: "length"`). The SDK has no option to tighten that, so `structured_outputs.disable_any_whitespace` is refused. Set `max_tokens`, and check `finish_reason`.
- Grammar works with streaming, with non-streaming [generated-token logprobs](#logprobs), and with host cache hits and misses. The custom sampler receives masked logits. Whether native logprobs reflect the mask is unverified.
- **It is not available** on image or video requests (the VLM pipeline has no grammar API) or with prompt scoring (`echo` + `logprobs`).
- **On a stock library the reply ends with the terminal token** ([below](#verified-behaviour-and-one-known-defect)).

### Per-model grammar (bundle config)

Add a `grammar` block to `genie_config.json`'s `dialog.context`:

```json
{
  "dialog": {
    "context": {
      "size": 4096,
      "grammar": {
        "backend": "xgrammar",
        "type": "json-schema",
        "file": "grammar_schema.json"
      }
    }
  }
}
```

| Field | Value | Notes |
|---|---|---|
| `backend` | must be `"xgrammar"` | The SDK only implements XGrammar. Any other value makes `GenieDialog_create` fail (the server fails to start at startup time, or `/v1/models/switch` returns an HTTP 500). |
| `type` | `"json-schema"` (default) / `"regex"` / `"ebnf"` | The kind of schema. |
| `file` | path relative to the model directory (or absolute) | **A plain text file containing the schema/pattern/grammar definition itself** (its content is used, not its filename or a header). Resolved and verified like every other asset path, by `slots.load_dialog_config`. |

**Do not set** the `tokenizer-json` field. It's deprecated/ignored by the SDK (the vocabulary is now derived automatically from the already-loaded live tokenizer) — setting it has no effect other than a warning log.

### Your library must have XGrammar compiled in

The **stock** `libGenie.so` under `lib/aarch64-oe-linux-gcc11.2/` has XGrammar statically linked, so the configuration above, and the per-request grammar on 2.51.0, work as shipped.

> [!IMPORTANT]
> Up to 2.52.0, a `libGenie.so` **rebuilt from the SDK's own sources has no grammar backend at all** — including the fixed build that [QAIRT Version Issues](./QAIRT_VERSIONS.md#option-1--run-a-fixed-libgenieso-recommended-on-249x--250x-unless-you-need-grammar) recommends for the slot-wedge defect on 2.49.x and 2.50.x. With such a library, loading a model whose `genie_config.json` has a `grammar` block fails with `GenieDialog_create failed: -1` and `"Grammar backend configured but qualla was built without ENABLE_GRAMMAR"` in the log — at startup, or as an HTTP 500 from `/v1/models/switch` — and a per-request grammar is refused with `grammar_not_supported`. [D3](./QAIRT_VERSIONS.md#d3--a-library-you-rebuild-has-no-grammar) explains why the rebuild flag that message suggests does not help, how to supply the backend yourself, and gives a one-line check for your own library. On 2.53.0 the backend is in the source drop and you supply XGrammar yourself.

### Verified behaviour, and one known defect

On a stock 2.49.40.260810 library (SA8255P, `qwen3_0_6b` w4a16) all three kinds constrain the output correctly, including under `stream: true` and alongside `logprobs`. Stock 2.50.0.260828 and 2.51.0.260929 behave identically, terminal token included. On 2.51.0 the per-request grammar was checked the same way, with JSON Schema, `json_object`, regex, choice and EBNF.

One SDK defect affects all of them: **the response ends with the model's end-of-sequence token as literal text** (`<|im_end|>` for a ChatML model). The constrained part itself is correct — the JSON object is complete and schema-valid, the regex match is exact — but that trailing marker means a JSON-Schema-constrained response does not parse with `json.loads()`, and a regex-constrained one does not match its own pattern. **The server does not strip it**, so a client using this feature has to remove the trailing special-token string itself. Reported to Qualcomm with a reproducer and a proposed fix; a library rebuilt with that fix does not leak it ([D4](./QAIRT_VERSIONS.md#d4--grammar-leaks-the-terminal-token-into-the-text)).

## Profiling (SDK-side KPIs)

`GENIE_PROFILE: true` binds a `GenieProfile` handle to every text slot, and
`GET /v1/server/profile` returns what the SDK itself measured for the most
recent query on that slot. `host_measured` separately reports the latest
prefix save and restore times for that slot since the last model or LoRA
change. A read returns `503` if the slot has no model or its lock remains
busy for one second.

```bash
curl "$base_url/v1/server/profile?slot=chat"
```

```json
{
  "slot": "chat",
  "model": "qwen3_4b_instruct_2507-genie-w4a16-qualcomm_sa8775p",
  "summary": {
    "prompt_tokens": 25.0, "ttft_ms": 184.599, "prefill_tokens_per_s": 135.4,
    "generated_tokens": 32.0, "decode_tokens_per_s": 11.01, "generation_ms": 2815.63
  },
  "host_measured": {},
  "profile": { "header": {...}, "components": [ ... ] }
}
```

On a QAIRT 2.52+ libGenie the server clears the profile (`GenieProfile_clear`)
before each query, including prefix warmup. A warmup that finds an existing
entry skips the query and leaves the profile intact. Older versions
accumulate measurements for the current dialog and `summary` reads the
latest values. On all versions, loading a model creates a new SDK profile.
If allocating the new profile fails, the current dialog remains loaded
even with `unload_first: true`.

Read generation metrics before warming another prefix. A prefill-only
query generates no output, but some SDK builds report the previous
generation count for that query. The server preserves the SDK value.

`summary` is the handful of dialog KPIs flattened into familiar units;
`profile` is the SDK's JSON verbatim (it also carries `GenieDialog_create`
init time, and `apply-engine-state` / `lora-adapter-switching-time` when
those paths run).

**This is not part of the OpenAI surface, by design.** Chat and completion
responses are unchanged whether profiling is on or off — clients validate
those shapes, and this server keeps everything non-OpenAI under
`/v1/server/`. A profiling client asks for it explicitly.

| | |
|---|---|
| Enable | `"GENIE_PROFILE": true` in env_config.json |
| Runtime toggle | **not possible** — the profiler binds to the dialog *config*, before `GenieDialog_create` (`GenieDialog.h:216`), so it needs a restart. `GET` returns HTTP 409 while disabled |
| Scope | Text slots only. Profiling stays enabled across `/v1/models/switch`. Each new dialog has its own handle and measurements. |
| Retention | QAIRT 2.52+ clears events before each query. Older versions accumulate them for the current dialog. |
| Cost | none measurable: 3.017 s per request with it on against 3.014-3.015 s without |

Measured against host-side timing on the same request (4B, 25-token prompt,
32 generated): the SDK reports TTFT 184.6 ms and 11.01 tok/s decode, and the
client sees 3.017 s total against 0.185 + 2.816 = 3.001 s of SDK time — about
16 ms of HTTP, templating and ctypes overhead per request.

## VLM (Multimodal) Support

Image-input models like Qwen3-VL are supported via `genie_server/genie_node.py` (the `GenieNode`/`GeniePipeline` ctypes bindings — the generic plumbing layer), `genie_server/vlm_layout.py` (reads which node configs to load, how they connect, and which static tensors to feed straight from the bundle's own genie-app script or `metadata.json` — see [Bundle layout auto-read](#bundle-layout-auto-read)), and `genie_server/vlm_specs/` (one module per model family: preprocessing, node-topology defaults, and the prompt template). This is **a completely separate subsystem from the text-only `Slot`/`GenieDialog` path**, and has zero effect on any existing text-only endpoint's behavior.

If VLM slots are configured and `numpy` or `Pillow` is missing, startup logs a
warning and skips those slots. `/ready` returns `503` and lists them in `not_loaded`. Loaded text
slots can still serve requests and pass `/ready?slot=<text-slot-name>`.

### Configuration

Add a `VLM_SLOTS` key alongside `TEXT_SLOTS` in `env_config.json`. Set `POLL` for a shared text/VLM default,
or `poll` on a VLM slot to override it:

```json
{
  "VLM_SLOTS": [
    {"name": "vision", "device_id": 0, "model_root": "/models/qwen3-vl", "poll": false}
  ]
}
```

`model_root` needs nothing beyond what the bundle itself ships: `vlm_layout.py` reads which node configs to load, how they connect, and which static tensors to feed from the bundle's own genie-app script (or `metadata.json`, when the export carries one) — see [Bundle layout auto-read](#bundle-layout-auto-read) for the exact rule and the escape hatch for a layout it cannot read. When `device_id` is given, each node's HTP extension config is rewritten for NSP pinning using the same mechanism as `Slot` (`slots.pin_htp_device`).

`spec` names the VLM family (`vlm_specs.FAMILIES`: `"qwen3_vl"`, `"qwen3_5_vl"` or `"gemma4"`) explicitly. **Omitted, it is auto-detected** from the bundle's own `tokenizer.json` and node configs (`vlm_specs.detect_family`) — most deployments need nothing else. Pass it explicitly only when a bundle's tokenizer is ambiguous between families, or to force one. To support a new model, add one module under `genie_server/vlm_specs/` and register it in `FAMILIES` (the same idea as GenieX's `core/` vs `models/*.h` split — no other file needs to change); a new **bundle layout** of an already-supported model needs no code change at all.

#### Bundle layout auto-read

`vlm_layout.py` reads a bundle's node configs, connections, and static tensors in this order (first match wins):

1. An explicit override in the `VLM_SLOTS[]` entry — `pipeline_script` (a script to parse instead of searching for one), `node_configs` (`{role: path}`, skips layout-reading entirely), `static_tensors` (`{IO name: path}`, always applied on top of whichever source produced the rest). The escape hatch for a layout this module cannot yet read on its own.
2. The genie-app script: `metadata.json`'s `genie.pipeline` block first (with `genie.sample_inputs` as the static tensors), then a script file by name (`genie-app-script.txt`, `VLMScript*`, `LMMScript*`, `genie_app_image.txt`), then — failing those — any small text file directly under the bundle whose first line is `version` and that contains `pipeline create`.
3. Legacy fallback: the fixed `img-enc-htp.json` / `image-encoder.json` filenames this server hard-coded before this module existed, for a bundle that ships neither a script nor a `metadata.json` pipeline.

Each node's role (image-encoder / text-encoder / text-generator) is decided by its own config's top-level key, not by its name in the script — a missing or duplicate role is a startup error. A bundle that ships only a `dialog` config and no node configs (the GenieX pipeline format) is refused at startup with that reason; see [Platform Notes](./PLATFORM_NOTES.md#geniex-vlm-bundles-are-out-of-scope) for why.

**`"qwen3_5_vl"`** is Qwen3.5 with image input. Its vision side is Qwen3-VL's (same preprocessing, same markers); a bundle whose text-generator config sets `engine.model."linear-attention"` is detected as this family rather than `qwen3_vl`. The prompt ends as Qwen3.5's own chat template ends it — the empty think block, or `<think>\n` with `enable_thinking: true`, with the same default and the same reply prefix as a [`qwen3_5` text slot](#chat-template-selection-rules) — and the system text and user turn are trimmed as that template trims them. See [Platform Notes](./PLATFORM_NOTES.md#image-input) for what was checked on a device.

**`"gemma4"`** reads its patch grid from `vision-param` in the image-encoder config the layout points at: the encoder's position ids and pooling index are computed on the device from that block. It is read once, when the node is created, so **the patch grid is fixed per slot, not per image**. Every image is resized to `height` × `width` patches of 16 px whatever its aspect ratio, where Gemma 4's own processor would pick a grid per image; set `vision-param` to the grid that suits your input (for 16:9, `36` × `63`). `height` × `width` must not exceed the 2,520 patches the encoder was exported with, and both must be multiples of `pooling-kernel-size`. One image or video frame costs `height` × `width` / `pooling-kernel-size`² tokens (260 for 39 × 60, 64 for 24 × 24). A `video_url` is encoded one frame per step at that same grid (see [Video input](#video-input)); Gemma 4's own processor budgets 70 soft tokens per video frame against 280 per still, so **a slot meant for video wants the smaller grid** (24 × 24 for 512 × 512 frames), and images and video each at their own budget take two slots. The per-layer embedding tables, and the per-channel scale/offset files of a QAT export, are resolved against `model_root` like every other path — for a text slot's `genie_config.json` as well. If the bundle's `text-encoder.json` names a `context.bos-token`, libGenie prepends it to **every text segment**, so a prompt with N images carries it N+1 times; the server leaves that as declared, writes no `<bos>` of its own, counts those tokens in `usage`, and logs a warning at startup. Omit `bos-token` there to get the single `<bos>` Gemma 4's chat format has.

### Slot creation order (`SLOT_LOAD_ORDER`)

Only relevant when `TEXT_SLOTS` and `VLM_SLOTS` are both non-empty. QAIRT 2.49
makes the order consequential in both directions, so it is a config key rather
than a fixed choice:

| Value | Behavior |
|---|---|
| `"vlm-first"` (default) | VLM slots are created, then text slots. |
| `"text-first"` | Text slots are loaded, then VLM slots, with a validator-flag reset in between. |

Inside each VLM slot the order is fixed: the text-generator node is created
before the encoders, whatever order the bundle's script uses. The other order
fails on 2.49 and, for a bundle that fills one protection domain, on 2.51.0 too.
With an `info` log this leaves error lines on a load that succeeded. See
[Platform Notes](./PLATFORM_NOTES.md#node-creation-order-inside-a-vlm-slot).

Why the reset is needed: creating a `GenieDialog` for a text model whose backend
config uses `pos-id-dim`/`rope-theta` sets two **process-global** flags inside
libGenie. `pipeline::TextGenerator` calls `Dialog::validateDialogConfig()`
directly instead of going through `GenieDialogConfig_createFromJson`, so it never
clears them, and every later VLM text-generator node is rejected with
`Specify one config from pos-id-dim and positional-encoding`. With
`"text-first"` the server calls `GenieLib.reset_dialog_validator_flags()` between
the two phases, which clears the flags via the only API that resets them.

Why you might want `"text-first"`: for **two text models** on a dual-NSP target,
whether they co-exist depends on which one is created **first** — creating a
large model first makes the second `GenieDialog_create` fail with `err 1002`
(`QNN_COMMON_ERROR_MEM_ALLOC`) no matter which `device_id` each one is pinned
to. Loading the smaller text model first is what makes that co-residency
possible at all. How large "too large" is also depends on how the first model was
exported: a single-context-length bundle leaves more room than a
multi-context-length one of the same model. For a **text + VLM** pair the order
turned out not to matter — see the note below — so `"text-first"` there is just
a safe default.

> **Measured on SA8255P (QAIRT 2.49):** the ~4B `qwen3_vl_4b_instruct` does fit
> alongside a text model, **but only when the text bundle is exported at a
> single context length and the two slots are on different `device_id`.** Under
> those conditions *both* orders work, so `SLOT_LOAD_ORDER` is not what decides
> it — the bundle shape is. With a multi-context-length text bundle neither
> order fits, which is what earlier versions of this note reported. Two text
> models also co-exist: 0.6B + 4B, and — with single-context-length bundles —
> 1.7B + 1.7B and 1.7B + 0.6B. Read
> [Loading Two Models at Once](#loading-two-models-at-once) first, which
> documents what is and is not known about the limit.

### Request format

Sending an OpenAI-style `content` array (including an `image_url` part) to `POST /v1/chat/completions` automatically routes into the VLM path (the `model` field selects the target slot using the same rule as text slots — `_select_vlm_slot`; an explicit `"slot": "<name>"` in the body overrides it, same as `/v1/completions`/`/v1/chat/completions`'s text-slot behavior — see [Multi Text Slots](#multi-text-slots) — needed when two `VLM_SLOTS` entries load the same model directory, via `_select_vlm_slot_for_request`; unknown name → `404`):

```json
{
  "model": "vision",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": [
      {"type": "text", "text": "What is in this image?"},
      {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,<...>"}}
    ]}
  ],
  "stream": true
}
```

A single message can include multiple `image_url` parts (`vlm_specs.qwen3vl_build_prompt_segments` assembles them into an interleaved text/image segment list, including Qwen3-VL's `<|vision_start|>`/`<|vision_end|>` markers).

### Video input

A `video_url` part carries a sequence of frames the client already extracted, in the form vLLM uses for client-side preprocessing: base64 JPEGs joined by commas under a `video/jpeg` media type. The media type is the signal that these are frames, not a container — this server has no demuxer, so `data:video/mp4;base64,...` and friends are rejected rather than half-supported, and remote `http(s)` URLs are not fetched (same rule as images).

```json
{
  "model": "vision",
  "messages": [
    {"role": "user", "content": [
      {"type": "text", "text": "What happens in this clip?"},
      {"type": "video_url",
       "video_url": {"url": "data:video/jpeg;base64,<frame1>,<frame2>,<frame3>,..."}}
    ]}
  ],
  "media_io_kwargs": {"video": {"fps": 2.0}}
}
```

**Why this is not the same as sending the frames as `image_url` parts.** The ViT consumes `temporal_patch_size` frames per execution — 2 for Qwen3-VL. A still image fills that dimension by repeating itself, so N images cost N encoder steps; a video packs consecutive frames in pairs, so N frames cost N/2. Since a step costs 256 tokens of the text-generator's context either way, the video form fits **twice as much footage** in the same context, and gives the encoder two genuinely different frames to compare, which is what lets it describe motion rather than list N separate scenes.

`media_io_kwargs.video` is vLLM's key for the timeline metadata (OpenAI clients reach it with `extra_body={"media_io_kwargs": ...}`; it is a vLLM convention, not part of the OpenAI API). `fps` — a float, or a single-element list, which is how the Qwen examples write it — turns into a `<t seconds>` marker before each step, matching the format Qwen3-VL was trained on for video. `frames_indices`, the position of each supplied frame in the source video, places those markers for unevenly sampled frames. **Without an `fps` no markers are emitted at all**: the markers assert a real timeline to the model, and a made-up one is worse than none.

**Which rate `fps` means depends on `frames_indices`**, because vLLM keeps the two in separate fields and this one key has to carry both:

| | `fps` is | why |
|---|---|---|
| with `frames_indices` | the **source video's** frame rate | the indices are positions in that video, so a frame's time is `index / fps` — vLLM's `VideoMetadata["fps"]` |
| without | the rate the frames were **sampled** at | evenly spaced frames are all there is to go on, so frame *k* is at `k / fps` — the `fps` of `media_io_kwargs.video` itself |

A source rate sent without indices would date the whole clip wrong (30 fps reads as frames 33 ms apart), so **a `frames_indices` whose length does not match the frames supplied emits no markers** rather than quietly falling back to the other reading — the count disagreeing is the one signal available that the two are out of step.

Each marker dates the **step**, not its first frame: the ViT collapses the pair into a single visual chunk, and the reference implementation (vLLM's `Qwen3VLProcessor._calculate_timestamps`) times that chunk by averaging the group's first and last frame. Two frames at 2 fps are therefore `<0.2 seconds>`, not `<0.0 seconds>`, and the repeated frame of an odd tail leaves that step dated by its one real frame.

An odd frame count repeats the final frame to fill the last step, the same padding a still image gets.

**On a `gemma4` slot every frame is a step.** Gemma 4 has no temporal packing: each frame goes through the encoder on its own and costs `height × width / pooling-kernel-size²` tokens, written as `mm:ss <|image>`…`<image|>` with the frames joined by a space — what `Gemma4Processor` produces. The timestamp is the frame's own time from `fps` / `frames_indices` as described above, in minutes and whole seconds; without an `fps` none is written, where the processor would assume 24 fps. The processor budgets video frames at 70 soft tokens against 280 for stills, and a slot's grid is the only resolution it has, so give a slot that takes video the smaller grid.

### Limiting visual input

This section is about the text-generator's context. Memory is bounded separately, and on by default: `MAX_REQUEST_BODY_MB` caps the body, and `VLM_MAX_IMAGE_PIXELS` / `VLM_MAX_TOTAL_PIXELS` cap each image's pixels and a request's total, checked from the image headers before anything is decoded. They refuse what would exhaust the server's own memory; they do not stop a request that overruns the context from reaching the SDK. See the [settings table](#configuration-env_configjson).

`VLM_VISION_BUDGET_GUARD` checks vision tokens against the text-generator's `context.size` **before** the request reaches the NPU, and a request that does not fit comes back as a `400`, naming how many steps fit and why.

**It is off by default.** The default is what the SDK does, and what the SDK does here is not pretty. Measured on SA8255P (QAIRT 2.49.40.260810, Qwen3-VL 4B, context 4096, 256 vision tokens per step), sweeping the prompt one token at a time by padding the question. **A stock 2.50.0.260828 reproduces both the wedge and the process death unchanged**, checked with a standalone reproducer that uses nothing but `GenieNode.h` and `GeniePipeline.h`. **QAIRT 2.51.0.260929 fixes both**: the same reproducer gets status 4 (`GENIE_STATUS_WARNING_CONTEXT_EXCEEDED`) for the overrun, the pipeline answers normally after a reset, and 17 frames no longer kill the process. We have not yet measured 2.51.0 through this server, so the table below is 2.49.x and 2.50.x:

| Prompt tokens (vision + text) | Result |
|---|---|
| ≤ 3969 | answers normally |
| 3970 – 4096 | 0 tokens, `finish_reason: "length"`. **Nothing is damaged** — the same slot answers the next request, and 3969/3970 can be alternated indefinitely |
| > 4096 | 0 tokens, **and the slot is then wedged**: every later request, however small, fails in `GenieNode_setData` on the image encoder (`status=-1`, `WINDOW_ATTN_MASK`) until the process restarts. `GeniePipeline_reset` does not clear it |
| far past 4096 (17+ steps) | the process dies outright (`free(): invalid next size`) |

Two things in that table are worth reading twice. **The trigger is the prompt passing the context, not the number of images** — 15 steps with a long enough question (prompt 4142) wedges the slot exactly as 16 steps (prompt 4231) does. And **the useful ceiling is 127 tokens below the context**: 3969 is `context.size − 127`, the margin the AR128 prefill graph keeps for itself. The node config does not state the AR length, so the server cannot compute that line; it guards the wedge line instead, which it can.

**Decoding across the context does not wedge anything.** A prompt of 3940 with `max_tokens` 200 generates exactly 156 tokens, stops at 4096 on the nose with `finish_reason: "length"`, and leaves the slot healthy.

This is exactly the kind of thing this server refuses to paper over by default: a deployment that never sees the wedge cannot tell that the SDK has one. With the guard off an oversized request is still **logged at WARNING** before it goes through — saying what is about to happen is the opposite of hiding it — and `GenieNode.h`/`GeniePipeline.h` expose no way to ask how much room is left, so arithmetic on the host is the only guard available at all.

Turn it on when the deployment has to survive a client sending too many frames, and read a run taken with it on as the application's behaviour rather than the SDK's.

For a model with 256 vision tokens per step, the step budget is
`(context.size − prompt text tokens − generation reserve) / 256`, rounded down
and bounded below by zero. The reserve is the slot's `max_tokens`, or 256
when uncapped. With the guard off, a prompt that fits by itself but leaves
too little room for generation logs a truncation warning. A prompt that
already exceeds the context logs the warning about the slot wedging.

Subtracting the **whole** generation budget rather than the measured prompt is not about the wedge — decoding across the line is graceful, as above — it is so the answer is not cut off mid-sentence, and so that the 127-token prefill margin the host cannot read is absorbed by something. Lowering `max_tokens` therefore buys room for more frames, and vice versa; a slot configured below about 127 can still be handed a request that comes back empty, which costs a request rather than the slot. A slot whose config does not state a context size gets no check rather than a guessed one.

### Limiting generation length

A VLM request's own `max_tokens` **cannot be honoured**: up to QAIRT 2.50, `GenieNode.h`/`GeniePipeline.h`
have no per-request token limit, and no version has an abort, and the text callback's return value is
discarded, so nothing in the pipeline can be told to stop mid-generation. The one limit
the SDK does expose is the text-generator node's `max-num-tokens`, which Genie reads
**once, when the node is created**. The server fills that in from `VLM_SLOTS[].max_tokens`:

```json
{
  "VLM_SLOTS": [
    {"name": "vision", "device_id": 0, "model_root": "/models/qwen3-vl",
     "max_tokens": 1024}
  ]
}
```

| Value | Effect |
|---|---|
| omitted | **1024** (the default) |
| a positive integer | generation stops after that many tokens |
| `0` | **no cap** — generation runs until the model emits EOS or the context fills up |

Use a JSON integer from `0` to `4294967295`. Strings, booleans and fractions
are rejected at startup. `0` removes even a bundled `max-num-tokens` from
the in-memory text-generator configuration. The bundle files stay unchanged.

Because the value is baked into the node at creation time, changing it means editing
`env_config.json` and **restarting the server**. There is no endpoint to change it at
runtime, and it applies to every request on that slot. Confirm the value that took
effect in the startup log, which also says which family was detected and where its
layout came from:

```
VLM slot 'vision' ready: model=qwen3-vl device_id=0 family=qwen3_vl (layout: metadata.json genie.pipeline) max-num-tokens=1024
```

An uncapped slot logs `max-num-tokens=(uncapped)` instead.

#### What an uncapped slot actually does

Nothing stops a prompt that the model does not answer briefly ("describe this in as much
detail as you can", and so on) from generating until the context window is exhausted.
Measured on Qwen3-VL 4B (4096-token context, ~14 tok/s), same prompt and image:

| `max_tokens` | wall clock | tokens generated |
|---|---|---|
| `1024` | 72 s | 1024 |
| `0` (uncapped) | **318 s** | ~3800 (context exhausted) |

For those 318 seconds the request holds that VLM slot's lock, and **a client that
disconnects cannot stop it** — every other request to the slot waits. The output is also
cut off mid-sentence when the context runs out. Raising the cap costs proportionally more
time; removing it entirely bounds a single request only by the context window.

Set `max_tokens` to `0` when you deliberately want the longest answer the model can
produce and nothing else is competing for the slot. Otherwise keep a cap.

#### `finish_reason`

Whichever limit stopped the generation, the response reports `finish_reason` as
`"length"`; a natural EOS stop reports `"stop"`:

| How generation ended | `finish_reason` |
|---|---|
| model emitted EOS | `stop` |
| hit `VLM_SLOTS[].max_tokens` | `length` |
| context window filled (uncapped, or a cap larger than the context) | `length` |

A context-exhausted response still returns `200` with the text produced so far — the
truncation is reported through `finish_reason`, not as an error. Note that
`usage.completion_tokens` reflects what was actually generated, which for a VLM request
may exceed the `max_tokens` the client asked for, since that value is ignored.

### Gemma 4: text slot vs VLM slot

A Gemma 4 LMM bundle can be loaded either way — as a text slot through its `genie_config.json`, or as a VLM slot through its three node configs — and the two paths differ in more than image input. Loading one bundle both ways at once holds its text generator twice; that has not been measured.

| | `TEXT_SLOTS` | `VLM_SLOTS` with `"spec": "gemma4"` |
|---|---|---|
| Reads from the bundle | `genie_config.json` (a text-only bundle's, or an LMM bundle's own) | `image-encoder.json`, `text-encoder.json`, `text-generator.json` |
| Input | text | text, `image_url` and `video_url` (one encoder step per frame, `mm:ss` timestamps) |
| Conversation | the whole `messages` history, rendered with the `gemma4` template | the system message and the **last** non-system message only; every request starts from a reset pipeline |
| Text as sent | used as is | system and text parts trimmed, as Gemma 4's chat template does |
| Leading BOS | one: the SDK's when `dialog.context.bos-token` is set, otherwise the template's | text-encoder `bos-token` set: the SDK adds one **per text segment** (N images → N+1) and the template writes none; unset: the template writes one |
| Image resolution | — | one patch grid per slot (`vision-param`); every image and video frame is resized to it |
| `max_tokens`, `stop` | per request | per slot (`VLM_SLOTS[].max_tokens`); the request's values are ignored |
| `tools` | gemma4's own tool-call dialect | ignored |
| `stream: true` | token by token; with `tools`, only a possible call is held back until it is resolved ([API](./API.md#function-calling-tools)) | token by token (`tools` are ignored) |
| `logprobs` | supported | 400 |
| Stream disconnect | Cancels queued work or aborts the running query | Cancels queued work. A running pipeline continues to completion |
| Prefix KV cache | the system turn; on a LUT-embedding bundle a hit carries a second BOS | not available |
| `/v1/models/switch`, LoRA, grammar | as for any text slot | not available |
| `GENIE_PROFILE` | supported | not available |
| `usage.prompt_tokens` | the rendered prompt + the SDK's BOS | the rendered text segments + the text-encoder's BOS per segment + `height × width / pooling-kernel-size²` per image |

`enable_thinking` changes nothing on either path: the `/no_think` switch it drives has no gemma4 equivalent (see [Chat Template Selection Rules](#chat-template-selection-rules)).

### Out of scope for V1 (known limitations)

`GenieNode.h`/`GeniePipeline.h` **don't have** the following APIs that `GenieDialog` has, so the VLM path doesn't support:

- **Per-request `max_tokens`/`stop`**: no way to enforce these at the SDK level. They're accepted but ignored (there's no `GenieDialog_setMaxNumTokens`/`setStopSequence` equivalent). QAIRT 2.51.0 adds a per-execution token limit for the text-generator node (`GenieNode_setValue`), which this server does not use yet; there is still no stop-sequence equivalent. Generation length is bounded per slot instead — see [Limiting generation length](#limiting-generation-length).
- **Aborting on client disconnect**: `GeniePipeline_execute()` is a blocking call — once started, it can't be stopped before it finishes naturally (there's no `GenieDialog_signal` equivalent). The server keeps running inference to completion even after a disconnect, and that VLM slot's lock is held until it finishes naturally.
- **Multi-turn conversation**: always single-shot (`pipeline.reset()` is called on every request). No conversation history is kept.
- **Hot-swapping via `/v1/models/switch`, LoRA, prefix KV cache, grammar constraints**: these are either `GenieDialog`-only APIs, or simply not implemented yet in V1. A request with `response_format` or `structured_outputs` and an image is refused with a `400` rather than answered unconstrained.
- **Fetching remote-URL images**: only `data:` (base64) URLs are supported. `http(s)://` etc. are explicitly rejected with a 400 (so an embedded/automotive server never makes unexpected outbound network calls).

## API Reference

Every endpoint, grouped by purpose, lives in **[API.md](./API.md)** — request and response shapes, status codes and the error envelope.

## Feature dependencies

The base install includes FastAPI, Uvicorn and Python's Hugging Face (HF) `tokenizers`. A text slot can also load the standalone tokenizer from a compatible libGenie (QAIRT 2.52+). Both need the model's tokenizer file.

| Feature | Requirements | If unavailable |
|---|---|---|
| Text prompt counts and budgets | HF or SDK tokenizer selected by `TOKENIZER_BACKEND` | Whitespace estimate for string prompts |
| Token-ID prompts | Loaded text tokenizer | HTTP 400 |
| Native generated-token logprobs | Text tokenizer and SDK logprobs callback (QAIRT 2.52+). No NumPy needed | Without the native API the server selects legacy sampling. A missing callback during generation returns HTTP 400 |
| Legacy generated-token logprobs | Text tokenizer, custom sampler and NumPy (`.[logprobs]`) | HTTP 400 |
| Prompt scoring on any SDK | Same as legacy sampling, plus [scoring enabled](#logprobs) | HTTP 400 |
| VLM execution | NumPy and Pillow (`.[vlm]`) | Configured VLM slots are skipped. Global `/ready` and requests for unavailable VLM slots return 503. Loaded text slots remain usable |
| VLM text counts | HF tokenizer from the pipeline bundle | Whitespace estimate for each text segment. Vision tokens are calculated separately |

## Token counting

For text generation the server counts each rendered prompt once with the model's host tokenizer (`TOKENIZER_BACKEND`). It uses that count to check the context window, set the default `max_tokens` and report `usage` in both regular and streaming responses. Switching models after inference preserves the answering model's count and vocabulary for `logprobs`.

The text tokenizer encodes the rendered prompt without automatically adding special tokens. The server adds one to the count when the SDK prepends a configured BOS (see [Chat Template Selection Rules](#chat-template-selection-rules)). Explicit tokens in the prompt are preserved.

**When the selected backends cannot load a tokenizer**, the slot warns and uses `len(text.split())` for the text. This can severely undercount languages without spaces. Measurements against the Qwen3 tokenizer show the scale of the error.

| Sample | Real tokens | `split()` | Off by |
|---|---:|---:|---:|
| English paragraph | 43 | 33 | 1.3x |
| Japanese paragraph | 55 | **1** | 55x |
| Japanese, four paragraphs | 216 | **1** | 216x |
| Chinese sentence | 24 | **1** | 24x |
| Thai sentence | 35 | 3 | 12x |
| Korean sentence | 30 | 8 | 3.8x |
| JSON with no spaces | 17 | **1** | 17x |

A language that does not put spaces between words counts as roughly **one token per sentence**, and a compact JSON tool-call payload counts as one token however long it is.

The consequences go beyond wrong `usage` numbers:

- **The context-overflow check stops working.** A prompt that genuinely exceeds the context window counts as a handful of tokens, passes the check, and reaches the SDK — which is the failure this check exists to prevent, since the model then has no room to generate and returns an empty reply with `finish_reason: "length"` and no explanation.
- **The default `max_tokens` becomes almost the whole context.** It is computed as context size minus prompt tokens, so undercounting the prompt leaves a budget the prompt has already spent.
- **Anything downstream that meters tokens is wrong**, including `lm_eval` accounting and any per-request cost or quota tracking a caller layers on top.

**VLM slots use only the HF tokenizer for text.** The server looks for `tokenizer.json` in the text-generator config and then the text-encoder config. It counts each rendered segment separately, including template markers and the BOS added by the encoder. `TOKENIZER_BACKEND` has no effect on this path. On a Gemma 4 E2B LMM bundle with one image this comes to 286, exactly the prefill the SDK's verbose log shows (15 + 9 text, 2 BOS, 260 vision); counting only the request's own words, as earlier versions did, gave 271.

The visual half cannot be tokenized at all: the image never becomes text on the host (the image-encoder node emits embeddings straight into the pipeline), and neither `GenieNode.h` nor `GeniePipeline.h` hands the count back. `prompt_tokens` therefore adds a **derived** figure — encoder steps x the spec's tokens per step (256 for the 512x512 Qwen3-VL export) — to the tokenized text. The derivation is confirmed by where the context actually runs out: the 4096-context bundle takes 15 steps and fails on the 16th, which is exactly 16 x 256.

Two consequences worth knowing. The number is exact for the model's context arithmetic but is **not** something the SDK reported, so it will drift from the truth if a future export changes the merge or patch size without the spec following. And `prompt_tokens` is now dominated by the images: a 28-frame video reports ~3600 where the same request used to report 20.

Check startup and model-switch logs per slot. An HF load failure can be followed by a successful SDK load in `auto` mode. A warning about counting by whitespace means the slot actually uses the estimate.

## Logprobs

[Completions](./API.md#post-v1completions) and [chat](./API.md#post-v1chatcompletions) report generated-token logprobs for non-streaming text requests. Completions uses `logprobs: 1` through `20` and disables the feature at zero. Chat uses `logprobs: true` and returns the chosen token's logprob even with zero alternatives. See [Feature dependencies](#feature-dependencies).

**Native generation.** When libGenie exposes the logprobs API (QAIRT 2.52+), the SDK samples with its usual penalties and reports the chosen token and alternatives through `GenieSampler_registerLogprobsCallback`. The values are log-softmax of the raw logits at temperature 1. The effect of a grammar mask on these native values is unverified.

**Legacy generation (deprecated).** Without the native API, the custom sampler receives float32 logits, computes log-softmax with NumPy and chooses tokens on the host using greedy or temperature/top-k/top-p sampling. Unspecified settings use the model defaults. Results can differ from SDK sampling with penalties. With grammar constraints the custom sampler receives masked logits. Its log-softmax cost was about 1–2 ms per token on the measured target.

If a token arrives before the expected callback, the server stops the query and returns HTTP 400 with `logprobs_not_supported`. The slot remembers the missing callback separately for native logprobs and the custom sampler used for scoring. Loading a new model clears both results. A scoring callback that stops partway through a prompt produces HTTP 500 because a short list would shift every score. On Qwen3-0.6B the custom sampler callback was missing in the QCS9075 Ubuntu QAIRT 2.46 packages. QAIRT 2.50.40 invoked it, but its unpatched reset path failed after longer generation. See [QAIRT Version Issues](./QAIRT_VERSIONS.md).

**Prompt scoring** (`echo: true` + `logprobs: 1` through `20`, the shape lm_eval's loglikelihood tasks send): the server uses the custom sampler on every SDK version. It prefills only the first prompt token, then **teacher-forces** every following prompt token through the decode loop, recording P(token_i | tokens_<i) at each position — exact loglikelihood and `is_greedy`, with `token_logprobs[0] = null` (the first token's probability is undefined, same as OpenAI's `echo`). For token-ID prompts (what lm_eval sends with `tokenizer_backend=huggingface`), the server checks ID alignment before returning scores. **Each request runs its whole prompt at decode speed** (a 500-token document at 20 tok/s ≈ 25 s), so it is gated:

- disabled by default; enable with `POST /v1/server/prompt_logprobs {"enabled": true}` (or `PROMPT_LOGPROBS: true` in env_config.json), check with `GET /v1/server/prompt_logprobs`;
- The SDK receives the first token as text. If it contains a NUL or the host tokenizer cannot convert it to text and back to the same single ID, the server rejects the entire batch with HTTP 400 before inference. This can happen when the first token contains only part of a UTF-8 character. One ID with no trailing generation needs no inference and skips this check.
- Each prompt must fit `PROMPT_LOGPROBS_MAX_TOKENS` (default 4096). The server also checks the model context using the re-encoded first token, any SDK BOS, the forced IDs and the optional generated token. An exact fit is allowed for scoring. An overflow rejects the entire batch before inference with HTTP 400 `context_length_exceeded`. Scoring usage counts the supplied prompt IDs.
- the watchdog auto-scales with prompt length; `GET /v1/server/status` shows a `scoring prompt` phase with progress;
- `max_tokens` must be 0, 1 or omitted. 0 scores the prompt and nothing else; **1 is
  lm_eval's loglikelihood shape** — it appends one genuinely generated token, which
  lm_eval then slices back off (`token_logprobs[ctxlen:-1]`). Anything larger is a 400.

See [examples/lm_eval](../examples/lm_eval) for a runner script, the install
incantation lm_eval needs, measured timings, and how to compare a board run with
the same model in fp32.

If a forced EOS ends scoring before all expected steps, the server returns HTTP 500. Prompt scoring applies to basic dialog configs (not spec-dec/lookahead variants). For what the returned numbers mean against a GPU reference, see [Reading scored logprobs](#reading-scored-logprobs).

### Reading scored logprobs

The scoring path itself was verified against HF transformers on SA8255P
(`qwen3_0_6b`, QAIRT 2.49) — tokenization matches exactly, there is no
off-by-one in the teacher-forced prefix, and the result is bit-identical
across `temperature` 0 / 1 / 2 and `top_p`, i.e. it reports the model's
distribution and not the sampling one.

**The values themselves will not match an fp32 reference, and the gap is not
small.** Measured on that board against `Qwen/Qwen3-0.6B` in fp32:

| | |
|---|---|
| Correlation, per-token logprobs | 0.84 |
| Mean absolute difference | **1.06 nats** (67 token positions) |
| Max absolute difference | 6.76 nats |
| Positions agreeing within 0.5 nats | 51% |
| **Top-1 next-token agreement** | **64%** |

That last row is the one to internalize: the deployed model is a **w4a16**
export, and it does not even pick the same most-likely token as its fp32
original at roughly a third of positions. The logprobs are a faithful readout
of the quantized model — they are not, and cannot be, a readout of the
original one.

**How to use the numbers:**

- **Compare a board against itself.** Quantization/export changes, KV-cache
  settings, prompt formatting — all valid A/B comparisons on one target.
- **Do not compare a board score against a published fp32 leaderboard number.**
  Differences of a few points say nothing about the server.
- **Prefer `acc` over `acc_norm`.** On an 8-item hellaswag sample the summed
  loglikelihood picked the same ending as fp32 HF on **8/8** items, while the
  length-normalized variant diverged on 2/8: dividing by token count amplifies
  per-token deviation on short continuations. Report both if you report either,
  and treat `acc_norm` as the noisier one.
- **Rank-based tasks survive, margins do not.** Multiple-choice ranking held up
  in this sample, but a task whose items hinge on sub-nat differences between
  candidates will be dominated by quantization noise.
- **A quantized model can legitimately score higher.** In the same sample the
  board's `acc_norm` was 2/8 against HF's 1/8. That is noise, not an
  improvement — do not read small wins as real.

What this verification did *not* establish: that the residual gap is entirely
quantization. Proving that needs an fp32 run of the same exported graph, which
the toolchain does not provide; the evidence is circumstantial (the deviation
shows no shift, sign, or scale structure that would point at the server) but
consistent.

## Switching Models and LoRA

A typical operational sequence (2-slot configuration, swapping out only the `chat` side):

```bash
# 1. Check current state (every slot)
curl $base_url/v1/server/status

# 2. Wait for the target slot's inference to finish (optional — /v1/models/switch itself
#    also blocks on that slot, so this isn't strictly required)
curl "$base_url/v1/server/idle?slot=chat"

# 3. Switch the model on the chat slot (tool_call keeps running without interruption)
curl -X POST $base_url/v1/models/switch -H 'Content-Type: application/json' -d '{"slot": "chat", "model_dir": "llama3-8b-htp"}'

# 4. Apply a LoRA to that slot
curl -X POST $base_url/v1/lora/apply -H 'Content-Type: application/json' -d '{"model": "llama3-8b-htp", "engine": "primary", "lora_adapter_name": "finetune-v2"}'
#    Then set its strength, even the default of 1: applying alone leaves the wrong one (QAIRT_VERSIONS D12)
curl -X POST $base_url/v1/lora/strength -H 'Content-Type: application/json' -d '{"model": "llama3-8b-htp", "engine": "primary", "tensor_name": "lora_alpha_0", "alpha": 1.0}'

# 5. Verify it applied
curl "$base_url/v1/lora/current?model=llama3-8b-htp"
```

Every one of these operations acquires the target slot's own lock, so it's safely serialized against inference requests to that slot while **never affecting other slots' inference at all**. After switching, that slot's `chat_template`, `active_model_id`, and prefix cache namespace all switch over to the new model automatically.

## Open WebUI

Open WebUI works against this server with no server-side configuration, but
**what it sends changes between its releases**, and one of those changes can
make replies come back empty on a small-context model. The versions below are
data points, not a compatibility matrix — a release we have not tried may need
the same step, a different one, or none.

| Version | When | Result |
|---|---|---|
| v0.6.18 | 2026-08-22 | Works as shipped. Model list, chat and streaming all fine; **zero 4xx/5xx** on the board across the session |
| 0.11.0 | 2026-08-22 | Works **after unchecking the built-in tools** (below) |

```bash
docker run -d --name open-webui -p 3001:8080 \
  -e WEBUI_AUTH=False \
  -e WEBUI_SECRET_KEY=<any fixed string> \
  -e OPENAI_API_BASE_URL=http://<board>:8080/v1 \
  -e OPENAI_API_KEY=dummy \
  -e ENABLE_OLLAMA_API=false \
  -e ENABLE_EVALUATION_ARENA_MODELS=false \
  -v open-webui:/app/backend/data \
  ghcr.io/open-webui/open-webui:<the tag you intend to run>
```

### Direct Connections need `CORS_ALLOW_ORIGINS`

The setup above has Open WebUI's backend call this server, which needs no
CORS. Open WebUI's
[Direct Connections](https://docs.openwebui.com/features/chat-conversations/direct-connections/)
are different: each user adds a connection under User Settings → Connections,
and the **browser** then calls the API itself, bypassing the backend. That is a
cross-origin request, and since CORS is off by default the browser refuses it.
To use a Direct Connection to this server, list the origin you open Open WebUI
at:

```json
"CORS_ALLOW_ORIGINS": ["http://<the host you browse to>:3001"]
```

The origin is scheme, host and port exactly as the browser's address bar shows
it, with no path. Whatever page is served from that origin can then call every
endpoint of this server, model switching included.

### Empty replies: check the built-in tools first

Open WebUI ships built-in tools — knowledge bases, memories, notes, tasks,
automations, calendar — and **some versions send all of them as a `tools`
block on every chat request**. Rendered into the prompt that came to **~5,800
tokens** in 0.11.0, more than the 4,096-token context of the Qwen3 exports, so
the model has no room left to generate and the reply is empty.

**Unchecking the built-in tools in Open WebUI's tools menu fixes it** — that is
what we did on 0.11.0. If a newer release still sends something large by
default, the same check is where to start; if it sends something else that does
not fit, the size is what matters rather than the feature's name. The other
ways out are a model with a larger context, or a version that does not send
them (v0.6.18 does not).

The server does not hide this behind an empty `200`. A prompt that does not fit
gets OpenAI's `400 context_length_exceeded`, naming both numbers, so you can
tell "the client sent too much" from "the model said nothing":

```json
{"error": {"message": "This model's maximum context length is 4096 tokens. The input uses 5790 tokens. Please shorten the input to leave room for generation.",
           "type": "invalid_request_error", "param": "messages", "code": "context_length_exceeded"}}
```

### Two more things a version can change under you

Both of these were 0.11.0 behaviours that v0.6.18 did not have, which is the
point: expect the next release to differ again.

- **The model list is validated before anything is posted.** 0.11.0 refuses to
  send to a model whose `/v1/models` entry lacks the legacy `root` / `parent` /
  `permission` fields — the model appears in the picker and nothing happens. We
  return those fields now. A version that wants some *other* field would look
  identical from the outside, so if the picker shows a model and posting does
  nothing, compare a `GET /v1/models` response against what that version
  expects.
- **Streamed replies may not come back through the HTTP response.** 0.11.0
  renders them through its own websocket channel. That is invisible to this
  server, but it changes where you look when debugging the UI rather than the
  API.

### Settings worth getting right up front

Four Open WebUI settings cost us time, and none of them are version-specific:

| Setting | Why |
|---|---|
| `WEBUI_SECRET_KEY` | Unset means a **new JWT signing key on every container start**, so every existing session breaks. Symptom: a sign-in/sign-out loop, `No token found in localStorage` in the browser console. |
| `OPENAI_API_BASE_URL` | Only **seeds the database on first run**. Changing the env var later does nothing — the stored value wins. Fix it in Admin → Connections, or start from a fresh volume. |
| `ENABLE_EVALUATION_ARENA_MODELS=false` | Otherwise `arena-model` appears in the model list; selecting it with no arena models configured makes the frontend fail silently. |
| Task model | Title/tag/follow-up generation runs on a "task model" that defaults to empty, which fails with `Model '' was not found`. Point it at a real model in Admin → Interface, or turn those features off. |

**Turn the background tasks off for a slow target.** Title, tag and follow-up
generation each fire an extra chat completion, and a slot processes requests
one at a time — on a 4B at ~11 tok/s that is several seconds of extra work per
message.

What the server actually sees, for capacity planning: Open WebUI polls
`GET /v1/models` frequently (66 times against 34 chat completions in our
session — it is a cheap in-memory response) and sends the whole conversation
each turn, so TTFT grows with the history (184 ms → 358 ms → 535 ms over three
turns as the prompt crossed AR-128 batch boundaries). It always includes a
system message, so [prefix caching](#prefix-kv-cache) applies — warm it if
your deployment uses a long system prompt.

## Integration Testing

[tests/integration/](../tests/integration/) contains a host-side runner that exercises every feature area of a live device over the REST API (health, completions/chat/streaming, stop sequences, prefix cache, tools, logprobs, prompt scoring, performance policy, hot-swap, LoRA, VLM) and writes a Markdown + JSON report — including a dedicated incident section if the server dies mid-run. See its README for usage; `--base-url` overrides the config's target address.

## lm_eval Integration

See the [lm_eval examples](../examples/lm_eval/README.md) for installation,
commands and reference comparisons. With `lm_eval` 0.4.13, `base_url` is
the complete POST URL.

| Backend | Path | Input |
|---|---|---|
| `local-completions` | `/v1/completions` | The wrapper sends text and uses a matching tokenizer locally to locate the scored tokens. |
| `local-chat-completions` | `/v1/chat/completions` | Use `--apply_chat_template` to send messages. The server renders the slot's template. |

Multiple-choice tasks such as HellaSwag need [prompt scoring](#logprobs).
With scoring disabled, an `echo: true` + positive `logprobs` request returns `400`. Start with
a small `--limit` since the whole prompt runs at decode speed.

Keep `num_concurrent=1` per slot. To use two text slots with distinct model
IDs, set `model` to the desired `active_model` from `/v1/server/status` in
each process. Configure prompt scoring once for both processes. The
setting is shared across slots, so concurrent wrappers can interfere.

## BFCL (function-calling benchmark)

[BFCL](https://gorilla.cs.berkeley.edu/leaderboard.html)'s open-source handlers
speak `/v1/completions`, so it runs against this server unchanged. See
[examples/bfcl](../examples/bfcl) for a runner script, the install notes, and
per-category timings.

**BFCL bypasses this server's chat template and tool parsing.** Each handler
builds its own prompt — Hermes from the HF tokenizer's chat template, or
gemma4's markers for the gemma4 handlers — sends raw text to
`/v1/completions`, and parses the calls out of the reply on its own —
`/v1/chat/completions`, `tools`, `tool_choice` and `TOOL_CALL_RECOVERY` play no
part. That is correct for a leaderboard, but it means **a model whose
`<tool_call>` marker is unreliable scores far below its ability and this server's
recovery cannot help**: a correct call whose marker came out mangled is scored
`Wrong number of functions.` A score from such a model is a lower bound, not a
figure to compare against the public leaderboard. `examples/bfcl/README.md`
covers how to tell the two apart.

## Performance policy

`POST /v1/server/performance_policy` hands the SDK a `Genie_PerformancePolicy_t` — nine values from `burst` down to `extreme_power_saver` — which is meant to reach the HTP backend's power/clock driver and trade speed against power.

**Whether the device honours it is target-dependent, and you should not assume it does.** Measured on an SA8255P running as a hypervisor guest: all nine policies produced the same numbers. Across 9 policies x 4 interleaved rounds (36 streamed runs, 4B model, 378-token prompt), median TTFT spanned 561.8-566.2 ms and decode 10.79-10.83 tok/s — a 0.8% and 0.4% spread, with `burst` and `extreme_power_saver` indistinguishable. The spread *within* a single policy was wider than the spread *between* policies. Baking the profile into the model bundle's HTP backend extension config and restarting made no difference either, so this is the device ignoring the profile rather than the runtime call being dropped.

Two things follow for anyone using this endpoint:

- **The GET is not evidence.** It returns the value the SDK stored, not a reading from the device, so a policy that round-trips perfectly may still be doing nothing. Only a timed measurement tells you whether a policy has an effect.
- **Measure before you rely on it.** On a target where the policy does work, pinning `burst` is worth doing before a benchmark. On one where it does not, pinning it is harmless but buys nothing.

Note the measurement above is of speed only — no power draw was measured. A policy that changes neither latency nor throughput is unlikely to be saving power, but that is an inference, not a result. If you need the power side of the trade, measure it directly.

The API is left in place because it costs nothing and the answer differs per target. If you are bringing this server up on new hardware, run a few timed generations under `burst` and under `extreme_power_saver` before deciding whether the policy is a knob you have.

## Benchmarking

Recommended steps for getting reproducible benchmark numbers:

1. Pin the target slot's performance policy with `POST /v1/server/performance_policy {"model": "...", "policy": "burst"}` — on a target where the policy has an effect this removes a source of variance, and where it has none it costs nothing. See [Performance policy](#performance-policy).
2. Wait for that slot to be free with `GET /v1/server/idle?slot=<name>`, then start measuring.
3. TTFT (Time To First Token) is automatically logged as `TTFT [<request_id>] slot=<name> cache=<HIT|MISS|SDK|NONE> <ms>ms` (logged by the shared generation engine for `/v1/completions` and `/v1/chat/completions` alike). See [Prefix KV Cache](#prefix-kv-cache) for the meaning of each marker.
4. `GET /v1/server/status`'s `slots[].context_occupancy` lets you monitor each slot's KV cache usage between phases without blocking inference.
5. For multi-turn/long-context benchmarks, pre-caching the system prompt with `POST /v1/prefix/warmup` lets you measure without the first request's prefill time skewing the result.
6. To benchmark two slots at once, run this procedure independently for each slot (they never block each other).
7. After benchmarking, it's recommended to restore `POST /v1/server/performance_policy {"policy": "balanced"}` (or whatever the target's default is).

## Troubleshooting

| Symptom | What to check |
|---|---|
| Exits immediately at startup with `sys.exit(1)` | Check that `env_config.json` exists, and that each slot's `model_root`'s `genie_config.json` and its referenced files (tokenizer/extensions/ctx-bins) actually exist. Look for `Required asset not found` / `GenieDialogConfig_createFromJson failed` / `Failed to load model for slot '<name>'` in the logs. |
| `libGenie.so` fails to load | Check the `QAIRT_SDK_ROOT`/`ADSP_LIBRARY_PATH` settings and that `lib/aarch64-oe-linux-gcc11.2/libGenie.so` actually exists. Fix the path if your target platform differs. |
| The response doesn't match the expected template | Check the relevant slot's `active_model` via `/v1/server/status` (or the startup log's `Slot '<name>' ready: model=... template=...`). Either set `CHAT_TEMPLATE` explicitly, or include a hint string (`llama3`/`llama2`/`mistral`) in the model directory name. |
| `finish_reason` doesn't match expectations | `"length"` means the generation hit `max_tokens` (counted server-side) or the SDK reported `GENIE_STATUS_WARNING_CONTEXT_EXCEEDED`. An unexpected SDK abort ends the request with an error. |
| Requests never reach the second slot | Check via `GET /v1/models` or `GET /v1/server/status` whether the request's `model` field exactly matches the target slot's `active_model_id` (= its model directory name). Any non-matching string always falls back to the primary slot (`slots[0]`), by design. |
| LoRA still applied after switching models | On a successful `/v1/models/switch`, that slot's `active_lora_adapter` is automatically reset to `""`, but if the SDK's internal state disagrees, check the real value with `/v1/lora/current?model=...`. |
| Prefix warmup returns `422` | If the target slot's model template is llama2/mistral, the system prompt gets folded into `[INST]` and can't be split/cached — this is by design. |
| `device_id` was set but the NSP isn't pinned | Check the startup log for a `device_id=... requested but ... has no dialog.engine.backend.extensions file to patch — NSP pinning skipped` warning. Pinning is impossible if the model's `genie_config.json` doesn't reference an HTP backend extension config file. |
| A slot suddenly fails every request with `GenieDialog_query failed [...]: -1` / `batch dispatch failed` in the logs | The slot is wedged: a stock QAIRT 2.49.x or 2.50.x `libGenie.so` and a model exported at several context lengths (2.51.0 fixes this). The request that caused it succeeded and returned normally; the failures start with the one after. `GenieDialog_reset()` does not recover it. **Recovery**: reload that slot with `POST /v1/models/switch {"slot": "<name>", "model_dir": "<same model>"}`. **Prevention and the full explanation**: [QAIRT Version Issues](./QAIRT_VERSIONS.md#d1--a-stock-library-wedges-a-slot). |
| The logs say nothing about what the SDK is doing | libGenie logs nothing unless a logger is bound to the config a handle was created from — its internal `__INFO`/`__ERROR` are no-ops otherwise, so a failure inside the SDK can leave no trace at all beyond the status code the API returned. Set `"GENIE_LOG_LEVEL": "error"` (or `"info"` for engine setup decisions) in env_config.json and restart. The lines come out on the server process's stdout as `Genie:  <ms> [ LEVEL ] ...`, written by the SDK rather than through Python logging. |

## Limitations

- **This server does not guard against the stock-library slot wedge of QAIRT 2.49.x and 2.50.x**, and does not detect or recover from it — a wedged slot keeps failing until something reloads its model. Preventing it is a deployment choice, not a server setting: use 2.51.0 or a patched library; see [QAIRT Version Issues](./QAIRT_VERSIONS.md).
- One slot = one `GenieDialog` handle processed serially. The number of concurrent inferences is capped at the number of slots (just 1 in a single-slot configuration), and the number that actually overlap is capped by the NSP cores underneath them — see [More slots than cores buys nothing](#more-slots-than-cores-buys-nothing).
- **The SDK's continuous batching cannot be reached from a bundle config, and fails silently if you try.** A `genie_config.json` may carry `dialog.engine.batching` with a `max-slots` greater than 1; the server starts normally and the setting has no effect — the engine still reports a single scheduler slot, and concurrency is unchanged. Measured on device with QAIRT 2.49.40 and 2.50.0. Putting the same object one level down, under `engine.backend.QnnHtp`, is worse: startup fails outright with `Unknown QnnHtp config key: batching`. Neither placement gives you continuous batching, so treat the slot count as the only concurrency control this server has. (`GENIE_LOG_LEVEL: "info"` is how you can see which of the two happened: with the key accepted-and-ignored, the engine's scheduler line still says one slot.)
- `n > 1` (multiple completions per request) is not supported.
- [Logprobs](#logprobs) require non-streaming text and a loaded tokenizer. [Feature dependencies](#feature-dependencies) lists the requirements for native generation, legacy sampling and prompt scoring. Scoring is off by default because it runs at decode speed.
- Runtime `presence_penalty`/`frequency_penalty` are accepted but ignored: the SDK's runtime sampler-update path (`GenieSampler_applyConfig`) only applies `seed`/`temp`/`top-k`/`top-p`.
- `top_p` below 1 with `top_k` 0 samples the remaining tokens uniformly, a defect of the SDK's sampler. Send a positive `top_k` ([D13](./QAIRT_VERSIONS.md#d13--top-p-without-top-k-samples-the-nucleus-uniformly)).
- The SDK stores a new `seed` at once but seeds its random generator with it only at the next `GenieDialog_reset`, and `GenieDialog_restore` loads back the generator that was saved. The server sets the sampler before the reset and keeps the generator out of its prefix snapshots, so `seed` drives the request that sends it, on a cache hit too. Code that calls the C API itself needs the same order.
- The Llama2/Mistral template doesn't support the prefix KV cache.
- Never start with `--workers` greater than 1 (it breaks each slot's global NPU handle state).
- `POST /v1/models/switch` frees the old model before loading the new one by default, so a slot can end up with no model loaded at all if the new load fails; every endpoint that touches that slot then returns `503` until a later switch succeeds. `"unload_first": false` keeps the old model as a fallback by holding both on the slot's HTP device at once, but **that overlap is not dependable on the SA8255P board** — over 36 measured swaps the outcome did not follow from which models were involved (the same pair went 6/6 in one run and 0/8 in another), so it is only worth using where the device has memory to spare and your own swaps have been tested there. See the endpoint's own docs.
- If two slots share the same `active_model_id` (model directory name), automatic routing by the `model` field prefers whichever slot appears later in the `slots` array. Pass an explicit `"slot": "<name>"` in the request body to `/v1/completions`/`/v1/chat/completions` to target one directly (it overrides `model`-based routing), or use the other APIs that address slots directly by name (`/v1/models/switch`'s `slot`, `/v1/server/idle`'s `?slot=`).
- **On a stock 2.49.x or 2.50.x library, a bundle whose `dialog.type` is `ssd-q1` (speculative decoding) needs a patched one**, because this server resets before every query and neither stock build survives that on such a dialog. LoRA is unusable there for the same reason. This is a 2.49 regression rather than a limitation of speculative-decoding bundles — 2.48.40.260702 runs them correctly, 2.50.0.260828 does not, and 2.51.0.260929 fixes it in its sources (not yet run on hardware). [D5](./QAIRT_VERSIONS.md#d5--reset-corrupts-a-speculative-decoding-dialog) has the symptom, the cause, the one-minute check against your own SDK's sources, and what to change if you cannot patch.
- A per-request grammar (`response_format`, `structured_outputs`) needs QAIRT 2.51.0 or later and a library with the grammar backend; before 2.51.0 a grammar is fixed per model. Switching grammars costs about 0.26 s per switch, and `structural_tag` and the whitespace options are not supported ([Grammar-Constrained Decoding](#grammar-constrained-decoding)).
- VLM ([see the relevant section](#vlm-multimodal-support)) only supports single-shot requests (no conversation history). A request's own `max_tokens`/`stop` are ignored — generation is bounded by `VLM_SLOTS[].max_tokens` for the whole slot instead — and a client disconnect does not stop the run: there is no `GenieNode`/`GeniePipeline` abort call, so the slot stays busy until the answer finishes and the next request waits. Streaming does work, and returns the same text as the non-streaming call. LoRA, the prefix KV cache, grammar constraints, and `/v1/models/switch` are unsupported on VLM slots.
- **Message content is not escaped.** A turn marker typed into a message (`<|im_end|>`, `<|start_header_id|>`, ...) goes into the prompt as it is, and the tokenizer reads it as the special token, so a caller can end its own turn and write one as another role. That is deliberate for a measuring instrument (vLLM does the same), and it is the caller's to sanitise text it did not write; see [SECURITY.md](../SECURITY.md).
- An unknown `model` name routes to the primary slot, so `lm_eval`'s fixed placeholder works without configuration. That also routes a typo, so any name other than `genie-local` that matches no loaded model is logged once at WARNING, with the models that are loaded. The same goes for an image request that falls back to the first VLM slot (a loaded text model's name is expected there and stays quiet). After 256 distinct names it logs that once and stops remembering them.
