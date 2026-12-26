# API Reference

*English | [日本語](./API.ja.md)*

Every endpoint open-genie-server serves, grouped by what it is for. Concepts and
configuration live in [MANUAL.md](./MANUAL.md); this file is the contract.

`base_url = http://<host>:8080` throughout.

| Group | Endpoints |
|---|---|
| [OpenAI-compatible](#openai-compatible-endpoints) | `GET /v1/models` · `GET /v1/models/{id}` · `POST /v1/completions` · `POST /v1/chat/completions` |
| [Server status and control](#server-status-and-control) | `GET /v1/server/status` · `GET /v1/server/idle` · `GET\|POST /v1/server/performance_policy` · `GET\|POST /v1/server/prompt_logprobs` · `GET /v1/server/profile` |
| [Prefix KV cache](#prefix-kv-cache) | `GET /v1/prefix/cache` · `DELETE /v1/prefix/cache?scope=` · `DELETE /v1/prefix/cache/{key}` · `POST /v1/prefix/warmup` |
| [Models and LoRA](#models-and-lora) | `POST /v1/models/switch` · `POST /v1/lora/apply` · `POST /v1/lora/strength` · `POST /v1/lora/release` · `GET /v1/lora/current` |
| [Errors](#error-format) | the envelope every failure uses |

These apply everywhere:

- The OpenAI-compatible endpoints are **also registered without the `/v1`
  prefix** (`/models`, `/completions`, `/chat/completions`), for clients with
  a misconfigured base URL.
- `GET /health` and `GET /v1/health` return `{"status": "ok"}` (liveness
  probe, vLLM-compatible shape).
- `GET /ready` and `GET /v1/ready` are the readiness probe: `200`
  `{"status": "ready", "slots": [{"name", "loaded"}, ...]}` when every slot,
  VLM slots included, holds a model, and `503` with `"status": "not ready"`
  and a `not_loaded` list when a slot is empty. This includes a configured VLM
  slot skipped because `numpy` or `Pillow` is missing, and an empty slot during
  or after an `unload_first` switch. `/health` can still return `200` in these
  cases. The readiness response uses a status body.
  `?slot=<name>` checks that one slot only (`404` for an unknown name). Without
  it, one empty slot makes the whole server not ready, which on a multi-slot
  server takes every slot out of a load balancer's rotation.
  **It reports only whether a model is loaded.** A slot a stock 2.49.x or 2.50.x
  library has wedged still reads as ready: this server does not detect the wedge (see
  [QAIRT Version Issues](./QAIRT_VERSIONS.md)).
- A request body must be JSON sent as `Content-Type: application/json`
  (`application/*+json` too). Any other type, or none, is a `415`: those are
  the bodies a browser sends to another origin without asking first. A body
  larger than `MAX_REQUEST_BODY_MB` (64 MB by default) is a `413`. No CORS
  headers are sent unless `CORS_ALLOW_ORIGINS` lists the calling origin.

Everything outside the first group is this server's own; an OpenAI client
never sees it.

## OpenAI-compatible endpoints

### GET /v1/models

Lists available models: the fixed `genie-local` (an `lm_eval`-compatible placeholder) plus the model ID actually loaded (`active_model_id`) in **every slot**.

```bash
curl $base_url/v1/models
```

```json
{"object": "list", "data": [{"id": "genie-local", ...}, {"id": "tool-model", ...}, {"id": "general", ...}]}
```

### GET /v1/models/{model_id}

Accepts any `model_id` and returns it as-is wrapped in a model object (there's no fixed allow-list for validation).

### POST /v1/completions

Raw text completion (for `lm_eval`'s `local-completions` backend). The server skips chat formatting and host prefix lookup. SDK caching can still operate on the full prompt. Use `slot` or `model` to select the slot.

| Field | Type | Description |
|---|---|---|
| `prompt` | string \| string[] \| int[] \| int[][] | Required. An array of strings runs each prompt **sequentially** and returns one choice per prompt (`index` 0..n-1; non-streaming only). Token-id arrays (what `lm_eval`'s `local-completions` sends with `tokenizer_backend=huggingface`) are decoded with the slot's own tokenizer. Missing tokenizer or invalid IDs return HTTP 400. See [Feature dependencies](./MANUAL.md#feature-dependencies). |
| `model` | string | Selects which slot to route to (`SlotManager.select`). Falls back to the primary slot if there's no match (a name other than `genie-local` is logged once at WARNING, so a typo is findable; an image request that falls back to the first VLM slot is logged the same way). **The response does not echo it** — every response and streaming chunk reports the id of the model that actually answered, which is what the selected slot currently holds. The two differ when you route with an alias (`genie-local`, or lm_eval's fixed placeholder) and after a hot-swap, when a slot holds something other than what `env_config.json` names. |
| `slot` | string | Optional. Explicit slot **name** override (e.g. `"chat"`) — takes priority over `model`. Needed when two slots load the same model directory, since `model` alone can't tell them apart (see [Limitations](./MANUAL.md#limitations)). Unknown name → `404`. |
| `stream` | bool | Default `false`. |
| `max_completion_tokens` / `max_tokens` | int | For generation use 1 through 4294967295. Only prompt scoring accepts 0. A larger value returns HTTP 400 before streaming begins. The former takes priority (following OpenAI's deprecation of the latter). If neither is given, defaults to `dialog.context.size` minus the prompt's token count (i.e. remaining context space) — matching Qualcomm's own qai-appbuilder reference server. If `DEFAULT_MAX_TOKENS` (`env_config.json`) is set to a positive value, the smaller of that and remaining context space is used instead — see [Troubleshooting](./MANUAL.md#troubleshooting). |
| `stop` | string \| string[] | Stop sequence(s). Matching runs inside the SDK: partially-matching text is held back during streaming and the matched stop sequence is trimmed from the output (OpenAI semantics). On a sliding-window bundle without per-layer embeddings (LFM3-style), a stock libGenie (2.51, 2.52; 2.53 from its sources) fails every request after a stop-sequence match until the slot is reloaded — see [QAIRT_VERSIONS § D7](QAIRT_VERSIONS.md#d7--a-stop-sequence-breaks-a-sliding-window-dialog-on-the-batching-scheduler). |
| `temperature` / `top_p` / `top_k` | number | The server sends the model defaults for omitted settings. `temperature=0` means greedy decoding (implemented as `top-k=1` — the SDK's runtime sampler-config path cannot take a literal temp of 0). Ranges: `temperature` ≥ 0, `top_p` 0–1, `top_k` an integer ≥ 0 (0 = no top-k limit; vLLM's `-1`, which means the same, is accepted and sent as 0, since the SDK reads top-k as unsigned). With `top_k` 0, a `top_p` below 1 makes the SDK sample the remaining tokens uniformly ([D13](./QAIRT_VERSIONS.md#d13--top-p-without-top-k-samples-the-nucleus-uniformly)). Anything else, a string included, is a `400`. |
| `seed` | int | Sampling seed. The server supplies a fresh random seed when omitted. A `seed` in the bundle's sampler config only seeds the dialog once, when it is created. For reproducible output, send `seed`. An integer from 0 to 2³¹−1. |
| `logprobs` | int (0-20) | `{"prompt":"hi","logprobs":0}` disables logprobs. With 1–20, returns each generated token's logprob and up to that many alternatives. Adding `"echo":true` selects [prompt scoring](./MANUAL.md#logprobs), which requires `POST /v1/server/prompt_logprobs` or `PROMPT_LOGPROBS`. Both modes require non-streaming text. A missing runtime callback returns HTTP 400 `logprobs_not_supported`. |
| `suffix` / `best_of` | — | Not supported → `400`. |
| `echo` | bool | With logprobs off, prepends the prompt to the output (the first chunk when streaming). With logprobs on, scores the prompt. Only scoring accepts `max_tokens: 0`. |
| `n` | int | Only `1` is supported. `>1` returns `400`. |
| `stream_options.include_usage` | bool | If true, sends a `text_completion` chunk containing `usage` right before `[DONE]`. |
| `response_format` / `structured_outputs` | object | Constrains the output with a grammar (QAIRT 2.51.0 and later). See [Structured output](#structured-output-response_format-structured_outputs). Not combinable with prompt scoring (`echo` + `logprobs`). |

```bash
curl $base_url/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt": "The capital of Japan is", "max_tokens": 16, "temperature": 0}'

# Explicitly targeting the second slot (the model loaded on the chat slot)
curl $base_url/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "general", "prompt": "...", "max_tokens": 16}'
```

`finish_reason` semantics (both here and on `/v1/chat/completions`): `"stop"` for a natural end or a stop-sequence match; `"length"` when the generation hit `max_tokens` or the model's context window; `"tool_calls"` when the response is a function call (chat only, see below). `max_tokens: 0` is only valid together with `echo`+`logprobs` (prompt scoring).

**Setting failures on both endpoints.** If the SDK rejects an explicit text generation limit (`max_tokens` or `max_completion_tokens`), `stop` (including `[]`), or a requested sampler setting, the server stops before inference. This returns HTTP 500 or an SSE `server_error` followed by `[DONE]` without a successful finish. VLM uses the same rule for sampling (`temperature`, `top_p`, `top_k`, `seed`). Its per-request limit and stop fields remain ignored.

If only defaults fail, the server logs a warning and continues. Previous SDK settings may persist. When the SDK rejects an entire sampler update, every setting in that update counts as failed. Greedy decoding (`temperature: 0`) requires the SDK to accept `top-k=1`. Logprobs and scoring also require successful setup of their sampler mode and scoring requires the exact step limit.

Prompt scoring and legacy logprobs use a custom sampler. If restoring the basic sampler fails after either operation, the server logs a warning and keeps the completed result. The next ordinary generation or native logprobs request must successfully select the basic sampler, even when all sampling parameters are omitted. Otherwise the request fails before inference with HTTP 500 or an SSE `server_error`. Later requests can retry.

### POST /v1/chat/completions

Chat completion (for `lm_eval`'s `local-chat-completions` backend, Open WebUI, and OpenAI SDKs). Applies the chat template and the prefix cache. `model` selects the slot. Streaming shares its internal implementation (`engine.py` + `_sse_stream`) with `/v1/completions` — only the chunk shape differs (chat vs. text_completion).

Message `content` may be either a plain string or an OpenAI parts array (`[{"type": "text", ...}]`, as sent by Open WebUI); text parts are flattened automatically, and an `image_url` or `video_url` part routes the request to a VLM slot (see [VLM (Multimodal) Support](./MANUAL.md#vlm-multimodal-support)).

Each entry in `messages` must be an object. An assistant turn can omit
`content` or send `null`, for example when calling a tool. A text part needs
a string `text`. An image or video part needs an object under `image_url` or
`video_url` with a string `url`. Invalid messages return `400` before
generation starts, with `error.param` set to `messages` and the location in
`error.message`. Extra fields are allowed.

`chat_template_kwargs` must be an object. `tools` must be an array of objects.
The optional `type` field in a declaration or an assistant's tool call must
be `"function"`. Both require a nonblank string `name` on the function.
A declaration may include a `parameters`
object. You can omit `chat_template_kwargs`, `tools` and `parameters` or
set them to `null`. The server checks the types
before applying `tool_choice` or starting a stream. A type error returns HTTP
400 with the field in `error.param` and the location (such as
`tools[1].function.parameters`) in `error.message`.

Image and video requests return `400` if no VLM slot is configured. They
return `503` if a configured VLM cannot start because a dependency is missing.

A `video_url` carries frames the client already extracted — base64 JPEGs joined by commas under a `video/jpeg` media type, the form vLLM uses for client-side preprocessing — and `media_io_kwargs.video` (top level of the body; `extra_body` from an OpenAI client) carries the `fps`/`frames_indices` the frame timestamps come from — `<t seconds>` markers on a `qwen3_vl` slot, `mm:ss` on a `gemma4` slot; with no `fps`, neither writes any. Six request errors are specific to this path, all `400`:

- **A media type that is not `video/jpeg`.** No demuxer ships with this server, so a container (`data:video/mp4;base64,...`) is refused rather than half-supported.
- **A remote `http(s)` URL**, for video as for images: this server does not fetch them.
- **A `video_url` with no frames in it.**
- **A payload that is not base64.** Line breaks are ignored; any other character outside the base64 alphabet is refused, rather than skipped as Python's default decoder would.
- **An image or frame over `VLM_MAX_IMAGE_PIXELS`, or a request whose images and frames together pass `VLM_MAX_TOTAL_PIXELS`** (defaults: 4096 × 4096, and 64 times that, so up to 64 images each within the per-image limit always pass). Both come from the image headers, before anything is decoded. Every encoder resizes its input to a few hundred pixels square, so scaling down on the client loses nothing. Applies to `image_url` as well.
- **Visual input exceeding the budget after reserving room for generation** — only when `VLM_VISION_BUDGET_GUARD` is on, which it is not by default. The message names how many encoder steps fit and why. See [Limiting visual input](./MANUAL.md#limiting-visual-input) for what happens with it off, which is the default and is not graceful.

In addition to `/v1/completions`'s fields:

| Field | Type | Description |
|---|---|---|
| `messages` | array | Required, non-empty. An array of `{"role": "...", "content": "..."}`. |
| `enable_thinking` / `chat_template_kwargs.enable_thinking` | bool | Default `true` (on a `qwen3_5` slot: `false`, and the switch is the template's own `<think>` block instead of `/no_think` — see [MANUAL](./MANUAL.md#chat-template-selection-rules)). Not an OpenAI-standard field — a Qwen3-specific extension. Accepted both as a flat top-level `enable_thinking` and nested under `chat_template_kwargs` (vLLM/SGLang's convention — they forward that dict into HF's `apply_chat_template()`, and `enable_thinking` is the literal kwarg Qwen3's own chat template reads; `chat_template_kwargs` wins if both are given). `false` appends the literal text `/no_think` to the system prompt (synthesizing an empty one if none was given) — Qwen3's own documented soft-switch for its chat template, which makes the model skip its own reasoning and answer directly. **Not** implemented by pre-seeding an empty `<think>\n\n</think>\n\n` block (HuggingFace's chat-template mechanism) — Qualcomm's own reference server (`qai-appbuilder/samples/genie/c++/Service`) found via real-device testing that doing so causes Qwen3 to degenerate on short prompts (verbatim-repeats the prior turn, then stops), so this server follows their validated `/no_think` approach instead. No effect on templates/models that aren't Qwen3-family — it's pure prompt text, there's no SDK-level reasoning toggle. On an image or video request, a `qwen3_5_vl` slot treats it as a `qwen3_5` text slot does (default `false`, the template's own `<think>` block); `qwen3_vl` and `gemma4` slots ignore it and write no `/no_think` (see [MANUAL § VLM](./MANUAL.md#vlm-multimodal-support)). |
| `tools` | array | OpenAI function-calling tool definitions — see [Function calling](#function-calling-tools) below. |
| `tool_choice` | string | Only `"auto"` (default) and `"none"` (disables tool injection). `"required"` and the `{"type":"function", ...}` named form are **rejected with a `400`** — both guarantee a call in OpenAI's semantics, and this server does not force a call (it does not turn `tools` into a grammar). Use `"auto"` and check whether the reply actually carries `tool_calls`. |
| `logprobs` / `top_logprobs` | bool / int (0-20) | `{"logprobs":true,"top_logprobs":0}` returns each chosen token's logprob in `choices[0].logprobs.content` with an empty `top_logprobs` array. Omitting `top_logprobs` has the same effect. Set it to 1–20 to request alternatives. Non-streaming text only. A missing runtime callback returns HTTP 400 `logprobs_not_supported`. See [Logprobs](./MANUAL.md#logprobs). |
| `response_format` / `structured_outputs` | object | Constrains the output with a grammar (QAIRT 2.51.0 and later). See [Structured output](#structured-output-response_format-structured_outputs). |

```bash
curl $base_url/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
        "model": "genie-local",
        "messages": [
          {"role": "system", "content": "You are a helpful assistant."},
          {"role": "user", "content": "Hello"}
        ],
        "stream": true,
        "max_tokens": 128
      }'
```

The streaming response is SSE (`text/event-stream`); per the OpenAI spec, it starts with an empty chunk carrying `delta.role="assistant"`.

#### Structured output (`response_format`, `structured_outputs`)

A request can constrain its output with a grammar, on `/v1/chat/completions` and `/v1/completions`. Two spellings are accepted: OpenAI's `response_format`, and vLLM's `structured_outputs` (an `extra_body` field in the OpenAI SDK). The server compiles the grammar on the slot's dialog with `GenieDialog_setGrammar`, which needs **QAIRT 2.51.0 or later and a `libGenie.so` with the grammar backend**. Behaviour, cost and caveats: [MANUAL § Grammar-Constrained Decoding](./MANUAL.md#grammar-constrained-decoding).

| Request | Grammar the SDK compiles |
|---|---|
| `response_format: {"type": "json_schema", "json_schema": {"name": ..., "schema": {...}}}` | JSON Schema. `strict` is not read: the schema is enforced either way |
| `response_format: {"type": "json_object"}` | JSON Schema `{"type": "object"}` |
| `response_format: {"type": "text"}` | none |
| `structured_outputs: {"json": {...}}` (an object, or a JSON string) | JSON Schema |
| `structured_outputs: {"json_object": true}` | JSON Schema `{"type": "object"}` |
| `structured_outputs: {"regex": "..."}` | regex |
| `structured_outputs: {"choice": ["a", "b"]}` | EBNF `root ::= "a" \| "b"` |
| `structured_outputs: {"grammar": "root ::= ..."}` | EBNF, passed through. XGrammar's dialect, the same one vLLM takes |

**Qwen3.5 text chat** accepts `structured_outputs.choice` with thinking enabled. The grammar constrains the generated tokens. The template adds `<think>\n` before them, so choosing `yes` gives `<think>\nyes` in `content`, including when streamed. To match the reply against the choices directly, send `"chat_template_kwargs": {"enable_thinking": false}`.

```bash
curl $base_url/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
        "model": "genie-local",
        "messages": [{"role": "user", "content": "Capital of Japan, as JSON."}],
        "chat_template_kwargs": {"enable_thinking": false},
        "response_format": {"type": "json_schema", "json_schema": {"name": "city",
          "schema": {"type": "object", "properties": {"city": {"type": "string"}},
                     "required": ["city"]}}}
      }'
```

**Refused with a `400`, never answered unconstrained:**

| Case | `error.code` |
|---|---|
| The slot cannot set a grammar: QAIRT before 2.51.0, a library without the grammar backend, or a dialog type without grammar. The message says which | `grammar_not_supported` |
| A request with an image or video part | `grammar_not_supported` |
| `structural_tag`, in either spelling | — |
| `structured_outputs` options the SDK cannot take: `disable_any_whitespace`, `disable_additional_properties`, `whitespace_pattern` set to anything but their default | — |
| An unknown `structured_outputs` key, more than one constraint in it, or both spellings at once | — |
| vLLM's `guided_json`, `guided_regex`, `guided_choice`, `guided_grammar`, ... (removed in vLLM v0.12.0) | — |
| Prompt scoring (`echo` + `logprobs`) with a grammar | — |
| Qwen3.5 text chat with `enable_thinking: true` and an effective JSON grammar (request or bundle). Set thinking to false for JSON. A request regex or EBNF can override the bundle grammar and include reasoning | — |
| A grammar the SDK cannot compile. The query does not run; the SDK's message is in the server log. On a stream this arrives as an `error` event of type `invalid_request_error` | — |

`structured_outputs.disable_fallback` is accepted and ignored: it selects between vLLM's own backends.

A request without either field gets the bundle's own grammar (`dialog.context.grammar` in `genie_config.json`), or none. **On a stock library the reply ends with the model's end-of-sequence token as text** (`<|im_end|>`), an SDK defect the server does not hide ([D4](./QAIRT_VERSIONS.md#d4--grammar-leaks-the-terminal-token-into-the-text)).

#### Function calling (`tools`)

OpenAI's `tools` are a wire format, not a prompt format, so the server renders them into the system prompt in **the dialect the slot's model was trained on**. Three are implemented, and a slot picks one from its chat template (`TOOL_FORMAT` overrides — see [MANUAL](./MANUAL.md#configuration-env_configjson)):

| Dialect | Slots | Declaration | Call |
|---|---|---|---|
| `hermes` (default) | every template but `gemma4` and `qwen3_5` | `<tools>` … `</tools>` | `<tool_call>{"name": …, "arguments": …}</tool_call>` |
| `gemma4` | the `gemma4` template | `<\|tool>declaration:NAME{...}<tool\|>` | `<\|tool_call>call:NAME{...}<tool_call\|>` |
| `qwen3_xml` | the `qwen3_5` template | `# Tools` / `<tools>` … `</tools>` before the system text | `<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>` |

Hermes is the convention Qwen3-class models are actually trained on, and the same approach as Qualcomm's own `qai-appbuilder` GenieAPIService reference. gemma4's is Google's own: not JSON — strings are wrapped in a `<\|"\|>` delimiter and keys come in dictsort order. **The wire shape you send and receive is OpenAI's either way**; only the prompt and the parsing differ. The rest of this section describes Hermes and notes where gemma4 differs.

- Function signatures go inside `<tools></tools>` XML tags appended to the system prompt (one is synthesized if the request has none). This block is part of the cacheable system prefix, so it benefits from the prefix KV cache. gemma4 declares into the system turn the same way, which it can because `system` is its own turn there.
- The server checks the types of `properties`, `required`, `items`, `type`, `anyOf` and `oneOf` in tool parameters, including nested objects and arrays. `anyOf` and `oneOf` each require a nonempty array of schemas. A malformed field returns HTTP 400 with `error.param` set to `tools` before inference. This check covers the fields used by the templates. A boolean property schema such as `{"city": true}` gives Qwen3.5 no type hint for that argument.
- Gemma 4 quotes argument names containing spaces or punctuation such as `postal code` and `origin:city`. It can also read older calls with bare multiword names. Boolean property schemas remain in the declaration, and a union such as `["integer", "null"]` is rendered as a list of type names.
- A malformed Gemma 4 call, for example one with a missing or mismatched bracket, stays in `content` up to its `<tool_call|>`, even with recovery enabled. The server reads calls after that marker. Only `<|"|>` delimits a string. An ordinary quotation mark, an inch mark or an apostrophe in an argument does not protect a marker after it. An unfinished `<|"|>` string keeps the rest of the reply in `content`. If the brackets do not match, the text up to the next end marker stays in `content`, even if that marker belongs to a later call.
- **Hermes and Gemma 4** keep calls with missing values or conflicting duplicate fields in `content`, even when marker recovery is enabled. Identical repeats count once. Hermes needs a non-empty string `name` and an `arguments` object (or a string encoding one). Use `{}` for no arguments. Gemma 4 uses `<|"|>` delimiters for strings, including empty strings. It accepts hyphens in function names and preserves parameter names such as `type` and `required` in declarations.
- `<tool_call>{"name": ..., "arguments": ...}</tool_call>` blocks in the model output are parsed into OpenAI `message.tool_calls` (with generated `call_...` ids) and `finish_reason` becomes `"tool_calls"`. Multiple blocks become multiple (parallel) tool calls. Unparseable blocks are left in `content` rather than dropped.
- **A block the model opened but never closed stays text**, unless `TOOL_CALL_RECOVERY` is on. Small models drop the `</tool_call>` tag and emit EOS straight after the JSON (observed on `qwen3_0_6b` w4a16, and on gemma4 with its own markers). It is recoverable — generation has stopped and the JSON is complete — but a model that will not terminate its own call has a defect of the same kind as one that mangles the opening marker, and repairing it by default would make the bundle score better here than on `/v1/completions`, which has no recovery to apply. A generation cut off mid-JSON by `max_tokens` stays in `content` either way: guessing at it would invent arguments.
- **A call whose marker was mangled or omitted is recovered too, if its `name` is one this request declared** (`TOOL_CALL_RECOVERY`, **off by default** — it hides a defect in the bundle you are measuring, and it reaches only this endpoint, never `/v1/completions`). Two models on the SA8255P need it. `qwen3_4b_instruct_2507` w4a16 substitutes Cyrillic for the `<tool_call>` token — `ФРАГМЕНТ`, `Флагорное`, a different string per request — on roughly **half** of its calls, measured over 20 prompts at `temperature: 0`; `qwen3_0_6b` omits the tags entirely and drops bare JSON after its think block, losing about a quarter. The call body is correct in both cases, so without this the caller gets prose with `finish_reason: "stop"` while their code reads `message.tool_calls`. `qwen3_1_7b` loses none and does not need this.
- **Hermes marker recovery** is off by default. When enabled, it accepts an unmarked JSON object with valid arguments and a name declared in either `tools[].function.name` or `tools[].name`. Array elements stay in `content`, even if the array is truncated. Quotation marks around such an object in prose do not mark it as an example. Recovery removes neighboring lines only when the same single word appears immediately above and below a standalone call. The word can have up to 32 characters and must not be JSON or contain a control tag. Identical one-word lines can therefore be mistaken for a pair of broken markers.
- **Reasoning in Hermes and Qwen3.5** stays in `content`. It runs from `<think>` to the first `</think>`, or to the end of the reply if nothing closes it. Blocks do not nest. Calls inside reasoning are examples, even with recovery enabled, and calls after it are real. Tags count wherever they appear in prose or reasoning, including in quotation marks, code and JSON. If a model quotes `</think>` in its reasoning, a call that follows is therefore returned in `tool_calls`. A tag is literal only in an argument of a call: in a JSON string for Hermes, or in a complete parameter value for Qwen3.5.
- **Qwen3.5 history** uses the same rule to identify a leading reasoning block when `reasoning_content` is absent. Send the reasoning in `reasoning_content` if it can contain a literal `</think>`. A lone `</think>` stays in the answer, including in JSON replies.
- **Tool declarations** must agree when they use the same function name. Identical declarations count once, including when one omits `type: "function"`. Conflicting declarations return HTTP 400 before inference, so their order cannot change how an argument is read. Conflicting JSON fields such as two different `id` or `function` values in a single call also return HTTP 400.
- **Call IDs** in `tool_calls[].id` are optional. If supplied, each must be a nonblank string. Reusing an ID before a `tool` message supplies the matching `tool_call_id` returns HTTP 400. After that result, you can reuse the ID.
- **Call history** accepts a JSON object or an encoded object in `tool_calls[].function.arguments`. Conflicting duplicate fields and non-finite numbers, including those inside arrays, return HTTP 400 with `error.param` set to `messages` before generation starts. Identical duplicates count once. Omitted, null and blank arguments mean no arguments. Only Hermes can replay an unparseable string as literal text.
- ChatML and Llama 3 render prior assistant calls as `<tool_call>` blocks. For `role: "tool"` results, ChatML uses `<tool_response>` blocks and Llama 3 uses `ipython` turns. Gemma 4 renders calls as `<\|tool_call>call:NAME{...}<tool_call\|>` and results as user turns containing `<\|tool_response>response:NAME{...}<tool_response\|>`. It uses the tool message's `name` or finds the function by `tool_call_id`. The server returns HTTP 400 if it cannot identify the function, if the supplied name is blank or if the name contradicts a matching ID.
- **llama2 and Gemma 2/3 slots refuse tool history with a `400`.** Their chat templates have no form for a tool call or a tool result; llama2 used to drop tool results outright, and both dropped the calls, so the model saw the round trip with pieces missing. A llama2 slot likewise refuses a role other than `system`, `user` and `assistant` rather than dropping it.
- **Hermes arguments** can contain literal `<tool_call>` and `</tool_call>` in JSON strings. Both regular and streaming responses preserve these values.
- **Streaming with `tools`** sends text as it is generated in all three dialects. The server holds back only a possible tag or call. An invalid call is sent as text once its end is known, and later independent calls are still recognized. After successful generation the server sends complete calls in order in `delta.tool_calls`, followed by `finish_reason: "tool_calls"`. A regular reply has the same text and calls, but without the whitespace at the start and end of the text.
- **Streaming with `TOOL_CALL_RECOVERY`** in Hermes sends leading prose and buffers the rest from the first possible call, JSON object or array until generation ends. This preserves the order of tagged and recovered calls. A line of up to 32 characters that could be a broken marker is also held until the next line shows whether it is one.
- **Qwen3.5 (`qwen3_xml`)** reads plain XML values using the declared types. Both `tools[].function.parameters` and the flat form `tools[].parameters` supply these types. With `["integer", "null"]`, `42` becomes a number and `null` or `None` becomes JSON null. If a string is also allowed, the server preserves literal text such as `007` after checking for an allowed null. Without a type hint it only decodes values that start with `{` or `[` as JSON.
- Qwen3.5 uses a parameter's direct `type` first. When a single `anyOf` or `oneOf` supplies explicit types for all possible branches, it uses those as type hints. For example, `{"anyOf":[{"type":"string"},{"type":"null"}]}` preserves `[draft] Title` and `[1]` as strings. An unconstrained branch or a reference without a type leaves the parameter without a hint. The server does not validate model output against the full schema.
- Incomplete XML, conflicting arguments, malformed nested JSON, non-finite numbers and values the server cannot decode as a declared type keep the entire affected call in `content`. Use standard JSON Schema type names. For example, use `number` with `0.5` and `integer` with `3`. A sole `float` type, `.5` for a number and `3.0` for an integer leave the call in the text. After a closing tag, a separate complete call can still be parsed. A new opener inside an unfinished argument stays in the text. Repeated identical parameter text counts once. This applies to streaming too. Consecutive `role: "tool"` results share one user turn.

```bash
curl $base_url/v1/chat/completions -H "Content-Type: application/json" -d '{
  "messages": [{"role": "user", "content": "What is the weather in Tokyo?"}],
  "tools": [{"type": "function", "function": {
    "name": "get_weather",
    "description": "Get the current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"]}}}]
}'
```

Function calling works best with Qwen3-family (chatml) models; for llama3-family and llama2-family the same Hermes block is injected as a best effort, since no dialect of their own is implemented. Whether the model actually emits well-formed calls is a property of the model, not the server — and it varies a lot: the `gemma4-e2b` bundle we measured speaks its own dialect correctly but calls the wrong function often (see [examples/bfcl](../examples/bfcl/README.md#gemma4)).

## Server status and control

### GET /v1/server/status

A non-blocking snapshot of current state. Since `bench_ttft.py` and similar tools assume the top-level `phase`/`detail` exist, those keep returning **the primary slot's (`slots[0]`) values**. A `slots` array with the per-slot breakdown is included as well.

```json
{
  "phase": "idle",
  "detail": "",
  "active_model": "tool-model",
  "active_lora": "",
  "context_occupancy": 128,
  "slots": [
    {"name": "tool_call", "device_id": 0, "active_model": "tool-model", "active_lora": "",
     "loaded": true, "phase": "idle", "detail": "", "context_occupancy": 128,
     "grammar": {"per_request": true, "reason": null, "bundle": null}},
    {"name": "chat", "device_id": 1, "active_model": "general", "active_lora": "finetune-v2",
     "loaded": true, "phase": "idle", "detail": "", "context_occupancy": 0,
     "grammar": {"per_request": false, "reason": "this libGenie has no GenieDialog_setGrammar (QAIRT 2.51.0 or later is required)", "bundle": null}}
  ],
  "vlm_slots": [
    {"name": "vision", "device_id": 1, "active_model": "qwen3-vl", "spec": "qwen3_vl",
     "layout": "metadata.json genie.pipeline"}
  ]
}
```

- Each slot's `context_occupancy` is fetched via `GenieDialog_getValue(GENIE_DIALOG_PARAM_CONTEXT_OCCUPANCY)` only if that slot's lock can be acquired immediately (`null` if it can't). This endpoint itself never blocks, even during inference.
- **`loaded` is how you tell a slot that has no model from one that is merely idle.** A `/v1/models/switch` that frees the old model and then fails to load the new one leaves that slot `"loaded": false`, and every endpoint touching it answers `503` until a later switch succeeds.
- `grammar` says whether the slot takes a [per-request grammar](#structured-output-response_format-structured_outputs) (`per_request`), why not (`reason`, otherwise `null`), and the kind of the bundle's own grammar (`bundle`: `"json-schema"`, `"regex"`, `"ebnf"` or `null`). It is decided when the slot's model loads.
- `vlm_slots` is always present, empty when none are configured. VLM slots report no `phase` or `context_occupancy`: the composable pipeline exposes neither. `spec` is the VLM family (`vlm_specs.FAMILIES`), auto-detected when `VLM_SLOTS[].spec` was not given; `layout` says where its node configs/connections/static tensors were read from (a genie-app script, `metadata.json`, a legacy fixed filename, or an explicit `VLM_SLOTS[]` override) — see [Bundle layout auto-read](./MANUAL.md#bundle-layout-auto-read).

### GET /v1/server/idle

Blocks until the target slot's lock is released (times out after 120s by default with a `503`). Used to synchronize between benchmark phases. `?slot=<name>` selects the target (defaults to the primary slot).

```bash
curl $base_url/v1/server/idle
curl "$base_url/v1/server/idle?slot=chat"
```

### GET /v1/server/performance_policy

Gets the current `Genie_PerformancePolicy_t` (`?slot=` or `?model=` selects the slot; non-blocking best-effort, same as `/v1/lora/current`).

```json
{"slot": "chat", "policy": "balanced", "raw_value": 40, "live": true}
```

This reports what the SDK was last told, not what the hardware is doing — the getter returns a stored copy rather than querying the device. A successful round trip means the value was accepted, not that anything changed. See [Performance policy](./MANUAL.md#performance-policy) before drawing conclusions from it.

### POST /v1/server/performance_policy

Sets the performance policy. `slot` or `model` selects the slot. Intended usage: pin to `burst` before running a benchmark, then restore afterward.

**Whether it changes anything is target-dependent, and on at least one target it changes nothing at all** — see [Performance policy](./MANUAL.md#performance-policy).

```bash
curl -X POST $base_url/v1/server/performance_policy \
  -H "Content-Type: application/json" \
  -d '{"policy": "burst"}'
```

Valid values for `policy`:

| Value | `Genie_PerformancePolicy_t` |
|---|---|
| `burst` | `GENIE_PERFORMANCE_BURST` (10) |
| `sustained_high_performance` | 20 |
| `high_performance` | 30 |
| `balanced` | 40 |
| `low_balanced` | 50 |
| `high_power_saver` | 60 |
| `power_saver` | 70 |
| `low_power_saver` | 80 |
| `extreme_power_saver` | 90 |

### GET /v1/server/prompt_logprobs

Returns `{"enabled": bool, "max_tokens": int}` — whether prompt scoring is currently enabled.

### POST /v1/server/prompt_logprobs

Body: `{"enabled": true|false}`. Enable before an lm_eval loglikelihood run, disable after (see [Logprobs](./MANUAL.md#logprobs)).

### GET /v1/server/profile

The SDK's own KPIs for the most recent query on a slot: `time-to-first-token`,
`prompt-processing-rate`, `token-generation-rate` and the token counts behind
them. `?slot=<name>` selects a text slot (defaults to the primary one).
The read waits up to one second for its turn and the slot lock. It returns
`503` if the slot stays busy or has no model. An SDK read already in progress
can take longer. Malformed SDK profile JSON returns `500`.
A model reload starts a fresh SDK profile. A prefix warmup that runs a query
also updates the profile. Read it before warming another prefix if you need
the generation metrics.

Requires `GENIE_PROFILE: true` in env_config.json; returns `409` while it is
off, because the profiler binds to the dialog at creation time and cannot be
switched on at runtime. Not part of the OpenAI surface by design — chat and
completion responses are unchanged whether profiling is on or off. See
[Profiling](./MANUAL.md#profiling-sdk-side-kpis) for the details and the
measured numbers.

```json
{"slot": "chat", "model": "...",
 "summary": {"ttft_ms": 184.6, "prefill_tokens_per_s": 135.4,
             "decode_tokens_per_s": 11.01, "prompt_tokens": 25,
             "generated_tokens": 32, "generation_ms": 2815.6},
 "host_measured": {},
 "profile": {"header": {}, "components": []}}
```

`host_measured` gives the latest `restore_state_ms` and `save_state_ms` for
this slot. The server times the blocking prefix cache calls independently,
so the two values can come from different requests. Each key appears after
its first call. Reloading the model or changing LoRA clears both keys. See
[What it costs, and when it pays](./MANUAL.md#what-it-costs-and-when-it-pays).

## Prefix KV cache

### GET /v1/prefix/cache

Lists saved prefix KV entries in the shared cache directory. Treat `namespace` as an opaque string. It identifies the slot, bundle, runtime version and LoRA state at save time. `reachable` says whether any slot has that namespace. Both fields are `null` if the entry has no readable namespace. `reachable` and `sdk` use the slot settings read before the disk scan. Refresh the listing after a model switch.

```json
{"entries": [{"key": "...", "path": "...", "kind": "file", "size_bytes": 12345, "mtime": 1700000000,
              "namespace": "[\"chat\",\"qwen3-4b\",\"37ac98231174fa05ba27523da511ad751eb437440a0edec1bd151c3e73b41a8b\",\"\",{}]", "reachable": true}],
 "sdk": [{"slot": "chat", "prefix_boundary": "<|im_end|>\n", "max_entries": 8}]}
```

`entries` lists saved host snapshots on disk. `sdk` lists slots with SDK caching enabled and their settings. The SDK exposes no entry list or hit count here. Both lists can refer to the same slot. See [lookup order](./MANUAL.md#prefix-kv-cache).

### DELETE /v1/prefix/cache?scope=unreachable|all

A model or LoRA change can leave gigabytes of snapshots on disk. `scope=unreachable` deletes entries whose recorded namespace matches no current slot. It keeps entries with no recorded namespace, which it lists in `kept_unknown`. `scope=all` deletes everything. A missing or other `scope` is a `400`, so a bare `DELETE` cannot empty the cache by accident. Namespaces are read at the moment of the call, so an entry for a model a slot is switching to right now counts as unreachable.

Upgrading from display-name keys requires a new warmup. Use `scope=unreachable` to remove entries with old recorded namespaces. Review entries without a namespace separately and delete them by key if appropriate. An entry that a warmup is still saving, or a request is restoring, is kept and listed in `kept_in_use`. Deleting it mid-write would leave a half-written entry. A namespace record whose entry is gone (removed by hand) is swept as well.

```json
{"deleted": ["..."], "freed_bytes": 123456789, "kept_unknown": [], "kept_in_use": [],
 "sdk_flushed": ["chat"]}
```

`scope=all` also flushes the SDK prefix cache of every slot that uses it (`GenieDialog_flushPrefixCache`, QAIRT 2.52+) and lists those slots in `sdk_flushed`; a slot busy for longer than `INFERENCE_TIMEOUT` is skipped and logged. `scope=unreachable` leaves the SDK cache alone.

Published host entries have no size limit or automatic eviction. Use an explicit delete to remove them. For TTFT measurements, check the separate SDK cache settings as well.

### DELETE /v1/prefix/cache/{key}

Deletes the cache entry for the given key. `404` if it doesn't exist, `400` if `key` is not 16 lowercase hex digits (the form `warmup` returns).
If a save or restore is using the key, the server leaves the entry intact and returns `409`. Retry after that operation finishes.

### POST /v1/prefix/warmup

Saves a **host** snapshot of the system prompt on disk. Select a text slot with `slot` or `model`. This endpoint also works on an SDK-enabled slot if it supports host snapshots.

```bash
curl -X POST $base_url/v1/prefix/warmup \
  -H "Content-Type: application/json" \
  -d '{"system_prompt": "You are a helpful assistant."}'
```

- `system_prompt` is required and must be a non-empty string. Invalid values return HTTP 400 before cache lookup or inference.
- Warms up against the selected slot's currently-active model/template.
- Returns `422` if the template is llama2/mistral (not splittable).
- Returns `cached` after a successful save. `already_cached` means the entry exists. Warmup does not test whether it can be restored.
- An interrupted or truncated prefill or a failed save returns `500` and leaves no new entry. Concurrent warmups of the same key on one slot reuse the first successful save.
- If warmup takes longer than `WARMUP_JOIN_TIMEOUT` (600s by default), returns `202` and continues in the background (poll `/v1/prefix/cache`). Other slots are never blocked.

> [!NOTE]
> **Verified on hardware** against a bundle carrying LoRA adapters: applying
> one changes generation and is read back live from the SDK, a strength change
> moves it again, releasing reverts it, and an unknown adapter name fails with
> `GenieDialog_applyLora failed: -1`.
>
> Two things are worth knowing before you reach for LoRA. A bundle may ship an
> adapter that is effectively the identity, so selecting it looks like nothing
> happened because nothing did — compare against the released state rather than
> against another adapter. And on a stock **2.49.x or 2.50.x** library, **LoRA cannot be
> used at all on a bundle whose `dialog.type` is `ssd-q1`** — the SDK requires
> a reset after switching adapters, and that reset is what corrupts such a
> dialog there. A patched library, or 2.48.40.260702, has neither problem, and
> 2.51.0.260929 fixes it in its sources (not yet run on hardware):
> [D5](./QAIRT_VERSIONS.md#d5--reset-corrupts-a-speculative-decoding-dialog).

> [!IMPORTANT]
> `enable_thinking: false` appends Qwen3's `/no_think` to the system turn, so
> it caches under a **different key**. Warm the variant you will actually send:
> pass the same `"enable_thinking": false` to this endpoint. Warming the raw
> prompt and then sending the flag is a permanent, silent MISS — the request
> works, it just never hits the cache. Measured on the 4B with a 234-token
> system prompt: 361 ms TTFT on a miss against 184 ms on a hit.

## Selecting a slot

Completions, prefix warmup, LoRA operations and performance policy use
the following rules. Put selectors in the JSON body for POST and in the
query string for GET. Both `slot` and `model` must be strings when supplied.

1. **An explicit `slot` wins.** Use the configured name of a text slot,
   or a VLM slot for image and video requests. An unknown name returns `404`.
2. **Otherwise the server matches `model` to a loaded model ID.** For
   duplicate IDs the last matching slot in configuration order wins.
   To target either copy reliably, specify its name, for example
   `"slot": "chat"` or `"slot": "tool_call"`.
3. **Without a match**, text requests use the primary text slot. Image
   and video requests use the first VLM slot. This lets clients such as
   `lm_eval` use a fixed placeholder. The server logs unknown names once
   per name, except for `genie-local` and the empty string. A loaded text
   model's name on an image request also skips the warning.

These endpoints select by slot name alone.

| Endpoint | Selector | If omitted |
|---|---|---|
| GET `/v1/server/idle`, `/v1/server/profile` | `?slot=` | Primary text slot |
| GET `/ready`, `/v1/ready` | `?slot=` | All slots |
| POST `/v1/models/switch` | `slot` in the body | Primary text slot |

The GET endpoints in the table ignore `?model=`. A switch request with a
`model` field returns `400` even if it also supplies `slot`.

## Models and LoRA

### POST /v1/models/switch

Hot-swaps the model loaded in **one hardware slot**.

```bash
curl -X POST $base_url/v1/models/switch \
  -H "Content-Type: application/json" \
  -d '{"slot": "chat", "model_dir": "llama3-8b-htp"}'
```

- Use `slot` for the target text slot's non-empty name (`TEXT_SLOTS[].name`). The first slot is called `slot0` if its name was omitted in the configuration. Omit `slot` from the request to switch the primary text slot.
- `model_dir`: a relative path resolves against `MODELS_BASE_DIR` when that is set, and against the server's working directory when it is not; an absolute path is used as given. This is the same rule `TEXT_SLOTS`/`VLM_SLOTS` `model_root` follows at startup, so a bare directory name means the same model in both places. **There is no allow-list and no authentication** — this endpoint will open any path the server process can read, by design (see [Where model paths resolve](./MANUAL.md#where-model-paths-resolve)).
- `config_file`: the dialog config inside `model_dir`. Defaults to the slot's own (`TEXT_SLOTS[].config_file`, itself defaulting to `genie_config.json`) — pass it when the bundle you are switching to names its config differently. It stays with the slot afterwards, so a later switch back needs it again only if that bundle differs too.
- `unload_first` (bool, default `true`): see below.
- By default (`"unload_first": true`), the old `GenieDialog` handle for that slot is freed **before** the new model is loaded, so the new model loads with the HTP device to itself. This is the order that switches reliably. Its cost is that if the new load then fails, the slot ends up with **no model loaded at all** (`GenieDialog_query`/etc. on it return `503` — see [Limitations](./MANUAL.md#limitations)) until a later switch succeeds.
- `"unload_first": false` loads the new model **first** and frees the old handle only after it succeeds, so a failed load leaves the slot still serving its previous model. That is a real advantage, but it needs room on the HTP device for **both** models at once (~2x the smaller model's working set), and **on the SA8255P board that overlap is not dependable**: measured over 36 swaps, the outcome did not follow from which models were involved — one pair succeeded 6 times out of 6 in one run and failed 8 out of 8 in another, and a single run of six flipped from failing to succeeding halfway through. What decides it is device state the host cannot observe. It can also fail outright with SDK-level buffer-registration errors (e.g. `memRegister ERROR(8003)`) on an otherwise-healthy device, when there is simply never room for two instances at once.
- **Use `false` only where the device has memory to spare and you have tested the specific swaps your deployment performs**, repeatedly and from a cold start. If they are not reliable there, keep the default and handle the empty-slot window instead.
- The new model **inherits the same slot's `device_id`** (a slot's hardware assignment never changes when its model is swapped).
- Only acquires **that target slot's own lock**, so it waits for any in-flight inference on that slot to finish before switching (default timeout: 600s), but **never blocks inference on other slots**.
- The server recomputes the [host cache namespace](./MANUAL.md#prefix-kv-cache) on load. The same model name alone cannot identify a snapshot. A matching namespace and prefix allow reuse after a switch.
- On success, that slot's currently-applied LoRA is automatically reset (`active_lora_adapter = ""`).

Response:

```json
{"status": "switched", "slot": "chat", "model": "llama3-8b-htp", "template": "llama3"}
```

A `400` response indicates invalid input, including a `model` field or an
empty or non-string `slot`, `model_dir` or `config_file`. Only `model_dir` is
required. An unknown slot or missing config file returns `404`. Both errors
leave the current model in place. A lock timeout returns `503`. A load
failure returns `500` and can leave the slot empty with `unload_first: true`.

### POST /v1/lora/apply

Applies a LoRA adapter. Automatically calls `GenieDialog_reset` afterward. `slot` selects the slot, `model` routes by loaded model name (see [Selecting a slot](#selecting-a-slot)).

```bash
curl -X POST $base_url/v1/lora/apply \
  -H "Content-Type: application/json" \
  -d '{"model": "genie-local", "engine": "primary", "lora_adapter_name": "my-lora"}'
```

- `engine` is the target engine role name (an engine config name from `genie_config.json`; usually `"primary"` in a single-engine configuration). Defaults to `"primary"`.
- The applied result is read back from the SDK (`GenieDialog_getValue`) and included in the response.
- **Send [`/v1/lora/strength`](#post-v1lorastrength) after every apply**, even for the default strength of 1. The SDK applies the adapter at strength 0, or at the previous adapter's
  strength, and reports success ([D12](./QAIRT_VERSIONS.md#d12--applying-a-lora-adapter-does-not-put-its-strength-into-effect)).

### POST /v1/lora/strength

Changes a LoRA's alpha strength (calls `GenieDialog_reset` afterward). `slot` selects the slot, `model` routes by loaded model name (see [Selecting a slot](#selecting-a-slot)).

`tensor_name` must be an alpha the model's `genie_config.json` declares for that engine: an adapter's `alphas`, the lora block's `alpha-tensor-name` for an adapter that lists none, or a CB multi-LoRA `adapter-order` name. Anything else is a `400` that lists the declared names — the SDK itself answers success for a name it does not have and changes nothing. `alpha` must be a finite number. Setting an alpha before its adapter is applied is allowed, but the SDK does not write it when the adapter is applied, so set it again afterwards ([D12](./QAIRT_VERSIONS.md#d12--applying-a-lora-adapter-does-not-put-its-strength-into-effect)).

```bash
curl -X POST $base_url/v1/lora/strength \
  -H "Content-Type: application/json" \
  -d '{"engine": "primary", "tensor_name": "lora_alpha_0", "alpha": 0.8}'
```

### POST /v1/lora/release

Frees a LoRA adapter's memory (calls `GenieDialog_reset` afterward). Re-applying it later requires reloading from disk, which is slow. `slot` selects the slot, `model` routes by loaded model name (see [Selecting a slot](#selecting-a-slot)).

```bash
curl -X POST $base_url/v1/lora/release \
  -H "Content-Type: application/json" \
  -d '{"engine": "primary", "lora_adapter_name": "my-lora"}'
```

### GET /v1/lora/current

Gets the name of the currently-applied LoRA adapter, read live from the SDK (`""` means the base model). `?slot=` selects the slot and `?model=` is the fallback, as in [Selecting a slot](#selecting-a-slot). Tries to acquire the target slot's lock for up to 1 second; if it can't, returns the cached value with `"live": false` (so this never blocks inference).

```json
{"slot": "chat", "lora_adapter_name": "my-lora", "live": true}
```

## Error Format

**Every** error — parameter validation, unknown slots, SDK failures, even malformed JSON bodies, internal `HTTPException`s and exceptions the server did not expect — is returned in the OpenAI error envelope, so OpenAI SDKs / lm_eval / LiteLLM can always parse failures:

```json
{"error": {"message": "...", "type": "invalid_request_error", "param": "model_dir", "code": null}}
```

Main status codes:

| Code | Meaning |
|---|---|
| `400` | Invalid request parameters (a required field is missing, `n>1`, etc.), or a grammar the slot cannot apply or the SDK cannot compile (`error.code: "grammar_not_supported"` for the former) |
| `404` | A resource doesn't exist (prefix cache key, model directory, unknown slot name) |
| `409` | A model or LoRA change invalidated a request during planning or while it was queued, or a key deletion conflicted with a save or restore. Retry after the operation finishes. A stream that already started reports an `error` event. |
| `413` | The request body is larger than `MAX_REQUEST_BODY_MB` |
| `415` | The request body was not sent as `Content-Type: application/json` |
| `422` | Semantically impossible to process (e.g. a prefix warmup request on the llama2 template) |
| `500` | An SDK call failed, a model load failed, or the server hit an exception it did not expect. The last is a bug: the message names only the exception's type and an error id such as `err-1a2b3c4d`, and the server log has the traceback under that id |
| `503` | Timed out acquiring the target slot's lock (that slot is busy) |
| `504` | Inference timed out |

If inference fails or the SDK aborts unexpectedly, a non-streaming request
returns `500` even if the model produced some text. A failed dialog reset or
host prefix restore stops the request before the query runs. Invalid token
IDs detected before decoding the request return `400`. Prompt scoring fails
with `500` if an ID (including the first) falls outside the runtime's logits
width or the recorded ID differs from the requested one.

A one-token echo with `max_tokens: 0` returns a null log probability and
never requests logits. The server checks a supplied ID against the configured
vocabulary size and the tokenizer's ID lookup when available. Without either,
the echo cannot confirm that the model accepts the ID.

Once an SSE stream starts, a failure ends it with `data: {"error": {...}}`
followed by `data: [DONE]`. Discard any text already received. The server
withholds pending tool calls, the final finish reason and usage.

