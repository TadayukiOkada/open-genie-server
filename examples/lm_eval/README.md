# Running lm_eval against open-genie-server

*English | [日本語](./README.ja.md)*

`lm_eval`'s `local-completions` backend talks to `/v1/completions`. Multiple-choice
tasks (hellaswag, arc, mmlu, ...) score every answer choice with a
`echo` + `logprobs` request — the server's prompt-scoring mode — while generation
tasks (gsm8k, ...) use ordinary completions.

| File | What it is |
|---|---|
| `run_lm_eval.sh` | Runs `local-completions` with prompt scoring enabled and restores the original setting on exit |
| `compare_runs.py` | Compares two HellaSwag `--log_samples` files item by item |

## 1. Install lm_eval

These commands use **lm_eval 0.4.13**. Run them from `examples/lm_eval` on
a host with Python 3, curl and HTTP access to the server. The `api` extra
includes the retry dependency. The `hf` extra supports the CPU reference run.

```bash
python3 -m venv /tmp/lmeval
/tmp/lmeval/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
/tmp/lmeval/bin/pip install "lm_eval[api,hf]==0.4.13"
```

## 2. Load the model you want to evaluate

Set `BASE_URL` to the server origin, including the port. Replace the
loopback address when running on another host. The wrapper uses
`model=genie-local` to reach the primary text slot. Check the top-level
`active_model` and match the tokenizer to that model.

```bash
BASE_URL=http://127.0.0.1:8080
TOKENIZER=Qwen/Qwen3-4B-Instruct-2507
curl -fsS "$BASE_URL/v1/server/status"
```

If a switch is needed, set `model_dir` to a bundle on the **server**.
The following command replaces the model on the primary text slot.
A relative directory resolves under `MODELS_BASE_DIR` when configured.

```bash
curl -fsS "$BASE_URL/v1/models/switch" \
  -H 'Content-Type: application/json' \
  -d '{"model_dir": "qwen3_4b_instruct_2507-genie-w4a16-qualcomm_sa8775p"}'
```

## 3. Run

```bash
LM_EVAL=/tmp/lmeval/bin/lm_eval \
  ./run_lm_eval.sh "$BASE_URL" "$TOKENIZER" hellaswag 100
```

The **tokenizer argument must be the same model** the board has loaded.
`lm_eval` tokenizes locally to work out how much of each request is context,
and slices the returned logprobs at that boundary — a different tokenizer
silently misaligns every score. `model=genie-local` is not a HuggingFace repo
id, so lm_eval cannot infer it.

Results land in `./lm_eval_out` (override with `OUT=`), with
`--log_samples` writing per-item detail next to them.

Prompt scoring is shared across slots. Run one wrapper at a time and
avoid model switches during evaluation. The wrapper checks the HTTP
responses and JSON fields before launching. If scoring was off, it
requests a reset to off at exit, including on evaluation failure.
If the reset fails, the wrapper exits with an error. Check
`GET /v1/server/prompt_logprobs` before the next run.

The server returns HTTP 500 if inference fails after producing some text
or a prompt score would refer to the wrong token. With the wrapper's
`max_retries=2`, lm_eval 0.4.13 makes **two attempts in total** and stops
the run if both fail. Check the server log and tokenizer before restarting.

### Direct generation commands

The wrapper appends the path to the origin. When calling `lm_eval`
directly, supply the **complete POST URL** in `base_url`. These examples
generate text with prompt scoring off. For chat, `--apply_chat_template`
lets the chat backend send messages to the server.

```bash
/tmp/lmeval/bin/lm_eval --model local-completions \
  --model_args "model=genie-local,base_url=$BASE_URL/v1/completions,tokenizer_backend=huggingface,tokenizer=$TOKENIZER,tokenized_requests=False,max_gen_toks=512,num_concurrent=1" \
  --tasks gsm8k --batch_size 1 --limit 1

/tmp/lmeval/bin/lm_eval --model local-chat-completions \
  --model_args "model=genie-local,base_url=$BASE_URL/v1/chat/completions,tokenizer_backend=huggingface,tokenizer=$TOKENIZER,tokenized_requests=False,max_gen_toks=512,num_concurrent=1" \
  --tasks mmlu_abstract_algebra_generative --apply_chat_template --batch_size 1 --limit 1
```

## Expect it to be slow

Prompt scoring runs the **whole prompt at decode speed** — that is what makes
the loglikelihood exact — and requests are serialized per slot. Measured on
SA8255P with `qwen3_4b_instruct_2507` (w4a16):

| | |
|---|---|
| per request | ~3.4 s (hellaswag-sized prompts) |
| hellaswag `--limit 100` | 400 requests, ~23 min |

A Gemma 4 E2B QAT export (w4a16) is faster: ~2.2 s per request, ~15 min for
hellaswag `--limit 100`.

`--limit` is not optional in practice. A full hellaswag run is 40,168 requests
(~38 hours). Keep `num_concurrent=1`: a slot processes one request at a time
anyway, and concurrency only adds queueing.

## Comparing against the unquantized model

```bash
# same task, same --limit, the fp32 model on CPU
/tmp/lmeval/bin/lm_eval --model hf --tasks hellaswag --limit 100 --batch_size 4 \
    --device cpu --output_path ./lm_eval_hf --log_samples \
    --model_args pretrained=Qwen/Qwen3-4B-Instruct-2507,dtype=float32

/tmp/lmeval/bin/python compare_runs.py \
    ./lm_eval_out/genie-local/samples_hellaswag_*.jsonl \
    ./lm_eval_hf/Qwen__Qwen3-4B-Instruct-2507/samples_hellaswag_*.jsonl
```

Give `compare_runs.py` exactly one file per run. If a wildcard matches
multiple runs, use explicit filenames. Input order may differ. The script
pairs unique `doc_id` values and checks the documents, ordered choices,
labels and recorded request arguments before printing any scores. Missing
or inconsistent samples stop the comparison. The agreement rate counts
matching raw loglikelihood argmaxes, independently of `acc_norm`.

### The BOS has to match

A bundle whose dialog context names `bos-token` — Gemma 4's do — has the SDK
prepend that token to every query, prompt scoring included. The server's
tokenizer adds none, so the logprobs it returns start at the prompt's first
token, which is where lm_eval's slice expects them to start. Nothing to set on
the board side.

The reference has to see that BOS too, and `--model hf` does not always give it
one: Gemma 4's HF tokenizer adds no BOS by default, and lm_eval (0.4.13) does
not force it. Pass `add_bos_token=True`:

```bash
--model_args pretrained=google/gemma-4-E2B-it,dtype=float32,add_bos_token=True
```

Without it the reference scores text that starts with no BOS, and the board
appears to beat its own fp32 model: on Gemma 4 E2B, the four continuations of
the first hellaswag item came out 9 to 52 nats lower. Qwen3's tokenizer has no
BOS token, so its reference needs nothing. The rule for another model: if its
tokenizer has a `bos_token_id` that `tokenizer("hello").input_ids` does not
start with, pass the flag.

### A QAT bundle has two references

A bundle quantized from a quantization-aware-trained checkpoint was built from
that checkpoint, not from the fp32 model, and the two can be far apart in raw
loglikelihood. Measured on Gemma 4 E2B, hellaswag `--limit 100`, both on CPU:
`google/gemma-4-E2B-it-qat-mobile-transformers` scored each continuation 20
nats higher than `google/gemma-4-E2B-it`, with the same pick on 88 of 100
items. Two w4a16 exports of that QAT checkpoint on SA8255P sat within 0.4 nats
of it (correlation 0.998). Compared only with the original, those 20 nats look
like the board's.

Run the QAT checkpoint as a second reference; transformers loads it with its
own quantizer (5.17.0 was used):

```bash
--model_args pretrained=google/gemma-4-E2B-it-qat-mobile-transformers,dtype=float32,add_bos_token=True
```

It is slower on CPU than the fp32 model — about 12 minutes against 4 for the
run above — because the quantized layers are unpacked in Python.

## Reading the results

- **Do not compare a board score against a published fp32 leaderboard
  number.** Compare it against your own fp32 run of the same model, same task,
  same `--limit`.
- **Prefer `acc` over `acc_norm`.** Length normalization amplifies per-token
  deviation on short continuations.
- With `--limit 100` the standard error is around ±0.05, so differences below
  ~10 points are not evidence of anything.

See [docs/MANUAL.md](../../docs/MANUAL.md#logprobs) for the scoring mode's
gate, its cost, and what has been verified about its numbers.
