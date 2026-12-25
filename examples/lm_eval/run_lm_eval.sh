#!/bin/sh
# Run an lm_eval task against a running genie-server.
#
#   ./run_lm_eval.sh <base_url> <hf-tokenizer-id> [task] [limit] [extra lm_eval args...]
#
#   ./run_lm_eval.sh http://192.168.1.2:8080 Qwen/Qwen3-4B-Instruct-2507 hellaswag 100
#
# What it does beyond calling lm_eval: enables the server's prompt-scoring
# switch first and restores it afterwards (loglikelihood tasks are 400s while
# it is off), and passes the model_args that this server needs.
#
# Loglikelihood tasks (hellaswag, arc_*, mmlu, ...) run the whole prompt at
# decode speed, one request per answer choice. Budget accordingly: ~3.4 s per
# request for a 4B w4a16 model on SA8255P, i.e. ~23 min for hellaswag
# --limit 100 (400 requests). Generation tasks (gsm8k, ...) do not need the
# switch, but are equally serial.

set -e

BASE_URL="${1%/}"
TOKENIZER="$2"
TASK="${3:-hellaswag}"
LIMIT="${4:-100}"
[ -n "$BASE_URL" ] && [ -n "$TOKENIZER" ] || {
    echo "usage: $0 <base_url> <hf-tokenizer-id> [task] [limit] [extra args...]" >&2
    echo "  <hf-tokenizer-id> must be the HF repo (or local dir) of the SAME" >&2
    echo "  model the board has loaded — lm_eval tokenizes locally to compute" >&2
    echo "  the context length it slices scores at." >&2
    exit 2
}
[ $# -gt 4 ] && shift 4 || shift $#

LM_EVAL="${LM_EVAL:-lm_eval}"
OUT="${OUT:-./lm_eval_out}"

# curl failures must reach the caller even if a partial body was valid JSON.
# The top-level active_model mirrors the primary text slot. Nested slots can
# name other models, including vision models that never handle this request.
server_field() {
    field=$1
    shift
    response=$(curl -fsS --max-time 30 "$@") || return 1
    printf '%s\n' "$response" | python3 -c '
import json, sys
key = sys.argv[1]
try:
    data = json.load(sys.stdin)
except ValueError:
    sys.exit(f"Invalid JSON while reading {key}")
value = data.get(key) if isinstance(data, dict) else None
if key == "enabled":
    if not isinstance(value, bool):
        sys.exit("Expected a boolean enabled in the prompt scoring response")
    print(json.dumps(value))
else:
    if not isinstance(value, str) or not value:
        sys.exit("No primary text model in server status")
    slots = data.get("slots")
    if slots is not None:
        if not isinstance(slots, list) or not slots or not isinstance(slots[0], dict):
            sys.exit("Invalid text slots in server status")
        if slots[0].get("loaded") is False:
            sys.exit("The primary text slot is unloaded")
    print(value)
' "$field"
}

scoring_url="$BASE_URL/v1/server/prompt_logprobs"
set_scoring() {
    actual=$(server_field enabled "$scoring_url" -H 'Content-Type: application/json' \
        -d "{\"enabled\": $1}") || return 1
    if [ "$actual" != "$1" ]; then
        echo "Server reported enabled=$actual after requesting enabled=$1" >&2
        return 1
    fi
}

restore() {
    result=$?
    trap - EXIT
    if ! set_scoring false; then
        echo "Could not restore prompt scoring. Check $scoring_url" >&2
        if [ "$result" = 0 ]; then result=1; fi
    fi
    exit "$result"
}

model=$(server_field active_model "$BASE_URL/v1/server/status")
echo "server : $BASE_URL"
echo "model  : $model"
echo "task   : $TASK (limit $LIMIT)"

enabled=$(server_field enabled "$scoring_url")
if [ "$enabled" = false ]; then
    # A lost response can still mean the server applied the change.
    trap restore EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    set_scoring true
fi

"$LM_EVAL" --model local-completions \
    --tasks "$TASK" \
    --limit "$LIMIT" \
    --batch_size 1 \
    --output_path "$OUT" \
    --log_samples \
    --model_args "model=genie-local,tokenizer_backend=huggingface,tokenizer=$TOKENIZER,base_url=$BASE_URL/v1/completions,num_concurrent=1,max_retries=2,tokenized_requests=False,timeout=900" \
    "$@"
