"""Exercise the example commands without a device, dataset or lm_eval install."""
import json
import os
import shlex
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

import pytest


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "lm_eval"
STATUS = {"active_model": "primary", "slots": [
    {"active_model": "primary"}, {"active_model": "second"}],
    "vlm_slots": [{"active_model": "vision"}]}
ON = {"enabled": True}
OFF = {"enabled": False}


@pytest.mark.parametrize("readme", ["README.md", "README.ja.md"])
def test_direct_commands_use_the_full_post_url(readme):
    text = (EXAMPLE / readme).read_text().replace("\\\n", "")
    commands = [shlex.split(line) for line in text.splitlines()
                if line.startswith("/tmp/lmeval/bin/lm_eval --model local-")]
    paths = {"local-completions": "/v1/completions",
             "local-chat-completions": "/v1/chat/completions"}
    assert {args[2] for args in commands} == paths.keys()
    for args in commands:
        params = args[args.index("--model_args") + 1].split(",")
        assert "base_url=$BASE_URL" + paths[args[2]] in params
        if args[2] == "local-chat-completions":
            assert "--apply_chat_template" in args


def run_wrapper(*replies, fail=False):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            calls.append((self.path, json.loads(body) if body else None))
            reply = replies[len(calls) - 1] if len(calls) <= len(replies) else 500
            self.send_response(reply if isinstance(reply, int) else 200)
            self.end_headers()
            self.wfile.write(json.dumps(reply, indent=2).encode())

        do_POST = do_GET

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        base = f"http://127.0.0.1:{server.server_port}"
        worker = Thread(target=server.serve_forever, args=(0.01,))
        worker.start()
        try:
            result = subprocess.run(
                ["sh", EXAMPLE / "run_lm_eval.sh", base, "local tokenizer",
                 "hellaswag", "2", "--seed", "123"],
                env={**os.environ, "LM_EVAL": "false" if fail else "echo",
                     "no_proxy": "127.0.0.1"},
                text=True, capture_output=True, timeout=15)
        finally:
            server.shutdown()
            worker.join()
    return result, calls, base


def test_wrapper_reads_primary_and_restores_scoring():
    r, calls, base = run_wrapper(STATUS, OFF, ON, OFF)
    assert r.returncode == 0, r.stderr
    assert "model  : primary\n" in r.stdout and "vision" not in r.stdout
    assert f"base_url={base}/v1/completions," in r.stdout
    assert "tokenizer=local tokenizer," in r.stdout and "--seed 123" in r.stdout
    scoring = "/v1/server/prompt_logprobs"
    assert calls == [("/v1/server/status", None), (scoring, None),
                     (scoring, ON), (scoring, OFF)]


def test_wrapper_leaves_enabled_server_alone():
    r, calls, _ = run_wrapper(STATUS, ON)
    assert r.returncode == 0 and "--model " in r.stdout
    assert len(calls) == 2


@pytest.mark.parametrize("replies", [
    (500,), ({"active_model": None},),
    ({"active_model": "old", "slots": [{"loaded": False}]},),
    (STATUS, 503), (STATUS, {"enabled": "false"}),
    (STATUS, OFF, 500, OFF), (STATUS, OFF, OFF, OFF),
])
def test_wrapper_never_launches_after_setup_failure(replies):
    r, calls, _ = run_wrapper(*replies)
    assert r.returncode != 0 and "--model " not in r.stdout
    assert r.stderr
    if len(replies) <= 2:
        assert all(body is None for _, body in calls)
    else:
        assert [body for _, body in calls] == [None, None, ON, OFF]


def test_wrapper_restores_after_evaluation_error():
    r, calls, _ = run_wrapper(STATUS, OFF, ON, OFF, fail=True)
    assert r.returncode != 0
    assert [body for _, body in calls] == [None, None, ON, OFF]


@pytest.mark.parametrize("failed_restore", [500, ON])
def test_wrapper_reports_restore_failure(failed_restore):
    r, calls, _ = run_wrapper(STATUS, OFF, ON, failed_restore)
    assert "--model " in r.stdout and r.returncode != 0
    assert "restore" in r.stderr and calls[-1][1] == OFF


def sample(doc_id):
    return {"doc_id": doc_id, "doc": {"label": "0", "choices": ["yes", "no"]},
            "filtered_resps": [["-1.5", "False"], ["-2", "False"]],
            "acc": 1.0, "acc_norm": 1.0}


def compare(tmp_path, board, reference):
    files = [tmp_path / name for name in ("board.jsonl", "reference.jsonl")]
    for path, rows in zip(files, (board, reference)):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return subprocess.run([sys.executable, "-O", EXAMPLE / "compare_runs.py", *files],
                          text=True, capture_output=True, timeout=10)


def test_compare_by_id_in_different_file_orders(tmp_path):
    other = dict(sample(2), filtered_resps=[[-3], [-1]], acc=0, acc_norm=0)
    r = compare(tmp_path, [sample(1), sample(2)], [other, sample(1)])
    assert r.returncode == 0, r.stderr
    assert "same argmax          : 1/2 (50%)" in r.stdout
    assert "acc      board=1.000  hf=0.500" in r.stdout


@pytest.mark.parametrize("board,reference", [
    ([], []),
    ([sample(1)], [sample(2)]),
    ([sample(1), sample(2)], [sample(1)]),
    ([sample(1)] * 2, [sample(1)] * 2),
    ([sample(1), sample(2)], [sample(1)] * 2),
])
def test_compare_requires_matching_unique_ids(tmp_path, board, reference):
    r = compare(tmp_path, board, reference)
    assert r.returncode != 0 and not r.stdout
    assert r.stderr and "Traceback" not in r.stderr


@pytest.mark.parametrize("changes", [
    {"doc": {"label": "0", "choices": ["no", "yes"]}},
    {"doc": {"label": "1", "choices": ["yes", "no"]}},
    {"doc": {"label": "0"}},
    {"arguments": {"gen_args_0": {"arg_1": " no"}}},
    {"filtered_resps": [[0]]},
    {"filtered_resps": [[0], ["NaN"]]},
    {"acc_norm": None},
])
def test_compare_rejects_bad_pair_before_printing_any_items(tmp_path, changes):
    r = compare(tmp_path, [sample(1), sample(2)], [sample(1), dict(sample(2), **changes)])
    assert r.returncode != 0 and not r.stdout
    assert "2" in r.stderr and "Traceback" not in r.stderr
