"""Compare HellaSwag lm_eval --log_samples runs by document ID."""
import argparse
import json
import math


def load(path):
    rows = {}
    with open(path, encoding="utf-8") as source:
        for n, line in enumerate(source, 1):
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path} line {n} has invalid JSON") from exc
            doc_id = row.get("doc_id") if isinstance(row, dict) else None
            if type(doc_id) is not int or doc_id < 0:
                raise ValueError(f"{path} line {n} needs an integer doc_id")
            if doc_id in rows:
                raise ValueError(f"{path} has duplicate doc_id {doc_id}")
            rows[doc_id] = row
    if not rows:
        raise ValueError(f"{path} has no samples")
    return rows


def scores(row, count):
    responses = row.get("filtered_resps")
    if not isinstance(responses, list) or len(responses) != count:
        raise ValueError("expected one filtered response per choice")
    values = []
    for response in responses:
        if not isinstance(response, list) or not response or isinstance(response[0], bool):
            raise ValueError("missing loglikelihood")
        # lm_eval can serialize the loglikelihood as a string.
        value = float(response[0])
        if not math.isfinite(value):
            raise ValueError("non-finite loglikelihood")
        values.append(value)
    for key in ("acc", "acc_norm"):
        if row.get(key) not in (0, 1):
            raise ValueError(f"invalid {key}")
    return values


def pair(a, b):
    doc = a.get("doc")
    if not isinstance(doc, dict) or not isinstance(b.get("doc"), dict):
        raise ValueError("missing document")
    choices = doc.get("choices", doc.get("endings"))
    if (not isinstance(choices, list) or len(choices) < 2
            or not all(isinstance(choice, str) for choice in choices)):
        raise ValueError("missing ordered choices")
    if choices != b["doc"].get("choices", b["doc"].get("endings")):
        raise ValueError("different choices or choice order")
    label = doc.get("label")
    other_label = b["doc"].get("label")
    if type(other_label) is not type(label) or label != other_label:
        raise ValueError("different gold labels")
    if type(label) not in (int, str) or not 0 <= int(label) < len(choices):
        raise ValueError("invalid gold label")
    # Matching IDs alone say nothing about the dataset revision, few-shot
    # context, or the order actually sent for scoring.
    for key in ("doc", "arguments", "target", "filter",
                "doc_hash", "prompt_hash", "target_hash"):
        if a.get(key) != b.get(key):
            raise ValueError(f"different {key}")
    return int(label), scores(a, len(choices)), scores(b, len(choices))


def compare(board, reference):
    if board.keys() != reference.keys():
        first = min(board.keys() ^ reference.keys())
        raise ValueError(f"doc_id {first} occurs in only one run")

    # Validate every pair before printing even a partial comparison.
    items = []
    for doc_id in sorted(board):
        try:
            items.append((doc_id, *pair(board[doc_id], reference[doc_id])))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"doc_id {doc_id}: {exc}") from exc

    same_argmax = both_acc = 0
    print("%-5s %-4s %-7s %-7s %-6s %s" % ("item", "gold", "board", "hf", "match", "board lps"))
    for doc_id, gold, la, lb in items:
        pa, pb = la.index(max(la)), lb.index(max(lb))
        same_argmax += pa == pb
        both_acc += (pa == gold) == (pb == gold)
        print("%-5d %-4d %-7d %-7d %-6s %s"
              % (doc_id, gold, pa, pb, "yes" if pa == pb else "NO",
                 [round(x, 1) for x in la]))

    n = len(items)
    print()
    print("items                : %d" % n)
    for key in ("acc", "acc_norm"):
        acc_a = sum(r[key] for r in board.values()) / n
        acc_b = sum(r[key] for r in reference.values()) / n
        print("%-8s board=%.3f  hf=%.3f" % (key, acc_a, acc_b))
    print("same argmax          : %d/%d (%.0f%%)" % (same_argmax, n, 100 * same_argmax / n))
    print("same correctness     : %d/%d" % (both_acc, n))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("board", help="one samples_hellaswag_*.jsonl file")
    parser.add_argument("reference", help="matching reference samples file")
    args = parser.parse_args()
    try:
        compare(load(args.board), load(args.reference))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
