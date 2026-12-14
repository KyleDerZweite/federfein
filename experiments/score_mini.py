"""Summarize paired short, long and literal results from mini_eval."""

from pathlib import Path
import sys
import json
from federfine.evaluation.benchmark import metrics


def load(name):
    result = []
    for suffix, count in [("", 185), ("-long", 87), ("-lit", 24)]:
        path = Path(f".local/{name}{suffix}.jsonl")
        rows = list(map(json.loads, path.read_text().splitlines()))
        if len(rows) != count:
            raise ValueError(path)
        result.extend(rows)
    return result


def compare(reference, name):
    data = load(name)
    wins = losses = changed = 0
    for a, b in zip(reference, data, strict=True):
        if any(a.get(k) != b.get(k) for k in ("raw", "target", "terms")):
            raise ValueError(name)
        wins += a["pred"] != a["target"] == b["pred"]
        losses += a["pred"] == a["target"] != b["pred"]
        changed += a["pred"] != b["pred"]
    print(
        name,
        dict(
            wins=wins,
            losses=losses,
            changed=changed,
            exact=sum(r["pred"] == r["target"] for r in data),
        ),
        metrics(data, [r["pred"] for r in data]),
    )


if __name__ == "__main__":
    baseline = load("installed")
    for name in ["installed", *sys.argv[1:]]:
        compare(baseline, name)
