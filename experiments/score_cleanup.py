"""Summarize local prediction files from experiments.weight_space."""

import json
from pathlib import Path
from federfine.evaluation.benchmark import metrics


def basic(raw):
    text = raw[:1].upper() + raw[1:]
    return text if text.endswith((".", "!", "?")) else text + "."


def main():
    reference = None
    for name in ("base", "random", "rank1", "blend", "fine", "fewshot"):
        data = list(
            map(json.loads, Path(f".local/{name}.jsonl").read_text().splitlines())
        )
        assert len(data) == 161
        inputs = [(r["raw"], r["target"], r.get("terms")) for r in data]
        if reference is None:
            reference = inputs
            for label, fn in [("copy", str), ("basic", basic)]:
                report(label, [dict(r, pred=fn(r["raw"])) for r in data])
        assert inputs == reference
        report(name, data)
        if name == "fewshot":
            report(
                "first line", [dict(r, pred=r["pred"].split("\n", 1)[0]) for r in data]
            )


def report(name, data):
    print(name, "stopped", sum(r.get("stop", False) for r in data))
    for label, group in [
        ("all", data),
        ("meaning", data[:24]),
        ("short", data[24:-24]),
        ("new", data[-24:]),
    ]:
        print(
            label,
            sum(r["pred"] == r["target"] for r in group),
            metrics(group, [r["pred"] for r in group]),
        )


if __name__ == "__main__":
    main()
