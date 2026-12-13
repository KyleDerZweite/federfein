"""Build a pilot without changing the validation set or step count."""

from hashlib import sha256
from pathlib import Path
from federfine.datasets.fidelity import words


# Square brackets mark an explicit false start. All other words must survive.
def additions(filename="contrast.txt", *, format_all=False):
    for line in Path(__file__).with_name(filename).read_text().splitlines():
        if not line:
            continue
        text, *terms = line.split("|")
        raw = text.replace("[", "").replace("]", "")
        if "[" in text:
            prefix, rest = text.split("[")
            target = prefix + rest.split("]")[1]
        else:
            target = text
        if format_all or terms or "[" in text:
            raw = raw.rstrip(".?").lower()
        yield dict(raw=raw, target=target, terms=terms)


def rebalance(rows, *, balanced=False):
    extra = list(additions())
    if balanced:
        extra.extend(additions("intent.txt", format_all=True))
    identities = round(len(rows) * (0.275 if balanced else 0.375))
    remaining = identities - sum(r["raw"] == r["target"] for r in rows + extra)
    eligible = [
        i
        for i, r in enumerate(rows)
        if not r["terms"]
        and r["raw"] != r["target"]
        and words(r["raw"]) == words(r["target"])
    ]
    eligible.sort(key=lambda i: sha256(("v2:" + rows[i]["target"]).encode()).digest())
    if remaining < 0 or remaining + len(extra) > len(eligible):
        raise ValueError("Insufficient formatting pairs")
    mixed = rows.copy()
    for i, r in zip(eligible, extra):
        mixed[i] = r
    for i in eligible[len(extra) : len(extra) + remaining]:
        mixed[i] = dict(rows[i], raw=rows[i]["target"])
    return mixed
