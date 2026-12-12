"""Reproduce the first public cleanup split without allocating a GPU."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from federfine.evaluation.benchmark import metrics
from federfine.datasets.fidelity import check_public
from federfine.training.train import encode, load_pairs, read_rows, BASE, REVISION

DATASET = "KyleDerErste/federfine-data"
COMMIT = "3ff5704cee78069bdd97b2b1a4e0bd67660d3a7b"
DIGEST = "642e273d363fa2ff38796bab7b1d3dab04a1e2ef73cf29889d02982f68824c0a"
ROOT = Path(".local/pilot-4034")


def split(rows, count=200):
    check_public(rows)
    if not 0 < count < len(rows):
        raise ValueError("Invalid holdout size")
    ordered = sorted(rows, key=lambda row: sha256(row["target"].encode()).digest())
    return ordered[count:], [dict(row, split="validation") for row in ordered[:count]]


def prepare(source):
    if sha256(source.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected dataset checksum")
    pairs = load_pairs([source])
    if len(pairs) != 4034:
        raise ValueError("Expected 4,034 distinct training prompts")
    train, validation = split(list(read_rows(source)))
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    lengths = [len(encode(tokenizer, pair)[0]) for pair in pairs]
    ROOT.mkdir(exist_ok=True, parents=True)
    manifest = dict(
        dataset=DATASET,
        revision=COMMIT,
        sha256=DIGEST,
        base=BASE,
        base_revision=REVISION,
        max_tokens=max(lengths),
        train=len(train),
        validation=len(validation),
        copy=metrics(validation, [r["raw"] for r in validation]),
    )
    for name, rows in (("train", train), ("validation", validation)):
        content = "".join(
            json.dumps(r, ensure_ascii=False) + "\n" for r in rows
        ).encode()
        (ROOT / f"{name}.jsonl").write_bytes(content)
        manifest[name + "_sha256"] = sha256(content).hexdigest()
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    if not args.source:
        from huggingface_hub import hf_hub_download

        args.source = Path(
            hf_hub_download(
                DATASET,
                "train.jsonl",
                repo_type="dataset",
                revision=COMMIT,
                token=False,
            )
        )
    prepare(args.source)
    if args.launch:
        from federfine.colab.colab_job import run

        run(ROOT / "train.jsonl", pilot=True)
