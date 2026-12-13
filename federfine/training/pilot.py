"""Prepare the fixed public split and optionally launch a Colab training job."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from federfine.evaluation.benchmark import metrics
from federfine.datasets.fidelity import check_public
from federfine.training.train import (
    BASE,
    REVISION,
    encode,
    load_pairs,
    read_rows,
    serialize,
)
from federfine.training.conservative import rebalance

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


def prepare(source, conservative=False, *, balanced=False):
    if sha256(source.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected dataset checksum")
    pairs = load_pairs([source])
    if len(pairs) != 4034:
        raise ValueError("Expected 4,034 distinct training prompts")
    train, validation = split(list(read_rows(source)))
    root = ROOT
    recipe = "original"
    if conservative or balanced:
        recipe = "balanced" if balanced else "conservative"
        train = rebalance(train, balanced=balanced)
        check_public(
            train + validation + list(read_rows(Path("tests/intent_cases.jsonl")))
        )
        root = ROOT.with_name("pilot-v3" if balanced else "pilot-v2")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    root.mkdir(exist_ok=True, parents=True)
    training_file = root / "train.jsonl"
    pairs = [(serialize(r), r["target"]) for r in train + validation]
    lengths = [len(encode(tokenizer, pair)[0]) for pair in pairs]

    manifest = dict(
        dataset=DATASET,
        revision=COMMIT,
        sha256=DIGEST,
        base=BASE,
        base_revision=REVISION,
        max_tokens=max(lengths),
        train=len(train),
        identities=sum(r["raw"] == r["target"] for r in train),
        recipe=recipe,
        validation=len(validation),
        copy=metrics(validation, [r["raw"] for r in validation]),
    )
    for name, rows in (("train", train), ("validation", validation)):
        content = "".join(
            json.dumps(r, ensure_ascii=False) + "\n" for r in rows
        ).encode()
        (root / f"{name}.jsonl").write_bytes(content)
        manifest[name + "_sha256"] = sha256(content).hexdigest()
    if len(load_pairs([training_file])) != len(train):
        raise ValueError("Repeated training prompt")
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)
    return training_file


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--launch", action="store_true")
    recipes = parser.add_mutually_exclusive_group()
    recipes.add_argument("--conservative", action="store_true")
    recipes.add_argument("--balanced", action="store_true")
    parser.add_argument(
        "--full-colab",
        choices=["T4", "L4", "A100"],
        help="Launch full text fine-tuning on the balanced split",
    )
    args = parser.parse_args()
    if args.full_colab and (args.conservative or args.launch):
        parser.error("--full-colab launches the balanced recipe directly")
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
    source = prepare(
        args.source, args.conservative, balanced=args.balanced or bool(args.full_colab)
    )
    if args.launch or args.full_colab:
        from federfine.colab.colab_job import run

        run(source, pilot=True, full=bool(args.full_colab), gpu=args.full_colab or "L4")
