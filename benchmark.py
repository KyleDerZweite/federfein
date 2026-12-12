"""Compare copy-through and a PEFT adapter on the same held-out text."""

import argparse
import json
from pathlib import Path
import re
from train import read_rows, serialize


def distance(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(
                min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (x != y))
            )
        previous = current
    return previous[-1]


def metrics(rows, results):
    counts = {
        key: [0, 0]
        for key in [
            "exact",
            "preserved",
            "wer",
            "cer",
            "length_ratio",
            "term_recall",
            "distractor_rate",
        ]
    }

    def add(key, x, n):
        counts[key][0] += x
        counts[key][1] += n

    for row, text in zip(rows, results, strict=True):
        target = row["target"]
        add("exact", text == target, 1)
        if row["raw"] == target:
            add("preserved", text == target, 1)
        add("wer", distance(target.split(), text.split()), len(target.split()))
        add("cer", distance(target, text), len(target))
        add("length_ratio", len(text), len(target))
        terms = row.get("terms", [])
        for term in set(terms.values() if isinstance(terms, dict) else terms):
            pattern = re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)")
            found = bool(pattern.search(text))
            if pattern.search(target):
                add("term_recall", found, 1)
            elif not pattern.search(row["raw"]):
                add("distractor_rate", found, 1)
    return {key: round(x / n, 4) if n else None for key, (x, n) in counts.items()}


def predict(rows, adapter):
    import torch
    from peft import PeftModel, PeftConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = PeftConfig.from_pretrained(adapter).base_model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(adapter)
    model = AutoModelForCausalLM.from_pretrained(
        base, dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    )
    model = (
        PeftModel.from_pretrained(model, adapter)
        .to("cuda" if torch.cuda.is_available() else "cpu")
        .eval()
    )
    for row in rows:
        encoded = tokenizer(
            serialize(row), add_special_tokens=False, return_tensors="pt"
        ).to(model.device)
        size = encoded.input_ids.shape[1]
        tokens = model.generate(
            **encoded,
            do_sample=False,
            max_new_tokens=min(512, size * 2),
            pad_token_id=tokenizer.eos_token_id,
        )[0, size:]
        yield tokenizer.decode(tokens, skip_special_tokens=True).strip()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, nargs="?", default=Path("examples.jsonl"))
    parser.add_argument("--adapter")
    args = parser.parse_args()
    rows = list(read_rows(args.file))
    if not rows or any(row.get("split") == "train" for row in rows):
        parser.error("Expected nonempty evaluation data")
    print("Copy", json.dumps(metrics(rows, [row["raw"] for row in rows])))
    if args.adapter:
        print("Adapter", json.dumps(metrics(rows, predict(rows, args.adapter))))
