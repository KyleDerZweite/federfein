"""Compare copy-through and a full checkpoint or PEFT adapter on the same held-out text."""

import argparse
import json
from pathlib import Path
import re
from federfine.training.train import base_dtype, read_rows, serialize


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

    full = (Path(adapter) / "config.json").is_file() and not (
        Path(adapter) / "adapter_config.json"
    ).exists()
    config = None if full else PeftConfig.from_pretrained(adapter)
    base = adapter if full else config.base_model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(adapter)
    model = AutoModelForCausalLM.from_pretrained(
        base,
        dtype=base_dtype(torch),
        revision=None if full else config.revision,
    )
    model = (
        (model if full else PeftModel.from_pretrained(model, adapter))
        .to("cuda" if torch.cuda.is_available() else "cpu")
        .eval()
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompts = [serialize(row) for row in rows]
    order = sorted(range(len(rows)), key=lambda i: len(prompts[i]))
    results = [""] * len(rows)
    batch_size = 8 if model.device.type == "cuda" else 1
    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        encoded = tokenizer(
            [prompts[i] for i in indices],
            padding=True,
            add_special_tokens=False,
            return_tensors="pt",
        ).to(model.device)
        size = encoded.input_ids.shape[1]
        limits = encoded.attention_mask.sum(dim=1).tolist()
        tokens = model.generate(
            **encoded,
            do_sample=False,
            max_new_tokens=min(512, size * 2),
            pad_token_id=tokenizer.pad_token_id,
        )[:, size:].cpu()
        for i, ids, length in zip(indices, tokens, limits, strict=True):
            results[i] = tokenizer.decode(
                ids[: 2 * length], skip_special_tokens=True
            ).strip()
    yield from results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, nargs="?", default=Path("examples.jsonl"))
    parser.add_argument("--adapter", "--checkpoint")
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    rows = list(read_rows(args.file))
    if not rows or any(row.get("split") == "train" for row in rows):
        parser.error("Expected nonempty evaluation data")
    print("Copy", json.dumps(metrics(rows, [row["raw"] for row in rows])))
    if args.adapter:
        results = list(predict(rows, args.adapter))
        print("Adapter", json.dumps(metrics(rows, results)))
        if args.predictions:
            args.predictions.write_text(
                "".join(
                    json.dumps(dict(row, prediction=result), ensure_ascii=False) + "\n"
                    for row, result in zip(rows, results, strict=True)
                )
            )
