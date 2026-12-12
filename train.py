"""Fit a local LoRA adapter on explicitly reviewed transcript pairs."""

import argparse
import json
from pathlib import Path


def base_dtype(torch):
    # Emulated BF16 reports as supported on T4 but lacks native tensor cores.
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported(
        including_emulation=False
    ):
        return torch.bfloat16
    return torch.float32


def serialize(row):
    return (
        json.dumps(
            {"terms": row.get("terms", []), "raw": row["raw"].strip()},
            ensure_ascii=False,
            sort_keys=True,
        )
        + "\n"
    )


def load_pairs(paths):
    reserved = {
        text
        for filename in ("examples.jsonl", "meaning.jsonl")
        for row in read_rows(Path(__file__).with_name(filename))
        for text in (row["raw"], row["target"])
    }
    pairs = {}
    for path in paths:
        for row in read_rows(path):
            if row.get("split", "train") != "train":
                raise ValueError(f"{path}: held-out data cannot be trained on")
            raw, target = row["raw"].strip(), row["target"].strip()
            if not raw or not target or target in reserved or raw in reserved:
                raise ValueError(f"{path}: empty pair or reserved evaluation text")
            prompt = serialize(row)
            if pairs.setdefault(prompt, target) != target:
                raise ValueError(f"{path}: conflicting targets")
    if not pairs:
        raise ValueError("No reviewed pairs")
    return list(pairs.items())


def read_rows(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def encode(tokenizer, pair):
    prompt, target = pair
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    answer = tokenizer.encode(target, add_special_tokens=False) + [
        tokenizer.eos_token_id
    ]
    if len(prefix) + len(answer) > 2048:
        raise ValueError("Split long dictations before training")
    return prefix + answer, [-100] * len(prefix) + answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--base", default="Qwen/Qwen3.5-0.8B-Base")
    parser.add_argument("--output", type=Path, default=Path(".local/adapter"))
    args = parser.parse_args()
    pairs = load_pairs(args.files)
    if args.output.exists():
        parser.error("Choose a new output directory")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    data = [encode(tokenizer, pair) for pair in pairs]
    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        dtype=base_dtype(torch),
    )
    print(f"Training on {device} with base weights in {model.dtype}", flush=True)
    model = get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
        ),
    ).to(device)
    model.train()
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=1e-4
    )
    for step, index in enumerate(torch.randperm(len(data)).tolist(), 1):
        ids, labels = data[index]
        optimizer.zero_grad()
        loss = model(
            input_ids=torch.tensor([ids], device=device),
            labels=torch.tensor([labels], device=device),
            use_cache=False,
        ).loss
        if not torch.isfinite(loss):
            raise ValueError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        print(f"Step {step}/{len(data)} loss {loss.item():.4f}")
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
