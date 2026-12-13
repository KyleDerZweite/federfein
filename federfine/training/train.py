"""Fit a full text model or LoRA adapter on explicitly reviewed transcript pairs."""

import argparse
import json
from pathlib import Path


BASE = "Qwen/Qwen3.5-0.8B-Base"
REVISION = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"


def base_dtype(torch):
    # Emulated BF16 reports as supported on T4 but lacks native tensor cores.
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported(
        including_emulation=False
    ):
        return torch.bfloat16
    return torch.float32


def full_amp_dtype(torch):
    if not torch.cuda.is_available():
        return None
    if torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    return torch.float16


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
        for row in read_rows(Path(__file__).resolve().parents[2] / filename)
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


def pad_batch(batch, eos):
    width = max(len(ids) for ids, _ in batch)
    ids = [x + [eos] * (width - len(x)) for x, _ in batch]
    labels = [y + [-100] * (width - len(y)) for _, y in batch]
    mask = [[1] * len(x) + [0] * (width - len(x)) for x, _ in batch]
    return ids, labels, mask


def chunks(batch, limit):
    """Scale each microbatch by its share of supervised tokens, including EOS."""
    total = sum(label != -100 for _, labels in batch for label in labels)
    for start in range(0, len(batch), limit):
        part = batch[start : start + limit]
        count = sum(label != -100 for _, labels in part for label in labels)
        yield part, count / total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--output", type=Path, default=Path(".local/adapter"))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--micro-batch-size", type=int)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Full text BF16 fine-tuning with FP32 master weights",
    )
    args = parser.parse_args()
    if (
        args.micro_batch_size is not None
        and not 1 <= args.micro_batch_size <= args.batch_size
    ):
        parser.error("Microbatch size must be between one and batch size")
    if args.batch_size < 1:
        parser.error("Expected positive batch size")
    pairs = load_pairs(args.files)
    if args.output.exists():
        parser.error("Choose a new output directory")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    revision = REVISION if args.base == BASE else None
    tokenizer = AutoTokenizer.from_pretrained(args.base, revision=revision)
    data = [encode(tokenizer, pair) for pair in pairs]
    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        dtype=torch.float32 if args.full else base_dtype(torch),
        revision=revision,
    )
    print(f"Training on {device} with base weights in {model.dtype}", flush=True)
    amp_dtype = full_amp_dtype(torch) if args.full else None
    use_fp16 = amp_dtype == torch.float16
    if args.full:
        if amp_dtype is None:
            parser.error("Full training requires a CUDA GPU")
        if use_fp16:
            model.gradient_checkpointing_enable()
            model.config.use_cache = False
        model.requires_grad_(True).to(device)
        print(
            f"Full training autocast: {amp_dtype}, trainable parameters:",
            sum(p.numel() for p in model.parameters()),
        )
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                task_type="CAUSAL_LM",
                revision=revision,
                r=8,
                lora_alpha=16,
                target_modules=["q_proj", "v_proj"],
            ),
        ).to(device)
    model.train()
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=8e-6 if args.full else 1e-4,
        fused=True if args.full else None,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    order = torch.randperm(len(data)).tolist()
    for start in range(0, len(order), args.batch_size):
        batch = [data[i] for i in order[start : start + args.batch_size]]
        optimizer.zero_grad()
        step_loss = 0.0
        for part, weight in chunks(batch, args.micro_batch_size or args.batch_size):
            ids, labels, mask = pad_batch(part, tokenizer.eos_token_id)
            with torch.autocast(
                device, dtype=amp_dtype or torch.bfloat16, enabled=args.full
            ):
                loss = model(
                    input_ids=torch.tensor(ids, device=device),
                    attention_mask=torch.tensor(mask, device=device),
                    labels=torch.tensor(labels, device=device),
                    use_cache=False,
                ).loss
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            if use_fp16:
                scaler.scale(loss * weight).backward()
            else:
                (loss * weight).backward()
            step_loss += loss.detach().item() * weight
        if args.full:
            if use_fp16:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=not use_fp16
            )
        if use_fp16:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        if start % (25 * args.batch_size) == 0 or start + len(batch) == len(data):
            print(
                f"Examples {start + len(batch)}/{len(data)} loss {step_loss:.4f}",
                flush=True,
            )
    if args.full:
        model.bfloat16()
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
