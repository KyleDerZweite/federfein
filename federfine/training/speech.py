"""Fit a separate Whisper adapter and transcribe held-out local recordings."""

import argparse
import json
from pathlib import Path
import subprocess

from federfine.training.train import read_rows


def recordings(manifest):
    rows = list(read_rows(manifest))
    seen = set()
    for row in rows:
        path = (manifest.parent / row["audio"]).resolve(strict=True)
        if path in seen or not path.is_file():
            raise ValueError("Each recording must appear exactly once")
        seen.add(path)
        row["audio"] = path
        if row["split"] not in {"asr", "cleanup", "validation", "test"}:
            raise ValueError("Unknown split")
        if row["lang"] not in {"de", "en"} or not row["verbatim"].strip():
            raise ValueError("Expected de or en and a reviewed verbatim transcript")
        if row["split"] != "asr" and not row.get("target", "").strip():
            raise ValueError("Missing cleanup target")
    return rows


def features(processor, path):
    import numpy as np

    audio = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-i",
            str(path),
            "-t",
            "31",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "-",
        ]
    )
    samples = np.frombuffer(audio, dtype="<f4")
    if not 0 < len(samples) <= 480000:
        raise ValueError("Provide nonempty clips of at most 30 seconds")
    return processor.feature_extractor(
        samples, sampling_rate=16000, return_tensors="pt"
    ).input_features


def fit(rows, model, processor, output, device):
    import torch
    from peft import get_peft_model, LoraConfig

    model = get_peft_model(
        model, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"])
    )
    model.train()
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=1e-4
    )
    for i, row in enumerate(rows, 1):
        processor.tokenizer.set_prefix_tokens(
            language=row["lang"], task="transcribe", predict_timestamps=False
        )
        labels = processor.tokenizer(row["verbatim"], return_tensors="pt").input_ids[
            :, 1:
        ]
        optimizer.zero_grad()
        loss = model(
            input_features=features(processor, row["audio"]).to(device),
            labels=labels.to(device),
            use_cache=False,
        ).loss
        if not torch.isfinite(loss):
            raise ValueError("Non-finite ASR loss")
        loss.backward()
        optimizer.step()
        print(f"ASR step {i}/{len(rows)} loss {loss.item():.4f}")
    model.save_pretrained(output)


def transcribe(rows, model, processor, output, device, adapter, split):
    import torch
    from federfine.evaluation.benchmark import metrics

    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.eval()
    pairs = []
    with torch.inference_mode():
        for row in rows:
            ids = model.generate(
                input_features=features(processor, row["audio"]).to(device),
                language=row["lang"],
                task="transcribe",
                do_sample=False,
            )
            raw = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
            if not raw:
                raise ValueError("Empty ASR result")
            pairs.append(
                dict(
                    raw=raw,
                    target=row["target"],
                    terms=row.get("terms", []),
                    split="train" if split == "cleanup" else split,
                )
            )
    print(
        "ASR",
        metrics(
            [dict(raw=r["verbatim"], target=r["verbatim"]) for r in rows],
            [p["raw"] for p in pairs],
        )["wer"],
        "WER",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        for pair in pairs:
            file.write(json.dumps(pair, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", default="openai/whisper-large-v3-turbo")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument(
        "--split", choices=["asr", "cleanup", "validation", "test"], default="asr"
    )
    args = parser.parse_args()
    rows = [row for row in recordings(args.manifest) if row["split"] == args.split]
    if not rows or args.output.exists() or (args.adapter and args.split == "asr"):
        parser.error(
            "Use a populated split, a new destination and adapters only for inference"
        )
    import torch
    from transformers import WhisperProcessor, WhisperForConditionalGeneration

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = WhisperProcessor.from_pretrained(args.base)
    model = WhisperForConditionalGeneration.from_pretrained(args.base).to(device)
    if args.split == "asr":
        fit(rows, model, processor, args.output, device)
    else:
        transcribe(
            rows, model, processor, args.output, device, args.adapter, args.split
        )


if __name__ == "__main__":
    main()
