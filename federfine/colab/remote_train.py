"""Executed on the ephemeral Colab runtime by colab_job.py."""

from pathlib import Path
import os
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED


def main():
    import torch

    root = Path("/content")
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).strip()
    print(gpu, flush=True)
    if not any(tag in gpu.split() for tag in ("T4", "L4", "G4")) and "A100" not in gpu:
        raise RuntimeError("Expected a T4, L4, G4 or A100")
    has_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    micro_batch = "4" if has_bf16 else "1"
    print(
        f"Precision: {'BF16' if has_bf16 else 'FP16 + GradScaler'}, micro-batch={micro_batch}",
        flush=True,
    )
    os.environ["USE_HUB_KERNELS"] = "0"
    with ZipFile(root / "input.zip") as data:
        data.extractall(root)
    full = (root / "full.flag").exists()
    output = "checkpoint" if full else "adapter"
    venv = root / "federfine-env"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "venv",
            "--without-pip",
            "--system-site-packages",
            str(venv),
        ],
        check=True,
    )
    python = str(venv / "bin/python")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "--python",
            str(venv),
            "install",
            "-q",
            "transformers==5.27.1",
            "peft==0.22.0",
        ],
        check=True,
    )
    subprocess.run(
        [
            python,
            "-u",
            "-m",
            "federfine.training.train",
            "pairs.jsonl",
            "--output",
            output,
            *(["--full", "--micro-batch-size", micro_batch] if full else []),
            "--batch-size",
            "16" if full else "4" if (root / "manifest.json").exists() else "1",
        ],
        cwd=root,
        check=True,
    )
    reports = []
    files = ["examples"]
    if (root / "manifest.json").exists():
        files.extend(["meaning", "validation"])
    if full:
        import hashlib
        import json

        files.append("intent_cases")
        # Keep individual transfers below notebook gateway limits.
        parts = []
        with (root / output / "model.safetensors").open("rb") as weights:
            while chunk := weights.read(24 * 1024**2):
                (root / f"part-{len(parts)}").write_bytes(chunk)
                parts.append(hashlib.sha256(chunk).hexdigest())
        (root / "parts.json").write_text(json.dumps(parts))
    with ZipFile(root / "adapter.zip", "w", ZIP_DEFLATED) as result:
        for path in (root / output).iterdir():
            if path.is_file() and not (full and path.suffix == ".safetensors"):
                result.write(path, path.relative_to(root))
    from shutil import copyfile

    copyfile(root / "adapter.zip", root / "result.zip")
    with ZipFile(root / "result.zip", "a", ZIP_DEFLATED) as result:
        for name in files:
            print("Evaluating", name, flush=True)
            predictions = f"{name}-predictions.jsonl"
            report = subprocess.check_output(
                [
                    python,
                    "-m",
                    "federfine.evaluation.benchmark",
                    name + ".jsonl",
                    "--adapter",
                    output,
                    "--predictions",
                    predictions,
                ],
                cwd=root,
                text=True,
            )
            print(report, flush=True)
            reports.append(name + "\n" + report)
            result.write(root / predictions, predictions)
        result.writestr("metrics.txt", "\n".join(reports))
        if (root / "manifest.json").exists():
            result.write(root / "manifest.json", "manifest.json")
    print("Adapter ready", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        print("Worker failed", flush=True)
        sys.exit(1)
