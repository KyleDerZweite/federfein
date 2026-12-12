"""Executed on the ephemeral Colab runtime by colab_job.py."""

from pathlib import Path
import os
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import torch

root = Path("/content")
gpu = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
).strip()
print(gpu, flush=True)
if "L4" not in gpu.split():
    raise RuntimeError("Expected an L4")

if not torch.cuda.is_bf16_supported(including_emulation=False):
    raise RuntimeError("The L4 pilot requires native BF16")
os.environ["USE_HUB_KERNELS"] = "0"
with ZipFile(root / "input.zip") as data:
    data.extractall(root)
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
    [python, "-u", "train.py", "pairs.jsonl", "--output", "adapter"],
    cwd=root,
    check=True,
)
metrics = subprocess.check_output(
    [python, "benchmark.py", "--adapter", "adapter"], cwd=root, text=True
)
with ZipFile(root / "result.zip", "w", ZIP_DEFLATED) as result:
    result.writestr("metrics.txt", metrics)
    for path in (root / "adapter").iterdir():
        if path.is_file():
            result.write(path, path.relative_to(root))
print("Adapter ready", flush=True)
