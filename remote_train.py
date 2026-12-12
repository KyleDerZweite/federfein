"""Executed on the ephemeral Colab runtime by colab_job.py."""

from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

root = Path("/content")
gpu = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
).strip()
print(gpu, flush=True)
if "L4" not in gpu.split():
    raise RuntimeError("Expected an L4")
with ZipFile(root / "input.zip") as data:
    data.extractall(root)
subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "transformers==5.27.1",
        "peft==0.22.0",
    ],
    check=True,
)
subprocess.run(
    [sys.executable, "-u", "train.py", "pairs.jsonl", "--output", "adapter"],
    cwd=root,
    check=True,
)
metrics = subprocess.check_output(
    [sys.executable, "benchmark.py", "--adapter", "adapter"], cwd=root, text=True
)
with ZipFile(root / "result.zip", "w", ZIP_DEFLATED) as result:
    result.writestr("metrics.txt", metrics)
    for path in (root / "adapter").iterdir():
        if path.is_file():
            result.write(path, path.relative_to(root))
print("Adapter ready", flush=True)
