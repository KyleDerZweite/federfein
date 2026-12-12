"""Start once per dedicated runtime, independent of the notebook connection."""

from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

root = Path("/content")
log = root / "training.log"
if not log.exists():
    with ZipFile(root / "input.zip") as archive:
        archive.extract("federfine/colab/remote_train.py", root)
    with log.open("xb") as stream:
        subprocess.Popen(
            [sys.executable, "-u", "federfine/colab/remote_train.py"],
            cwd=root,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
print("Worker log:", log)
