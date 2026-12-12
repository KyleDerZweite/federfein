"""Generate bounded, resumable speech batches."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

from federfine.datasets.generate import generate
from federfine.training.train import read_rows


def batches(seeds, model, cli, root, limit, size=12):
    fingerprint = sha256(
        json.dumps([seeds, str(model), size], sort_keys=True).encode()
    ).hexdigest()[:16]
    directory = root / fingerprint
    completed = 0
    for start in range(0, len(seeds), size):
        path = directory / f"{start:06}.jsonl"
        if path.exists():
            continue
        print(f"Generating {path}", flush=True)
        generate(seeds[start : start + size], model, cli, path)
        completed += 1
        if completed == limit:
            break
    return directory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=1, help="Number of new batches")
    parser.add_argument("--seeds", type=Path, default=Path(".local/seeds.jsonl"))
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("Choose at least one batch")
    print(
        batches(
            list(read_rows(args.seeds)),
            Path(os.environ["WHISPER_MODEL"]),
            os.getenv("WHISPER_CLI", "whisper-cli"),
            Path(".local/batches"),
            args.limit,
        )
    )
