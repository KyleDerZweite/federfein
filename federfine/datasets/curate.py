"""Review local batches without overwriting hand-maintained pairs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from federfine.training.train import read_rows


def write(path, rows):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    temp.replace(path)


def curate(directory, ask=input):
    decisions = directory / "decisions.jsonl"
    seen = (
        {row["id"]: row for row in read_rows(decisions)} if decisions.exists() else {}
    )
    for path in sorted(directory.glob("[0-9]*.jsonl")):
        for row in read_rows(path):
            key = sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
            if key in seen:
                continue
            print(
                f"\n{row['split']} | {row.get('terms', [])}\nASR    {row['raw']}\nTarget {row['target']}"
            )
            choice = ask("[a]ccept [e]dit [r]eject [s]kip [q]uit > ").strip().lower()
            if choice == "q":
                return
            if choice == "e":
                target = ask("Corrected text > ").strip()
                if not target:
                    continue
                row["target"] = target
            elif choice not in ("a", "r"):
                continue
            seen[key] = dict(id=key, accepted=choice != "r", pair=row)
            with decisions.open("a", encoding="utf-8") as file:
                file.write(json.dumps(seen[key], ensure_ascii=False) + "\n")
    return


def export(directory):
    decisions = directory / "decisions.jsonl"
    rows = (
        [d["pair"] for d in read_rows(decisions) if d["accepted"]]
        if decisions.exists()
        else []
    )
    for split in ("train", "validation"):
        write(
            directory / f"{split}.jsonl", [row for row in rows if row["split"] == split]
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    if not list(folder.glob("[0-9]*.jsonl")):
        parser.error("Expected a batch directory")
    curate(folder)
    export(folder)
