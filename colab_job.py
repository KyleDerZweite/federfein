"""Run reviewed pairs on a dedicated L4 and bring the adapter home."""

import argparse
import json
import os
import sys
from pathlib import Path
import subprocess
from uuid import uuid4
from zipfile import ZipFile

from train import load_pairs


def package(source, archive):
    pairs = load_pairs([source])
    content = "".join(
        json.dumps({**json.loads(prompt), "target": target}, ensure_ascii=False) + "\n"
        for prompt, target in pairs
    )
    with ZipFile(archive, "x") as bundle:
        for name in ("train.py", "benchmark.py", "examples.jsonl", "meaning.jsonl"):
            bundle.write(name)
        bundle.writestr("pairs.jsonl", content)


def run(source, smoke=False):
    name = "federfine-" + uuid4().hex[:10]
    folder = Path(".local") / name
    folder.mkdir(parents=True)
    archive = folder / "input.zip"
    package(source, archive)
    print(f"Session {name}, results in {folder}", flush=True)

    def cli(*args, timeout=120):
        env = os.environ.copy()
        if args[0] == "new":
            env.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "300")
            env.setdefault("COLAB_CLI_ASSIGN_RETRIES", "0")
        subprocess.run(["colab", *args], check=True, timeout=timeout, env=env)

    def usage(stage):
        result = subprocess.check_output(["colab", "usage"], text=True, timeout=30)
        (folder / f"{stage}.txt").write_text(result)
        print(stage, result, flush=True)

    usage("before")
    try:
        cli("new", "-s", name, "--gpu", "L4", timeout=360)
        usage("running")
        cli("upload", "-s", name, str(archive), "/content/input.zip")
        limit = 600 if smoke else 14400
        cli(
            "exec",
            "-s",
            name,
            "--timeout",
            str(limit),
            "-f",
            "remote_train.py",
            timeout=limit,
        )
        cli("download", "-s", name, "/content/result.zip", str(folder / "result.zip"))
        with ZipFile(folder / "result.zip") as result:
            for file in (
                "adapter/adapter_config.json",
                "adapter/adapter_model.safetensors",
                "metrics.txt",
            ):
                result.getinfo(file)
            result.extractall(folder)
        print((folder / "metrics.txt").read_text())
    finally:
        failure = sys.exception()
        try:
            cli("stop", "-s", name)
        except subprocess.SubprocessError as error:
            if failure is None:
                raise
            failure.add_note(
                f"Could not confirm shutdown for {name}: {error}. Check colab sessions."
            )
        finally:
            try:
                usage("after")
            except subprocess.SubprocessError:
                print("Balance unavailable. Check colab usage.", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.source, args.smoke)
