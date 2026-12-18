"""Train on a dedicated Colab GPU and download the resulting model."""

import argparse
from hashlib import sha256
import json
import os
import sys
import time
from pathlib import Path
import subprocess
from uuid import uuid4
from zipfile import ZipFile

from federfine.training.train import load_pairs


def package(source, archive):
    pairs = load_pairs([source])
    content = "".join(
        json.dumps({**json.loads(prompt), "target": target}, ensure_ascii=False) + "\n"
        for prompt, target in pairs
    )
    with ZipFile(archive, "x") as bundle:
        for name in (
            "federfine/colab/remote_train.py",
            "federfine/training/train.py",
            "federfine/evaluation/benchmark.py",
            "examples.jsonl",
            "meaning.jsonl",
        ):
            bundle.write(name)
        bundle.writestr("pairs.jsonl", content)


def monitor(cli, name, folder, deadline, keepalive_every=9):
    log = folder / "training.log"
    failures = 0
    polls = 0
    while time.monotonic() < deadline:
        time.sleep(20)
        polls += 1
        if keepalive_every and polls % keepalive_every == 0:
            try:
                cli(
                    "exec", "-s", name, "-f", "federfine/colab/keepalive.py", timeout=30
                )
            except subprocess.SubprocessError:
                pass
        try:
            cli("download", "-s", name, "/content/training.log", str(log))
        except subprocess.SubprocessError:
            failures += 1
            if failures >= 5:
                raise
            continue
        failures = 0
        lines = log.read_text(errors="replace").splitlines()
        if lines:
            print(lines[-1], flush=True)
            if lines[-1] == "Adapter ready":
                return
            if lines[-1] == "Worker failed":
                raise RuntimeError(f"Training failed. See {log}")
    raise TimeoutError("Colab training exceeded the time limit")


def retrieve_weights(cli, name, folder):
    cli("download", "-s", name, "/content/parts.json", str(folder / "parts.json"))
    hashes = json.loads((folder / "parts.json").read_text())
    if not hashes:
        raise ValueError("Empty checkpoint")
    temp = folder / "weights.tmp"
    part = folder / "part.tmp"
    with temp.open("wb") as stream:
        for i, digest in enumerate(hashes):
            for attempt in range(3):
                try:
                    cli("download", "-s", name, f"/content/part-{i}", str(part))
                    content = part.read_bytes()
                    if sha256(content).hexdigest() != digest:
                        raise ValueError("Checkpoint checksum mismatch")
                    stream.write(content)
                    part.unlink()
                    break
                except (ValueError, subprocess.SubprocessError):
                    if attempt == 2:
                        raise
    temp.replace(folder / "checkpoint/model.safetensors")


def run(source, smoke=False, pilot=False, full=False, gpu="L4"):
    if gpu not in ("T4", "L4", "A100"):
        raise ValueError("Choose T4, L4 or A100")
    if full and (not pilot or smoke):
        raise ValueError("Full training requires a pilot split")
    name = "federfine-" + uuid4().hex[:10]
    folder = Path(".local") / name
    folder.mkdir(parents=True)
    archive = folder / "input.zip"
    package(source, archive)
    if pilot:
        with ZipFile(archive, "a") as bundle:
            if full:
                bundle.writestr("full.flag", "")
                bundle.write("tests/intent_cases.jsonl", "intent_cases.jsonl")
            for file in ("validation.jsonl", "manifest.json"):
                bundle.write(source.with_name(file), file)
    print(f"Session {name}, results in {folder}", flush=True)

    def cli(*args, timeout=120):
        env = os.environ.copy()
        if args[0] == "new":
            env.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "300")
            env.setdefault("COLAB_CLI_ASSIGN_RETRIES", "0")
        subprocess.run(["colab", *args], check=True, timeout=timeout, env=env)

    def runtime(action):
        project = os.getenv("FEDERFINE_COLAB_PROJECT")
        if project:
            python = os.environ["FEDERFINE_COLAB_PYTHON"]
            subprocess.run(
                [
                    python,
                    "-m",
                    "federfine.colab.public_api",
                    project,
                    action,
                    name,
                    "--gpu",
                    gpu,
                ],
                check=True,
                timeout=750,
            )
        elif action == "new":
            cli("new", "-s", name, "--gpu", gpu, timeout=360)
        else:
            cli("stop", "-s", name)

    def usage(stage):
        result = subprocess.check_output(["colab", "usage"], text=True, timeout=30)
        (folder / f"{stage}.txt").write_text(result)
        print(stage, result, flush=True)

    usage("before")
    try:
        runtime("new")
        usage("running")
        cli("upload", "-s", name, str(archive), "/content/input.zip")
        limit = 600 if smoke else 14400
        deadline = time.monotonic() + limit
        for attempt in range(3):
            try:
                cli("exec", "-s", name, "-f", "federfine/colab/launch.py", timeout=45)
                break
            except subprocess.SubprocessError:
                if attempt == 2:
                    raise
                time.sleep(5)
        try:
            monitor(cli, name, folder, deadline)
        except (RuntimeError, TimeoutError, subprocess.SubprocessError) as error:
            try:
                cli(
                    "download",
                    "-s",
                    name,
                    "/content/adapter.zip",
                    str(folder / "partial.zip"),
                )
            except subprocess.SubprocessError:
                error.add_note("No partial adapter could be downloaded.")
            raise
        for attempt in range(3):
            try:
                cli(
                    "download",
                    "-s",
                    name,
                    "/content/result.zip",
                    str(folder / "result.zip"),
                )
                break
            except subprocess.SubprocessError:
                if attempt == 2:
                    raise
                time.sleep(5)
        with ZipFile(folder / "result.zip") as result:
            for file in (
                ("checkpoint/config.json", "metrics.txt")
                if full
                else (
                    "adapter/adapter_config.json",
                    "adapter/adapter_model.safetensors",
                    "metrics.txt",
                )
            ):
                result.getinfo(file)
            result.extractall(folder)
        if full:
            retrieve_weights(cli, name, folder)
        print((folder / "metrics.txt").read_text())
    finally:
        failure = sys.exception()
        try:
            runtime("stop")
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
