"""Run a local llama.cpp server for one cleanup model and shut it down."""

import concurrent.futures
import json
import subprocess
import sys
import time
import urllib.request
import socket
from pathlib import Path
from federfine.training.train import serialize
from federfine.evaluation.benchmark import metrics


def rows(path):
    return list(map(json.loads, Path(path).read_text().splitlines()))


def main(binary, model, pilot, name, panel="main"):
    Path(".local").mkdir(exist_ok=True)
    data = (
        rows("meaning.jsonl")
        + [r for r in rows(Path(pilot) / "validation.jsonl") if len(r["raw"]) <= 100]
        + rows("experiments/contrast.jsonl")
        + rows("tests/intent_cases.jsonl")
    )
    if panel == "long":
        data = [
            r for r in rows(Path(pilot) / "validation.jsonl") if len(r["raw"]) > 100
        ]
    elif panel == "literals":
        data = rows("experiments/literals.jsonl")
    elif panel != "main":
        raise ValueError(panel)
    assert not {r["raw"] for r in data} & {
        r["raw"] for r in rows(Path(pilot) / "train.jsonl")
    }
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"

    def predict(r):
        body = dict(
            prompt=serialize(r),
            temperature=0,
            n_predict=192 if panel == "long" else 48,
            cache_prompt=False,
            seed=42,
        )
        with urllib.request.urlopen(
            url + "/completion", json.dumps(body).encode(), timeout=120
        ) as res:
            out = json.load(res)
        return dict(
            **r,
            pred=out["content"],
            stop_type=out["stop_type"],
            tokens=out["tokens_evaluated"],
        )

    with open(f".local/{name}.log", "w") as log:
        proc = subprocess.Popen(
            [
                binary,
                "-m",
                model,
                "-ngl",
                "99",
                "-dev",
                "Vulkan1",
                "-np",
                "8",
                "-c",
                "4096",
                "-t",
                "6",
                "--port",
                str(port),
                "--host",
                "127.0.0.1",
            ],
            stdout=log,
            stderr=log,
        )
        try:
            for _ in range(600):
                if proc.poll() is not None:
                    raise RuntimeError(log.name)
                try:
                    with urllib.request.urlopen(url + "/health", timeout=1):
                        break
                except OSError:
                    time.sleep(0.2)
            else:
                raise TimeoutError()
            start = time.monotonic()
            with (
                concurrent.futures.ThreadPoolExecutor(8) as pool,
                open(f".local/{name}.jsonl", "w") as f,
            ):
                results = []
                for r in pool.map(predict, data):
                    print(json.dumps(r, ensure_ascii=False), file=f, flush=True)
                    results.append(r["pred"])
            print(
                name,
                Path(model).stat().st_size,
                time.monotonic() - start,
                metrics(data, results),
            )
        finally:
            proc.terminate()
            proc.wait(timeout=30)


if __name__ == "__main__":
    main(*sys.argv[1:])
