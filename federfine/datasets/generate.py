"""Generate local review candidates from synthetic speech."""

import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

VOICES = {"de": "de_DE-thorsten-medium", "en": "en_US-lessac-medium"}


def candidate(seed, raw, model):
    if not raw.strip() or not seed["target"].strip():
        raise ValueError("Empty transcript or target")
    return {
        **seed,
        "raw": raw.strip(),
        "voice": seed.get("voice", VOICES[seed["lang"]]),
        "asr": model.name,
    }


def generate(seeds, model, cli, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)
        paths = []
        for i, seed in enumerate(seeds):
            voice = seed.get("voice", VOICES[seed["lang"]])
            wav = folder / f"{i}.wav"
            subprocess.run(
                [
                    ".local/tts/bin/python",
                    "-m",
                    "piper",
                    "-m",
                    f".local/voices/{voice}.onnx",
                    "--length-scale",
                    str(seed.get("length_scale", 1.0)),
                    "-f",
                    str(folder / "speech.wav"),
                ],
                input=seed.get("spoken", seed["target"]),
                text=True,
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-i",
                    str(folder / "speech.wav"),
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    str(wav),
                ],
                check=True,
            )
            paths.append(wav)
        subprocess.run(
            [cli, "-m", model, "-l", "auto", "-otxt", "-nt", *paths], check=True
        )
        rows = [
            candidate(seed, Path(f"{wav}.txt").read_text(encoding="utf-8"), model)
            for seed, wav in zip(seeds, paths, strict=True)
        ]
        result = folder / "review.jsonl"
        result.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        result.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=Path, default=Path("seeds.jsonl"))
    parser.add_argument("--output", type=Path, default=Path(".local/review.jsonl"))
    args = parser.parse_args()
    seeds = [
        json.loads(line) for line in args.seeds.read_text(encoding="utf-8").splitlines()
    ]
    generate(
        seeds,
        Path(os.environ["WHISPER_MODEL"]),
        os.getenv("WHISPER_CLI", "whisper-cli"),
        args.output,
    )
