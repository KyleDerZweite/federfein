setup:
    python3 -m venv .venv
    .venv/bin/python -m pip install ruff==0.14.9
dev:
    python3 federfine.py
test:
    python3 -m unittest
lint:
    .venv/bin/ruff check .
    .venv/bin/ruff format --check .
fmt:
    .venv/bin/ruff format .
build:
    python3 -m compileall -q *.py
check: lint test
check-all: check build dev
clean:
    rm -rf __pycache__ .ruff_cache

setup-voices:
    uv venv --allow-existing --python 3.12 .local/tts
    uv pip install --python .local/tts/bin/python piper-tts==1.3.0
    .local/tts/bin/python -m piper.download_voices --data-dir .local/voices de_DE-thorsten-medium en_US-lessac-medium de_DE-kerstin-low en_US-ryan-medium

generate:
    python3 generate.py

[positional-arguments]
review *args:
    python3 federfine.py --examples .local/review.jsonl "$@"

setup-training:
    uv venv --allow-existing --python 3.12 .local/train
    uv pip install --python .local/train/bin/python torch==2.15.0 --torch-backend cpu
    uv pip install --python .local/train/bin/python transformers==5.27.1 peft==0.22.0

[positional-arguments]
train +args:
    .local/train/bin/python train.py "$@"

corpus:
    python3 corpus.py

[positional-arguments]
batch *args:
    python3 batches.py "$@"

[positional-arguments]
curate *args:
    python3 curate.py "$@"

[positional-arguments]
benchmark *args:
    .local/train/bin/python benchmark.py "$@"

[positional-arguments]
push-reviewed repo file:
    .local/train/bin/python registry.py "$@"

colab-usage:
    colab usage

colab-status:
    colab sessions

[positional-arguments]
colab-stop name:
    colab stop -s "$1"

[positional-arguments]
train-colab source:
    python3 colab_job.py "$1"

[positional-arguments]
train-colab-smoke source=".local/synthetic-pilot.jsonl":
    python3 colab_job.py --smoke "$1"

[positional-arguments]
speech +args:
    .local/train/bin/python speech.py "$@"
