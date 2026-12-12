setup:
    python3 -m venv .venv
    .venv/bin/python -m pip install ruff==0.14.9
dev:
    python3 federfein.py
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
    .local/tts/bin/python -m piper.download_voices --data-dir .local/voices de_DE-thorsten-medium en_US-lessac-medium

generate:
    python3 generate.py

[positional-arguments]
review *args:
    python3 federfein.py --examples .local/review.jsonl "$@"

setup-training:
    uv venv --allow-existing --python 3.12 .local/train
    uv pip install --python .local/train/bin/python torch==2.15.0 --torch-backend cpu
    uv pip install --python .local/train/bin/python transformers==5.27.1 peft==0.22.0

[positional-arguments]
train +args:
    .local/train/bin/python train.py "$@"
