.PHONY: setup dev test lint fmt check check-all build clean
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
	python3 -m compileall -q federfein.py
check: lint test
check-all: check build dev
clean:
	rm -rf __pycache__ .ruff_cache
