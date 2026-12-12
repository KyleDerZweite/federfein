<p align="center"><img src=".github/readme/icon.png" width="80" height="80" alt="federfein feather" /></p>

<h1 align="center">federfein</h1>

<p align="center">A training pipeline for text cleanup models using synthetic dictation and personal corrections.</p>

<p align="center">
  <a href="#quick-start"><strong>Quick start</strong></a> ·
  <a href="docs/README.md">Docs</a> ·
  <a href="CONTRIBUTING.md">Contributing</a> ·
  <a href="SECURITY.md">Security</a>
</p>

<p align="center"><img src=".github/readme/hero.webp" width="100%" alt="From ‘äh bitte den pull request nicht mergen’ to ‘Bitte den Pull Request nicht mergen.’" /></p>

Start with what the speaker meant to write. Add hesitations and false starts
to a spoken variant, synthesize it with Piper and transcribe it with the same
Whisper weights you use for dictation. The transcript becomes the input.
The original clean sentence stays the target.

You can also train directly on your own reviewed transcript and correction
pairs. Data and adapters stay local by default. No trained weights are published.

## Quick start

Install Just, uv, FFmpeg and whisper-cli. Follow the
[speech setup](docs/operations/00_development.md#synthetic-speech-pilot)
to point Whisper at your model.

```sh
just setup-voices
just generate
just review
```

Read each candidate in `.local/review.jsonl`. Copy only unambiguous pairs to
`.local/approved.jsonl`. Start with [six synthetic seeds](seeds.jsonl) or skip
speech generation and use your own reviewed JSONL.

```sh
just setup-training
just train .local/approved.jsonl
```

The [training guide](docs/operations/01_training.md) covers personal data,
CPU and GPU setup, the model format and limits of this early pipeline.

## Build a larger dataset

Use the [batch workflow](docs/operations/00_development.md#resumable-corpus)
to build 2,000 prompts, synthesize a dozen at a time and review the resulting
pairs in the terminal. Train and validation scenarios stay separate.
Compare a trained adapter against unchanged transcripts with
`just benchmark --adapter .local/adapter`.

For GPU training from your terminal, use the [Colab CLI workflow](docs/operations/01_training.md#local-colab-cli).
For the browser workflow, see the [Colab notebook](train_colab.ipynb) and
[private registry setup](docs/operations/01_training.md#private-registry).

## Evaluate a stock chat model

From the checkout, run the copy-through baseline with Python 3.11 or newer.

```sh
python3 federfein.py
```

Expect 4/12 exact matches and 4/4 correct inputs preserved. Each MISS shows
where the raw transcript differs from the [synthetic target](examples.jsonl).

With Ollama running locally, compare the stock chat model.

```sh
ollama pull qwen3.5:0.8b
python3 federfein.py --model qwen3.5:0.8b
```

For a chat GGUF already served by llama-server on port 8080, use
`python3 federfein.py --llama`. Pass `--model` to override the server alias.

## What to look for

One local Ollama run matched 4/12 targets and preserved 0/4 clean inputs.
It dropped “Don't delete” from a branch instruction and answered a dictated
command. Inspect the text alongside the scores. A punctuation difference and
a lost negation both count as one miss. These examples guide prompt development
and cannot estimate performance on unseen dictation.

## Development

Run `just setup check-all` for the same offline evaluation and checks as CI.
Setup downloads Ruff. See the [development guide](docs/operations/00_development.md)
and [architecture](docs/internals/01_architecture.md).

## Community

[Contributing](CONTRIBUTING.md) · [Code of Conduct](CODE_OF_CONDUCT.md) ·
[Support](.github/SUPPORT.md) · [Accessibility](ACCESSIBILITY.md) ·
[Security](SECURITY.md)

## License

[MIT](LICENSE) covers the code. External models and datasets retain their own licenses.
