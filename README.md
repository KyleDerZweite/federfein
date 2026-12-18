<p align="center"><img src=".github/readme/icon.png" width="80" height="80" alt="federfine feather" /></p>

<h1 align="center">federfine</h1>

<p align="center">Fine-tune speech recognition and text cleanup together with your own recordings and synthetic speech.</p>

<p align="center">
  <a href="#quick-start"><strong>Quick start</strong></a> ·
  <a href="https://github.com/KyleDerZweite/feder"><strong>Feder</strong></a> ·
  <a href="https://huggingface.co/datasets/KyleDerErste/federfine-data"><strong>HF Dataset</strong></a> ·
  <a href="https://huggingface.co/KyleDerErste/federfine-0.8b-lora"><strong>HF Model</strong></a> ·
  <a href="docs/README.md">Docs</a> ·
  <a href="CONTRIBUTING.md">Contributing</a> ·
  <a href="SECURITY.md">Security</a>
</p>

<p align="center"><img src=".github/readme/hero.webp" width="100%" alt="A turquoise waveform passes through a feather and becomes lines of text." /></p>

**federfine** is an open-source (MIT) Python 3.11+ fine-tuning, evaluation, and
benchmarking lab for speech recognition (Whisper) and dictation text cleanup
(`Qwen3.5-0.8B` LoRA and full fine-tuning), built for local and Google Colab
workflows alongside the [Feder](https://github.com/KyleDerZweite/feder) desktop
dictation app.
`federfine` reads Feder's Journal (`~/.local/share/feder/app/journal.sqlite3` and
audio files) strictly **read-only** for evaluation, error analysis, and fine-tuning.
When a model wins an evaluation, its declarative entry is written to
`~/.local/share/feder/app/models.json`, which Feder hot-reloads alongside
`settings.json` and `dictionary.json`.

Our [training strategy](docs/internals/01_architecture.md#general-cleanup-first)
starts with a general cleanup model trained on synthetic dictation. A private
second pass will adapt it to your vocabulary and the mistakes your recognizer
makes. You can also fine-tune Whisper separately on verbatim transcripts.

## Quick start

### Train on the reviewed dataset

Start with the [4,034 synthetic pairs](https://huggingface.co/datasets/KyleDerErste/federfine-data/tree/3ff5704cee78069bdd97b2b1a4e0bd67660d3a7b).
Install Just and uv, then run these commands from the repository root.

```sh
just setup-training
just pilot
```

This checks the dataset and tokenizer locally. To spend compute units on an
L4, [set up the Colab CLI](docs/operations/01_training.md#local-colab-cli)
and run `just pilot-colab`. See the [run guide](docs/operations/01_training.md#public-pilot)
for outputs and the [first L4 results](docs/operations/03_pilot_results.md) for measured scores and limitations.

```mermaid
flowchart LR
    A["4,034 synthetic pairs"] --> B["3,834 training pairs"]
    A --> C["200 validation pairs"]
    B --> D["Qwen3.5 0.8B + LoRA"]
    B --> H["v4 full text fine-tuning"]
    H --> E["Compare predictions with copying"]
    D --> E
    C --> E
    F["24 meaning checks"] --> E
    E --> G["Review predictions locally"]
```

[Open the v4 training notebook in Colab](https://colab.research.google.com/github/KyleDerZweite/federfine/blob/main/notebooks/train_v4.ipynb) to train on an L4 or A100 and save directly to Google Drive.

For a standalone checkpoint, use the [v4 full training recipe](docs/operations/01_training.md#full-text-fine-tuning-v4).
`just pilot-v4-colab` requests a billable L4. Use `just pilot-v4-colab A100`
to request an A100 instead. Both train on the balanced v3 split.

See the [pipeline and source map](docs/internals/01_architecture.md#pipeline-and-source-map)
for the optional speech path and the private adaptation plan.

### With synthetic speech

Install Just, uv, FFmpeg and whisper-cli. Follow the
[speech setup](docs/operations/00_development.md#synthetic-speech-pilot)
to point Whisper at your model.

```sh
just setup-voices
just generate
just review
```

Read each candidate in `.local/review.jsonl`. Copy only unambiguous pairs to
`.local/approved.jsonl`. Start with the [synthetic seeds](seeds.jsonl) or use
your own reviewed synthetic pairs. Keep ambiguous words such as “like” and
resolve only explicit self-corrections. Reserve the [24 meaning checks](meaning.jsonl)
for evaluation with `just benchmark meaning.jsonl`.

```sh
just setup-training
just train .local/approved.jsonl
```

### With local recordings

[Prepare a recording manifest](docs/operations/02_speech.md) from any dictation
app. Keep audio and reviewed labels in .local/. The following commands create
separate adapters and leave your installed recognizer untouched.

```sh
just setup-training
just speech .local/clips.jsonl .local/asr
just speech .local/clips.jsonl .local/candidates.jsonl --split cleanup --adapter .local/asr
```

Review the candidates. Save the pairs you approve in .local/personal.jsonl
and run `just train .local/personal.jsonl --output .local/personal-baseline`.
This creates a fresh adapter from the base model. Continuing from a general
adapter is planned. Keep personal pairs separate from synthetic training data.
No personal data is uploaded by these commands.

The [training guide](docs/operations/01_training.md) covers personal data,
CPU and GPU setup, the model format and limits of this early pipeline.

## Build a larger dataset

Use the [batch workflow](docs/operations/00_development.md#resumable-corpus)
to build 2,000 prompts, synthesize a dozen at a time and review the resulting
pairs in the terminal. Train and validation scenarios stay separate.
Compare a trained adapter against unchanged transcripts with
`just benchmark --adapter .local/adapter`.

For GPU training from your terminal, use the [Colab CLI workflow](docs/operations/01_training.md#local-colab-cli).
For the browser workflow, see the [Colab notebook](notebooks/train_colab.ipynb) and
[private registry setup](docs/operations/01_training.md#private-registry).

## Evaluate a stock chat model

From the checkout, run the copy-through baseline with Python 3.11 or newer.

```sh
python3 -m federfine.evaluation.chat
```

Expect 4/12 exact matches and 4/4 correct inputs preserved. Each MISS shows
where the raw transcript differs from the [synthetic target](examples.jsonl).

With Ollama running locally, compare the stock chat model.

```sh
ollama pull qwen3.5:0.8b
python3 -m federfine.evaluation.chat --model qwen3.5:0.8b
```

For a chat GGUF already served by llama-server on port 8080, use
`python3 -m federfine.evaluation.chat --llama`. Pass `--model` to override the server alias.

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
