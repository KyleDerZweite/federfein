# Development

Use Python with venv and Just. Run `just setup` per checkout, then
`just dev` for the copy baseline. Run `just fmt` and `just check-all`
before pushing. The default run needs no GPU, server or credentials.

Use the [model commands](../../README.md#quick-start) for manual comparisons.
Connection refused means the selected server is unavailable on loopback.
Use a local model with thinking disabled and a matching chat template.
An incomplete response stops the run to avoid scoring truncated output.
The first request may include model loading time.

Keep feedback under ignored .local/ and use invented examples in bug reports.

## Public training workflow

Use `just pilot` for local verification and `just pilot-colab` for a paid GPU
run after training setup. See the [training guide](01_training.md#public-pilot).
Use `just pilot-v2` and `just pilot-v2-colab` for the [conservative recipe](01_training.md#conservative-second-pilot).
Run modules from the checkout root with `python -m federfine.<area>.<module>`.
Tests live under `tests/` and run with `just test`.

## Synthetic speech pilot

Install uv, Python 3.12, FFmpeg and a working whisper-cli. Set WHISPER_MODEL
to a multilingual whisper.cpp weights file. WHISPER_CLI defaults to whisper-cli
on PATH. For a local shared build expose its libraries to the dynamic loader.

```sh
export WHISPER_MODEL=/path/to/ggml-large-v3-turbo-q8_0.bin
export WHISPER_CLI=/path/to/whisper-cli
just setup-voices
just generate
just review
just review --model qwen3.5:0.8b
```

Setup downloads Piper plus Thorsten, Kerstin, Lessac and Ryan voices under .local/.
Generation reads seeds.jsonl, synthesizes the spoken variant (or the clean
target), resamples to 16 kHz mono and runs automatic language detection.
For another small batch use `python3 -m federfine.datasets.generate --seeds path/to/batch.jsonl`.
Each successful run replaces .local/review.jsonl and removes temporary audio.
Save reviewed results elsewhere before running another batch.

Compare raw and target before accepting any pair. Reject lost facts, ambiguous
names and reversals that cannot be recovered from the transcript and dictionary.
Keep correct raw transcripts as identity cases. Review runs cleanup separately
and never rewrites labels. Group all variants of a source into one split.
These six examples exercise the pipeline and are unsuitable for blind scoring.

## Resumable corpus

After the speech setup above, run these commands from the checkout.

```sh
just corpus
just batch
```

The first command expands 20 authored scenarios into 2,000 clean prompts
under .local/. Names and days vary within a scenario. Four voices, three
speaking rates, repetitions, false starts and dictionary distractors vary
the spoken input. Entire scenarios are reserved for validation (300 prompts).
These are controlled variations of a small number of templates. Use separate,
freely written dictations for a blind benchmark.

Each batch transcribes up to 12 items. Use `just batch --limit 3` for three
more batches. Reruns skip completed files. The directory key depends on the
seeds, model path and batch size. Use a new model path when replacing weights.
Only run one writer per directory.

Run `just curate DIRECTORY` with the printed batch directory. Accept, edit
the target, reject, skip or quit. Decisions persist immediately. On exit,
the tool rebuilds train.jsonl and validation.jsonl from the decisions.
Keep manual corrections in a separate file. Validation can be empty until
the corresponding examples have been reviewed. Do not copy generated
transcripts into the public repository.

Use `just pilot-v3` for the [balanced training mix](01_training.md#balanced-third-pilot).

For the full text checkpoint, run `just pilot-v4-colab` (L4) or
`just pilot-v4-colab A100`. Each command requests one billable runtime.
Check `colab sessions` before switching GPUs after an allocation timeout.
Use `python -m federfine.evaluation.benchmark meaning.jsonl --checkpoint PATH`
in the training environment to evaluate a downloaded checkpoint directory.
