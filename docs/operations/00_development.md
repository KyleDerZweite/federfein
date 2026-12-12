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

Setup downloads Piper plus Thorsten and Lessac voices under .local/.
Generation reads seeds.jsonl, synthesizes the spoken variant (or the clean
target), resamples to 16 kHz mono and runs automatic language detection.
For another small batch use `python3 generate.py --seeds path/to/batch.jsonl`.
Each successful run replaces .local/review.jsonl and removes temporary audio.
Save reviewed results elsewhere before running another batch.

Compare raw and target before accepting any pair. Reject lost facts, ambiguous
names and reversals that cannot be recovered from the transcript and dictionary.
Keep correct raw transcripts as identity cases. Review runs cleanup separately
and never rewrites labels. Group all variants of a source into one split.
These six examples exercise the pipeline and are unsuitable for blind scoring.
