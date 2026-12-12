# Personal speech recognition

Use Python 3.12, uv, Just and FFmpeg. Run `just setup-training` for the CPU
environment. The first run downloads the public Whisper checkpoint. The default
is openai/whisper-large-v3-turbo. Existing whisper.cpp weights and application
settings are never modified.

## Recordings from any app

Put one reviewed clip per line in .local/clips.jsonl. Paths are relative to
the manifest. Use clips up to 30 seconds. Supply the dominant language for
mixed speech. Preserve repetitions and false starts in verbatim. Put the
desired final wording in target. Use separate utterances for each split.

```jsonl
{"audio":"a.wav","lang":"de","split":"asr","verbatim":"Ähm, das stimmt."}
{"audio":"b.flac","lang":"de","split":"cleanup","verbatim":"Der Build ist, ist fertig.","target":"Der Build ist fertig."}
{"audio":"c.wav","lang":"en","split":"validation","verbatim":"Um, is this ready?","target":"Is this ready?"}
{"audio":"d.wav","lang":"de","split":"test","verbatim":"Bitte nicht löschen.","target":"Bitte nicht löschen."}
```

The [quick start](../../README.md#with-local-recordings) trains a Whisper LoRA
adapter for one pass, then generates cleanup candidates. Inspect each ASR
error before approving the target. An incorrect word that cannot be recovered
from context can teach the second model to invent details.

## Compare the pair

Run both recognizers on the same validation clips. The speech command reports
word error rate against verbatim. The benchmark scores cleanup against target.

```sh
just speech .local/clips.jsonl .local/base.jsonl --split validation
just speech .local/clips.jsonl .local/tuned.jsonl --split validation --adapter .local/asr
just benchmark .local/base.jsonl --adapter .local/adapter
just benchmark .local/tuned.jsonl --adapter .local/adapter
```

Use a fresh output path and `--base openai/whisper-small` to compare another
multilingual Whisper checkpoint. Always load an adapter with its matching base.
Other ASR engines can supply their own raw and target pairs to the benchmark.
Native Parakeet and Qwen-ASR training are outside this first implementation.
Reserve test clips for the final comparison after choosing the pair.
