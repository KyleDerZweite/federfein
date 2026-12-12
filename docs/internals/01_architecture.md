# Architecture

Whisper learns verbatim transcripts. The cleanup model learns from ASR errors on separate recordings. Keep test audio out of both training stages.

Synthetic speech and personal corrections converge at reviewed text pairs.
Keep generation, review and [training](../operations/01_training.md) separate so model predictions never become labels automatically.

The evaluator starts after speech recognition and ends before paste. It sends
one synthetic example per request to a local chat server. The reference stays
outside the prompt. A trusted dictionary supplies spelling hints. Feder's
contextual keep rules should remain authoritative in any future integration.

## Criteria for a training run

Keep reviewed feedback private and opt-in. Split by source utterance before
generating variants. Reserve unseen speakers and topics for a blind test.
Include clean examples, code switching, deliberate repetition, conflicting
dictionary contexts, version strings, negations and dictated commands.

Compare the stock chat model with a text-only adapter trained from
[Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base).
Use the same serialization at training and inference and compute loss only
on the target completion. Measure peak memory and tokens per second on a
short pilot before budgeting a full run. Record dataset and model revisions,
prompt, seed and tokenizer alongside each private checkpoint.

Compare the merged checkpoint against each GGUF on the same held-out set.
Review changed names, numbers, commands and polarity separately. Measure
warm p50 and p95 latency on the target machine. Keep raw text available for
recovery. Block automatic paste while critical meaning changes remain.
