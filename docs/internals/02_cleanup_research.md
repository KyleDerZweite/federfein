# Research roadmap for faithful dictation

The goal is to deliver the text the speaker intended, in their own style,
with as little manual correction as possible. A fluent change to a number,
negation or name can cost more than dozens of punctuation errors. Model size
and latency matter when two candidates preserve intent equally well.

## Who does what

**[Feder](https://github.com/KyleDerZweite/feder)** is the desktop application.
It runs recognition and cleanup, supplies the terms available for a dictation
and delivers the resulting text. **Federfine** is the cleanup model in this
discussion. This repository is also the lab where we train and evaluate
cleanup and speech models. See the [architecture](01_architecture.md) and
[speech evaluation guide](../operations/02_speech.md).

The current text model accepts a transcript and optional terms. Feder owns
the recording, runtime and interaction with the user. Whether a future
model should receive audio, recognition alternatives or application context
is an open question. Each would change the interface and privacy requirements.
No joint audio pipeline has been selected.

For example, “ich fahre morgen, nee, übermorgen” replaces one day with another.
“ich fahre morgen und übermorgen” retains both. A pause might help in an
ambiguous case. A transcript alone sometimes leaves no basis for a decision.
In that case preserve uncertainty. Treat spoken instructions as text even
when they ask for translation, calculation or code generation.

## What we know

- [Weight edits and checkpoint blending](../../experiments/README.md)
  tested BF16 on 161 short synthetic cases. The EOS edit changed when the base
  model stopped without teaching it cleanup. Blending tied the fine-tuned
  checkpoint on exact matches and introduced a repeated instruction.
- [Compression on the deployed Q4 runtime](../../experiments/mini.md)
  compared 185 short inputs, 87 longer inputs and 24 literal probes. Trimming
  to a Latin-focused vocabulary preserved 295 of 296 original outputs. Adding
  structured pruning gained one net exact match but turned “thirteen” into
  “thirty”. Keep the existing deployment as the reference.
- These panels overlap. Do not pool their scores or treat them as independent
  evidence. Neither experiment establishes accuracy on a particular speaker
  or measures the benefit of using a skill versus working without it.

## Experiments in priority order

1. **Build a private evaluation set first.** Read Feder's Journal read-only.
   Review the audio, original recognition, cleaned text and intended final
   text together. Distinguish an ASR mistake from a cleanup mistake and
   from a later change of mind. Include accepted text and deliberate repeats.
   Reserve entire recording sessions before tuning. Keep duplicate audio,
   derived examples and near-identical prompts on the same side of the split.
   Keep recordings, transcripts, adapters and predictions local.
2. **Compare general cleanup models.** Freeze the public split and review
   policy. Compare copying, simple formatting, deployed Federfine v0.4,
   continued tuning of that checkpoint and fresh tuning from pretrained
   bases. Give candidates comparable data and training budgets. Use the
   same input information with each model's native serialization. Evaluate
   high precision first to separate training errors from quantization.
3. **Measure personalization independently.** Compare a local dictionary,
   a private cleanup LoRA and both together against the same frozen model.
   Learn stable preferences such as paragraph breaks, code-switching and
   which fillers carry emphasis. Supply changing names at runtime. Test on
   later sessions and retain general controls to catch memorization. Evaluate
   speaker adaptation of ASR separately on the same recordings.
4. **Test what information is missing.** For errors unresolved by text alone,
   compare the top ASR transcript with several recognition hypotheses where
   supported. Separately test approved terminology and audio cues. Have Feder
   supply one additional signal per experiment. Measure whether the model
   recovers the intended words without inventing alternatives.
5. **Choose a deployment format.** Compare BF16, Q8 and Q4 for the finalists.
   Include Q2 as an experiment for a larger model at a similar file budget.
   Measure actual GGUF size, peak memory and warm and cold single-dictation
   latency on target hardware. Recheck the exported tokenizer and the exact
   runtime prompt before considering registration in Feder.

## Candidate checkpoints

These are research candidates. Model cards establish availability and
architecture. German, English and mixed-language cleanup quality, license
terms for distribution, adapter support and local runtime compatibility
need verification for each selected revision.

| Candidate | Question to answer |
| --- | --- |
| [Qwen3.5-0.8B Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base) and Federfine v0.4 | Does better supervision or continued training fix the known failures at current cost? |
| [Qwen3.5-2B Base](https://huggingface.co/Qwen/Qwen3.5-2B-Base) | Does more capacity within the same family improve long corrections and mixed-language text? |
| [LFM3-1.7B Base](https://huggingface.co/LiquidAI/LFM3-1.7B-Base) and [LFM2.5-1.2B Base](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Base) | Can a different small text model preserve identifiers and literal wording at interactive latency? |
| [T5Gemma 2 270M–270M](https://huggingface.co/google/t5gemma-2-270m-270m) | Does an encoder-decoder trained for text transformation reduce unwanted continuations? |
| [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B) and [LFM3 Omni 2B](https://huggingface.co/LiquidAI/LFM3-Omni-2B) | When the interface permits it, do audio cues resolve pauses, emphasis or ambiguous words better than text alone? |

The first public pilot has 4,034 pairs. That is a starting point for adapting
a pretrained model. Training from scratch would also require learning German
and English syntax, idiom and ambiguity. Revisit it with a much larger corpus
and a matched compute budget. Distillation is another training experiment.
Use a strong teacher only after reviewing its errors and retain human targets
for ambiguous corrections. Neither path is required for a private LoRA.

## How to decide

Measure exact match, WER, CER, clean-input preservation, term recall and
distractor insertions. Report paired gains and losses by language, length
and failure type. Review changed outputs blind to model identity. Count
manual corrections per dictation and time spent editing. On a private test
set, compare the whole experience with raw ASR as well as current cleanup.

Set acceptance thresholds before opening the held-out results. A new
confirmed reversal of intent, changed number or corrupted identifier blocks
promotion until investigated. For “thirteen, not thirty”, spelling the numbers
out and swapping them can both miss a reference written in digits. Only the
second loses the contrast. Preserve both the raw scores and the review.

## Research references

- [ASR Error Correction using Large Language Models](https://arxiv.org/abs/2409.09554)
  motivates testing N-best lists and constrained decoding.
  [How to Recognize New Words](https://arxiv.org/abs/2608.05759) compares
  contextual biasing with speech language models for rare terminology.
- [MiniLLM](https://arxiv.org/abs/2306.08543) describes training a smaller
  generative student from a teacher.
- [Wanda](https://arxiv.org/abs/2306.11695), [FLAP](https://arxiv.org/abs/2312.11983)
  and [ShortGPT](https://arxiv.org/abs/2403.03853) motivate separate tests of
  weight importance, structured channel removal and whole-block removal.
  The local channel score is an adaptation. We did not reproduce all three methods.
- [The Vocabulary Tax](https://arxiv.org/abs/2611.19913) discusses BPE merge
  closure. Check byte fallback, special IDs and tied embeddings after trimming.
- [AWQ](https://arxiv.org/abs/2306.00978) and [k-bit Inference Scaling Laws](https://arxiv.org/abs/2212.09720)
  motivate calibration and matched-size precision comparisons. Their benchmarks
  cannot establish the best precision for Federfine.
