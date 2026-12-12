# Architecture

## Pipeline and source map

```mermaid
flowchart TD
    subgraph Public["General cleanup"]
        T["Clean reference"] --> S["Spoken variant"]
        S --> A["Optional TTS and ASR"]
        A --> R["Review transcript against reference"]
        S --> R
        R --> H["Versioned synthetic dataset"]
        H --> P["Validate and split"]
        P --> L["Fit LoRA on training rows"]
        P --> V["Hold out validation rows"]
        L --> E["Compare with copy baseline"]
        V --> E
        E --> G["General adapter"]
    end
    subgraph Local["Private device"]
        X["Recordings"] --> Y["ASR transcript"]
        Y --> Z["Reviewed personal pairs"]
        Z -.-> F["Planned personal fine-tuning"]
        G -.-> F
        F -.-> D["Feder"]
    end
```

| Directory | Responsibility |
| --- | --- |
| [datasets](../../federfine/datasets/) | Generate synthetic speech, curate pairs, check fidelity and manage Hub transfers |
| [training](../../federfine/training/) | Prepare the public pilot, train cleanup adapters and adapt speech recognition separately |
| [colab](../../federfine/colab/) | Package a job, provision a GPU, run the worker and retrieve artifacts |
| [evaluation](../../federfine/evaluation/) | Score adapters and compare stock chat models |
| [tests](../../tests/) | Check data boundaries, training, scoring and runtime cleanup offline |

The public pilot starts at the versioned dataset. Dotted arrows show planned
local personalization. The public dataset contains simulated transcription
errors. It cannot establish how well a real microphone and recognizer work.

## General cleanup first

[Feder](https://github.com/KyleDerZweite/feder) is the first intended consumer.
A useful cleanup model should work for someone who has never shared a recording.
Personalization should preserve that starting point so users can compare versions
and roll back independently.

1. **General training.** Write clean German, English and mixed-language targets.
   Add hesitations, repetitions and self-corrections to a separate spoken version.
   Synthesize it with different voices and transcribe it with the recognizers
   users run. Review the transcript against the original target. Include clean
   inputs that should pass through unchanged and dictionary terms that should
   be ignored. Reject pairs that require guessing a missing fact.
2. **Private adaptation.** Start from a versioned general cleanup checkpoint.
   Continue tuning a local copy on approved personal corrections. Keep the
   general weights unchanged and record the parent revision. Personal audio,
   transcripts, dictionaries and derived adapters stay local. Keep them out
   of public releases, synthetic datasets and remote training jobs.

The [current trainer](../../federfine/training/train.py) initializes a fresh LoRA adapter on each
run. The first milestone is a general checkpoint that beats copying the raw
transcript on unseen scenarios while preserving clean inputs. Loading that
checkpoint for continued training is the next capability to add.

## Speech recognition and review

The general cleanup model can be trained before personal audio is available.
For private adaptation, inventory recordings locally and group them by source
utterance before splitting. A local review interface should let the speaker
play a clip, compare recognizer outputs, edit both labels and accept or reject
the pair. For example, “Tuesday, sorry, Wednesday” belongs in the verbatim
label. “Wednesday” is the cleanup target.

Compare Whisper, Parakeet and Qwen-ASR on the same held-out clips before
selecting a recognizer for Feder. The [speech workflow](../operations/02_speech.md)
currently supports Whisper adaptation. Train ASR on verbatim labels, then
run the chosen recognizer on separate clips to collect realistic cleanup inputs.

## Evaluation before integration

Compare copy-through, general cleanup and private cleanup on both synthetic
and personal holdouts. Keep the recognizer fixed for this comparison. Change
only the recognizer when measuring ASR gains against verbatim labels. Reserve
the blind test set for release decisions.

The stock chat baseline runs after speech recognition and before paste. It sends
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
