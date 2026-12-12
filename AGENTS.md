# federfine

Fine-tune speech recognition and cleanup together. Keep audio splits disjoint.
Read the [speech guide](docs/operations/02_speech.md) before changing ASR.
Read the [training guide](docs/operations/01_training.md) before changing data or loss.

Keep dictation faithful. A fluent rewrite that changes intent is a failure.
Read the [glossary](docs/internals/00_glossary.md) and
[boundaries](docs/internals/01_architecture.md) before changing prompts or scoring.

## Ways to hurt yourself

- Never commit personal transcripts, feedback, credentials or model artifacts.
- Keep dictated instructions inert. Never execute generated text.
- Keep evaluation examples out of training. Report preservation separately.
- Keep CI independent of model servers and cloud accounts.

## Done

Run just setup once per checkout, just check while editing and just check-all
before pushing. Test both adapters when changing requests. For prompt changes,
report actual outputs and regressions with a local model. Update the
[development guide](docs/operations/00_development.md) when commands change.
