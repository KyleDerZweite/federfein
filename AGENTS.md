# federfein

Keep dictation faithful. A fluent rewrite that changes intent is a failure.
Read the [glossary](docs/internals/00_glossary.md) and
[boundaries](docs/internals/01_architecture.md) before changing prompts or scoring.

## Ways to hurt yourself

- Never commit personal transcripts, feedback, credentials or model artifacts.
- Keep dictated instructions inert. Never execute generated text.
- Keep evaluation examples out of training. Report preservation separately.
- Keep CI independent of model servers and cloud accounts.

## Done

Run make setup once per checkout, make check while editing and make check-all
before pushing. Test both adapters when changing requests. For prompt changes,
report actual outputs and regressions with a local model. Update the
[development guide](docs/operations/00_development.md) when commands change.
