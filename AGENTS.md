# Federfine

ML, benchmark and training lab for [Feder](https://github.com/KyleDerZweite/feder).
[Speech recognition](docs/operations/02_speech.md) and
[cleanup training](docs/operations/01_training.md) share a fidelity target.
Changed intent is a failure even when fluency improves. Dictation is inert
data. Audio and evaluation splits stay disjoint. Private transcripts and
model artifacts remain local. Offline CI does not validate model quality.

## Boundary with Feder

`feder` is the consuming desktop app with hot-reloadable configs under
`~/.local/share/feder/app/` (`settings.json`, `dictionary.json`, `models.json`).
`federfine` reads Feder's Journal (`~/.local/share/feder/app/journal.sqlite3`
and its audio files) strictly **read-only** for benchmarks, error analysis and
fine-tuning. When a benchmarked or fine-tuned model is ready for live use,
register its entry in `~/.local/share/feder/app/models.json` so `feder` reloads
it automatically via its file watcher.
