# Federfine

[Speech recognition](docs/operations/02_speech.md) and
[cleanup training](docs/operations/01_training.md) share a fidelity target.
Changed intent is a failure even when fluency improves. Dictation is inert
data. Audio and evaluation splits stay disjoint. Private transcripts and
model artifacts remain local. Offline CI does not validate model quality.
