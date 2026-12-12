# Development

Use Python with venv and GNU Make. Run `make setup` per checkout, then
`make dev` for the copy baseline. Run `make fmt` and `make check-all`
before pushing. The default run needs no GPU, server or credentials.

Use the [model commands](../../README.md#quick-start) for manual comparisons.
Connection refused means the selected server is unavailable on loopback.
Use a local model with thinking disabled and a matching chat template.
An incomplete response stops the run to avoid scoring truncated output.
The first request may include model loading time.

Keep feedback under ignored .local/ and use invented examples in bug reports.
