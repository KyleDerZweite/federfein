<p align="center"><img src=".github/readme/icon.png" width="80" height="80" alt="federfein feather" /></p>

<h1 align="center">federfein</h1>

<p align="center">Test local dictation cleanup in German, English and mixed technical speech.</p>

<p align="center">
  <a href="#quick-start"><strong>Quick start</strong></a> ·
  <a href="docs/README.md">Docs</a> ·
  <a href="CONTRIBUTING.md">Contributing</a> ·
  <a href="SECURITY.md">Security</a>
</p>

<p align="center"><img src=".github/readme/hero.webp" width="100%" alt="From ‘äh bitte den pull request nicht mergen’ to ‘Bitte den Pull Request nicht mergen.’" /></p>

A missing “nicht” can reverse a decision. Before a cleanup model gets anywhere
near the clipboard, it needs to show what it changes and what it leaves alone.

This is an experimental evaluation tool. No trained federfein weights are available yet.

## Quick start

From the checkout, run the copy-through baseline with Python 3.11 or newer.

```sh
python3 federfein.py
```

Expect 4/12 exact matches and 4/4 correct inputs preserved. Each MISS shows
where the raw transcript differs from the [synthetic target](examples.jsonl).

With Ollama running locally, compare the stock chat model.

```sh
ollama pull qwen3.5:0.8b
python3 federfein.py --model qwen3.5:0.8b
```

For a chat GGUF already served by llama-server on port 8080, use
`python3 federfein.py --llama`. Pass `--model` to override the server alias.

## What to look for

One local Ollama run matched 4/12 targets and preserved 0/4 clean inputs.
It dropped “Don't delete” from a branch instruction and answered a dictated
command. Inspect the text alongside the scores. A punctuation difference and
a lost negation both count as one miss. These examples guide prompt development
and cannot estimate performance on unseen dictation.

## Development

Run `make setup check-all` for the same offline evaluation and checks as CI.
Setup downloads Ruff. See the [development guide](docs/operations/00_development.md)
and [architecture](docs/internals/01_architecture.md).

## Community

[Contributing](CONTRIBUTING.md) · [Code of Conduct](CODE_OF_CONDUCT.md) ·
[Support](.github/SUPPORT.md) · [Accessibility](ACCESSIBILITY.md) ·
[Security](SECURITY.md)

## License

[MIT](LICENSE) covers the code. External models and datasets retain their own licenses.
