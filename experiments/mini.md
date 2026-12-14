# Training-free Federfine compression

## Reproduce

Use the [v0.4.0 checkpoint and balanced split](README.md), Python with numpy,
tokenizers and gguf-py from llama.cpp b11960 (8642541b2). Put the matching
llama.cpp binaries on PATH. The eval runner uses the RX 7700S at Vulkan1.
Start in the repo root, set PILOT to the balanced pilot directory, TOKENIZER
to the checkpoint tokenizer.json, and BF16 and Q4 to the b11960 GGUF exports.
The installed Q4_K_M SHA-256 was
6e5a0a49bfc6fc8db422d611630ea8858648ac7b479002c8c2801a1d713e0e04.
Use a fresh ignored .local directory for generated files.

```bash
set -e
mkdir -p .local
python - "$PILOT/train.jsonl" <<'PY'
import json, sys
from pathlib import Path
from federfine.training.train import serialize
rows = list(map(json.loads, Path(sys.argv[1]).read_text().splitlines()))
Path(".local/cal.txt").write_text("".join(serialize(r) + r["target"] + "\n" for r in rows[:300]))
PY
llama-imatrix -m "$BF16" -f .local/cal.txt -o .local/imp.gguf -c 256 --chunks 32 -ngl 99 -dev Vulkan1 -t 6
python -m experiments.trim_vocab "$Q4" .local/mini.gguf "$TOKENIZER" "$PILOT/train.jsonl" 32768
python -m experiments.trim_vocab "$BF16" .local/compact.gguf "$TOKENIZER" "$PILOT/train.jsonl" 32768
for kind in Q4_K_M Q3_K_M; do
  llama-quantize --imatrix .local/imp.gguf .local/compact.gguf ".local/$kind.gguf" "$kind" 6
done
for mode in dim prune random; do
  python -m experiments.prune_ffn .local/compact.gguf .local/imp.gguf ".local/$mode-bf.gguf" 3072 "$mode"
  llama-quantize ".local/$mode-bf.gguf" ".local/$mode.gguf" Q4_K_M 6
done
python -m experiments.mini_eval llama-server "$Q4" "$PILOT" installed
for model in mini Q4_K_M Q3_K_M dim prune; do
  python -m experiments.mini_eval llama-server ".local/$model.gguf" "$PILOT" "$model"
done
python -m experiments.mini_eval llama-server .local/random.gguf "$PILOT" random-ffn
python -m experiments.trim_vocab "$Q4" .local/latin.gguf "$TOKENIZER" "$PILOT/train.jsonl" 256 latin
python -m experiments.mini_eval llama-server .local/latin.gguf "$PILOT" latin
```

Append the optional argument `literals` or `long` after a distinct output name
to run the 24 math/code probes or the other 87 validation rows. The primary
panel combines the 161 short cases from the first experiment and the 24 paired
intent cases. All use greedy raw completion, no chat template, eight concurrent
requests and 48 generated tokens maximum (192 for long). Elapsed batch time
does not measure single-dictation latency. These are exploratory synthetic
comparisons using familiar validation data. No personal text was used.

## Method

The vocabulary keeps the first 32,768 IDs, special tokens, training tokens and
their BPE ancestors. The tied embedding is sliced once and EOS/padding IDs
are remapped. The original tokenizer must not be used with the resulting
GGUF. Byte fallback preserves representability, not the original segmentation.
See [The Vocabulary Tax](https://arxiv.org/abs/2611.19913).

The importance matrix comes from 32 chunks of 256 training tokens. It covers
186 entries, including the 24 FFN down projections. llama.cpp reported no
importance weights for the embedding and incomplete predecessor statistics
for some attention tensors. Quantization uses llama.cpp's own implementation,
distinct from [AWQ](https://arxiv.org/abs/2306.00978).

Inspired by [Wanda](https://arxiv.org/abs/2306.11695), rank channel j per layer
by the sum of squared activations times the squared L2 norm of column j of
the down projection. This estimates individual contribution energy and ignores
cross-channel interactions. Dimming halves that column for the lowest 512
channels per layer. Pruning physically removes the same columns and matching
gate/up rows. The random control removes 512 channels per layer with seed 42.
All three use standard Q4_K_M after the edit, compared with vocabulary-only
Q4_K_M. The calibrated quantizations are separate interventions.

## Short panel results

| GGUF | MB (decimal) | Exact / 185 | WER | Clean / 24 |
| --- | ---: | ---: | ---: | ---: |
| Installed Q4_K_M | 529.3 | 156 | 2.97% | 23 |
| Trim vocabulary only | 345.6 | 155 | 2.97% | 23 |
| Trim and recalibrate Q4_K_M | 345.6 | 157 | 2.21% | 23 |
| Trim and recalibrate Q3_K_M | 282.5 | 151 | 3.03% | 23 |
| Trim and halve weak channels | 345.6 | 157 | 2.62% | 24 |
| Trim and remove weak channels | 322.7 | 161 | 2.15% | 24 |
| Trim and remove random channels | 322.7 | 148 | 2.97% | 23 |

The bottom 14.29% of channels accounted for a mean 4.13% of individual
contribution energy across layers, versus 13.63% for the random sample.
The selected GGUF has 502,272,832 parameters, down from 752,393,024.
Its SHA-256 is bfc4ded8e08af0d306a9d522e2ea15339f9518a46e962d59d7f2660312cdd6f7.
The observed batch times were 30.82 seconds installed and 25.25 seconds
pruned. This is one run per model. The short panel was used for selection.

The pruned candidate fixed GitLab and the repeated translation instruction.
It changed “Saftig” to “Saffig” and retained conflicting days in “morgen nee
warte ich meine übermorgen”. It also produced “Invite Bo wait I mean Bo.”
for “invite Jo wait I mean Bo”. Exact-match gains alone are insufficient
for deployment.

## Follow-up panels and conservative vocabulary

For the Latin variant retain all byte tokens, training pieces, special tokens
and ancestors, plus decoded pieces containing only ASCII, Latin characters,
numbers, symbols, punctuation and separators. This keeps 144,162 entries.
The Q4 weights outside the embedding are unchanged. The combined variant
uses this vocabulary and the same pruned FFNs as the 322.7 MB candidate.

```bash
python -m experiments.swap_ffn .local/latin.gguf .local/prune.gguf .local/combined.gguf
python -m experiments.mini_eval llama-server .local/combined.gguf "$PILOT" combined
for name in installed mini dim prune latin combined; do
  model=".local/$name.gguf"
  if [ "$name" = installed ]; then model="$Q4"; fi
  python -m experiments.mini_eval llama-server "$model" "$PILOT" "$name-long" long
  python -m experiments.mini_eval llama-server "$model" "$PILOT" "$name-lit" literals
done
python -m experiments.score_mini mini dim prune latin combined
```

| Model | Short / 185 | Long / 87 | Literals / 24 | Total / 296 | Wins / losses vs installed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Installed | 156 | 55 | 17 | 228 | 0 / 0 |
| Compact vocabulary | 155 | 51 | 17 | 223 | 1 / 6 |
| Compact, dimmed | 157 | 50 | 18 | 225 | 6 / 9 |
| Compact, pruned | 161 | 47 | 17 | 225 | 9 / 12 |
| Latin vocabulary | 156 | 55 | 16 | 227 | 0 / 1 |
| Latin, pruned | 162 | 51 | 16 | 229 | 8 / 7 |

The Latin-only file (436,047,136 bytes) reproduced 295/296 strings exactly
relative to the installed model. It added a period after “Café naïve 東京 🚲”.
The combined model (413,191,456 bytes) had 2.79% WER versus 2.90% installed,
but changed “thirteen” to “thirty” in a contrast between those numbers.
Both fail literal exact match because the reference uses digits. Only one
preserves the contrast. The combined model also shortened useStatePanelState
to useStateState. The compact pruned model changed Luzern to Lüchern.
These are material regressions. None of the edited models was activated.

The unpruned compact model preserved Luzern and useStatePanelState. Reducing
the vocabulary alone lost four exact long matches. Removing channels lost
four more at each vocabulary size. On the literal panel, even the installed
model capitalized git and changed foo_bar to Foo-Bar. A future benchmark
should require exact identifiers, number contrasts and negation independently
of formatting. Test the actual app on new reviewed audio before release.
