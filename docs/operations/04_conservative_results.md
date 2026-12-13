# Second cleanup adapter

The [conservative recipe](01_training.md#conservative-second-pilot) kept the
first pilot's 3,834 training slots, 200 validation rows and 959 AdamW updates.
It raised the number of unchanged training pairs from 569 to 1,438 and added
60 targeted examples in place of formatting pairs. Both adapters start from
the same Qwen3.5 base revision.

The second run used an RX 7700S with 8 GB of VRAM, PyTorch 2.14.1 with ROCm
7.2, native BF16 and two microbatches of two per full update. The first run
used an L4. Both adapters were evaluated again on the Radeon with greedy
decoding. Small numerical differences from the [first report](03_pilot_results.md)
are possible. The training hardware and microbatching also changed, so the
comparison cannot isolate the effect of the training mix.

| Synthetic validation | First adapter | Second adapter |
| --- | ---: | ---: |
| Exact targets | 134/200 | 134/200 |
| Clean inputs preserved | 31/31 | 31/31 |
| Word error rate | 3.08% | 3.92% |
| Character error rate | 1.04% | 1.10% |
| Dictionary recall | 94.44% | 94.44% |
| Distractor insertion rate | 0% | 0% |

Both matched 10 of 12 public examples. On the first batched meaning check,
the second adapter matched 11 of 24. All eight prompts in the shortest
batch generated repetitive output until the token limit. A fresh process
evaluated each case separately and then repeated the batched run. Both
adapters produced identical predictions across these repeat runs, matching
18 of 24 with no truncation. The initial failure remains unexplained. No
validation prediction hit the limit.

Keep the first adapter as a baseline. The second did not improve exact
matches or reduce word error. Neither result measures quality on real
speech with human reference corrections. Weights and personal evaluation
artifacts stay local.
