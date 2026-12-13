# Balanced cleanup adapter

The [third pilot](01_training.md#balanced-third-pilot) trained a fresh LoRA
adapter on the same base revision as the first two runs. An RX 7700S ran
959 BF16 updates on 3,834 synthetic examples. The batch of four was split
into microbatches of two. The validation split was byte-identical across
runs. The table uses Radeon evaluations, including the saved v1 and v2
predictions from the [previous comparison](04_conservative_results.md).

| Synthetic evaluation | v1 | v2 | v3 |
| --- | ---: | ---: | ---: |
| Exact validation targets | 134/200 | 134/200 | 141/200 |
| Clean inputs preserved | 31/31 | 31/31 | 31/31 |
| Word error rate | 3.08% | 3.92% | 2.93% |
| Character error rate | 1.04% | 1.10% | 0.88% |
| Dictionary recall | 94.44% | 94.44% | 94.44% |
| Distractor insertion rate | 0% | 0% | 0% |
| Public examples | 10/12 | 10/12 | 9/12 |
| Meaning checks, individual decoding | 18/24 | 18/24 | 18/24 |
| New explicit corrections | 8/12 | 9/12 | 9/12 |
| New preservation controls | 10/12 | 10/12 | 10/12 |

V3 retained every exact validation match from v2 and gained seven. Against
v1 it gained ten and lost three. The public example regression was a hyphen
in “Pull-Request”. The v3 meaning outputs matched across individual and
batched decoding.

All three models were evaluated on the [new paired cases](../../tests/intent_cases.jsonl)
after training. All preserved the normalized word sequences of all twelve
controls. V2 and v3 produced identical outputs on these pairs. Both retained
two conflicting days in “morgen nee übermorgen”. V3 is the strongest
candidate on this validation split, but explicit corrections still need
review. This small, repeatedly used split cannot establish generalization
to new speakers or domains.
