# First general cleanup run

The first L4 run trained a rank-eight LoRA adapter on 3,834 examples from
[the frozen synthetic dataset](https://huggingface.co/datasets/KyleDerErste/federfine-data/tree/3ff5704cee78069bdd97b2b1a4e0bd67660d3a7b).
The [run guide](01_training.md#public-pilot) describes the split and hyperparameters.
The base was [Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/tree/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68)
in native BF16. The longest encoded example used 248 tokens. One epoch
completed in 959 optimizer updates. The adapter was downloaded and loaded
on CPU. It has not been published.

## Synthetic validation

| Metric | Copy | Adapter |
| --- | ---: | ---: |
| Exact targets | 31/200 | 134/200 |
| Clean inputs unchanged | 31/31 | 31/31 |
| Word error rate | 23.98% | 3.10% |
| Character error rate | 5.54% | 1.04% |
| Dictionary recall | 44.44% | 94.44% |
| Distractor insertion rate | 0% | 0% |
| Output/reference character ratio | 1.0040 | 1.0045 |

WER includes punctuation and casing. After lowercasing and extracting words
with the fidelity checker, 181 predictions match the target word sequence.
The other 19 include number formatting, spelling mistakes, substitutions
and incomplete self-corrections. This comparison uses synthetic examples
from familiar domains. It cannot establish reliability on real Feder input.

## Regression cases

The adapter matched 10 of 12 public examples and 18 of 24 meaning checks.
The dictionary mapping from “git hub” to “GitHub” failed. “Please ask like
the teacher about the plan.” was correct on both GPU and CPU.

| Input | Prediction | Issue |
| --- | --- | --- |
| tell her I just just want the file | Tell her I just want the file. | Lost emphasis |
| we can't ship before Friday can we | We can't ship before Friday. | Dropped the question |
| ich kümmere mich morgen nee übermorgen darum | Ich kümmere mich morgen übermorgen darum. | Kept both days |

Keep this adapter as a baseline. Before integrating with Feder, compare the
next candidate on the same split, inspect every lost qualifier and date,
and evaluate a separate local holdout of real dictations. Keep personal
data on the device.

## Operational notes

The original CLI connection dropped after upload. The worker was launched
separately on the same VM and the result archive was retrieved manually.
The checked-in launcher automates detached execution and retries. That
wrapper still needs a fresh end-to-end run. The GPU training and prediction
steps ran on the actual L4. Colab reported 159.67 units before and 159.28
after shutdown. These are account snapshots and billing can lag.
