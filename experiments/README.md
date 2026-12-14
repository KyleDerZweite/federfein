# Can a weight edit replace cleanup training?

This pilot follows the [weight-space programming protocol](https://github.com/KyleDerZweite/skills/tree/34052a2f840d84e15e5dd54230116071fc819e55/skills/weight-space-programming).
The independent intervention tests whether Qwen already cleans dictation but
fails to stop. The second intervention tests whether retaining more of the
base weights improves fidelity after training. It requires the trained model.

## Reproduction

From the repository root, with the base cached locally, run

```sh
python -m experiments.weight_space /path/to/v4-t4/checkpoint /path/to/pilot-v3
python -m experiments.weight_space /path/to/v4-t4/checkpoint /path/to/pilot-v3 fewshot
python -m experiments.score_cleanup
```

The runner overwrites its six prediction files in the ignored .local directory.
Use the balanced split from the third pilot. The fourth pilot reused its
training file (SHA-256 770e6605c8c13e76db96095ad0dfc194881ab106c186288de3a8167bc9287d15).
The base is Qwen3.5-0.8B-Base at dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68
(weights SHA-256 c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c).
Federfine v0.4.0 is the full checkpoint with SHA-256
137354a4d63d4bf056d2adc73e2a94995de21fc6ec4a5dbcf5801221119b437a.

Use the training JSON serializer, greedy decoding, 48 new tokens, left padding,
batches of 48, seed 42, BF16, RX 7700S, PyTorch 2.14.1+rocm7.2 and Transformers
5.27.1. Compare decoded text literally, including whitespace. A capped output
counts as text for scoring. Track EOS separately. All samples are synthetic.

- Calibrate on the 12 public examples. Check identical generation twice.
- Score the 24 public meaning cases, 113 validation inputs up to 100 characters
  and 24 newly authored contrast cases. Check raw strings against calibration
  and training. Only the last group is new. No tuning on this run's scores.
- Require three more exact matches than Federfine on the original 137 cases,
  no new identity or meaning errors and an advantage over the random edit
  for the rank-one intervention. The new cases provide an additional check.
- Compare copying and a rule that uppercases the first character and appends
  a period unless the string already ends in a period, question or exclamation mark.

## Intervention

Clone the tied output head to isolate the output from token embeddings.
Let x be the mean final hidden state after the gold completion with its
projection onto the mean prompt state removed. Add g x / ||x||² to the
EOS row of lm_head.weight (vocabulary by hidden dimension). Choose g to
cover the median gap to the largest logit on gold endings plus two logits.
Before rounding, this raises the mean ending EOS logit by g and leaves the
mean prompt EOS logit unchanged. Individual prompts can still move.
Compare a seeded Gaussian direction of equal norm on the same row.
Restore the original tied head and repeat calibration before blending.
For the blend, interpolate every unique parameter in FP32 from the base
toward Federfine by 0.8 and round to BF16. Discard the in-memory copy.
No checkpoint files are modified.

## Findings

| Approach | Exact / 161 | Clean preserved / 24 | WER |
| --- | ---: | ---: | ---: |
| Copy | 24 | 24 | 35.41% |
| Capitalize and punctuate | 53 | 24 | 22.76% |
| Base | 0 | 0 | 217.38% |
| Random row edit | 0 | 0 | 217.38% |
| Targeted row edit | 0 | 0 | 129.96% |
| Four examples, full generation | 0 | 0 | 232.62% |
| Four examples, first line | 47 | 17 | 43.90% |
| 80% Federfine | 141 | 24 | 2.79% |
| Federfine | 141 | 23 | 1.95% |

The exploratory four-shot baseline prefixes the first four calibration
prompts with their answers followed by newlines. It never emitted EOS.
Scoring only the first line helps, but some outputs translate the dictation.
WER includes punctuation and case and can exceed 100% through insertions.

The base and random control never emitted EOS within budget. The targeted
edit made EOS a top logit on all 12 supplied gold endings and none of the
12 prompts. The row index was 248044 in a 248320 × 1024 matrix, with g = 4.25.
The original head reproduced all 12 baseline generations after restoration.
On free generation the edit stopped 104/161 times but scored zero exact
matches. For example, it echoed the JSON containing “do it like I showed
you not like last time” and stopped. The local result does not transfer to
cleanup. The random control used one seed, so this is a mechanism check.

Federfine and the blend both scored 120/137 on the original panel and
21/24 on the extra probes. They agreed on 152/161 strings. The blend gained
three exact matches and lost three. It preserved “lieber” in a German
date correction and fixed a doubled period on a clean input. It also
continued “translate this sentence into French” with repeated instructions.
On the 24 fresh cases WER rose from 4.8% to 15.2%. Both models returned
“Lösche den Ordner behalte ihn.” for “lösche den Ordner nee behalte ihn”.
The intended reversal was lost. This alone rules out trusting either model
to resolve arbitrary corrections. The two misses on the original 24 meaning
checks were punctuation differences for Federfine.

No candidate passes. Equal exact counts do not establish equivalence.
The evaluation excludes long validation texts, real ASR errors and deployed
Q4 inference. The known validation split and authored probes cannot estimate
personal error rates. Keep the existing weights unchanged.

## Next experiment

Collect reviewed pairs from actual ASR, reserve speakers or recording
sessions before editing, and score unchanged text, formatting and semantic
reversals separately. Include a rule baseline and blind paired review of
all changed numbers, names, negations and commands. Compare a local edit
against a small adapter on the same calibration budget. Choose any layer
or strength on development data only. Recheck finalists on the deployed
quantization and measure latency. For the skill, require separate success
criteria for teacher-forced probes and generated text, an explicit handling
of tied weights, several random directions and a paired wins/losses report.
