# Train a cleanup adapter

Use one JSON object per line. A reviewed correction is a complete example.
You can include unchanged transcripts to teach restraint.

```json
{"raw":"äh schick mir den link","target":"Schick mir den Link."}
{"raw":"Keep the line breaks.","target":"Keep the line breaks."}
```

Store personal pairs in .local/personal.jsonl. Remove secrets and identifying
details before training. Treat adapters trained on private text as private.
Nothing reads application journals or uploads samples automatically.

## Public pilot

See the [first L4 results](03_pilot_results.md) for scores and failure cases.

Run `just setup-training` and `just pilot`. The [pilot module](../../federfine/training/pilot.py)
pins the public dataset revision and SHA-256 digest. It loads the base tokenizer
at a fixed revision, checks for duplicate or reserved texts and encodes every
pair before GPU allocation. It writes the train and validation files and
manifest under `.local/pilot-4034/`. Repeating the command regenerates these files.

The first 200 targets sorted by SHA-256 of their UTF-8 bytes go to validation.
The other 3,834 examples train for one epoch with batch size four (959 updates),
seed 42, AdamW at 0.0001 and rank-eight LoRA. The last batch has two rows.
The validation set shares domains with training and may include similar
scenarios. Keep a separate blind set for release decisions.

After [CLI setup](#local-colab-cli), `just pilot-colab` repeats preflight and
starts a billable L4. It does not need a microphone, speech model or Hub write
token. The worker runs independently of the initial notebook connection.
Keep the local command running to retrieve results and release the runtime.

Inspect `metrics.txt`, `manifest.json`, `training.log`, `adapter/` and the
three prediction files in the printed run folder. Compare validation WER
and CER with copying, then inspect every changed identity and meaning failure.
A lower error rate can hide lost negation or discarded emphasis. Compare
`meaning-predictions.jsonl` separately from the validation scores. The 12
public examples are a regression check. No command here publishes weights.

## Conservative second pilot

Run `just pilot-v2` locally or `just pilot-v2-colab` for the paid L4 job.
Both regenerate the same public split as the first pilot. The recipe writes
to `.local/pilot-v2/` and never loads personal data. Each run starts from
the same base revision with a new adapter, one epoch and 959 updates.

Only the training split changes. The [recipe](../../federfine/training/conservative.py)
ranks formatting-only pairs without dictionary terms by a salted target
hash. It replaces 60 of them with [authored examples](../../federfine/training/contrast.txt)
and uses the clean target as both sides of 845 more pairs. This yields
1,438 exact identities out of 3,834 examples (37.5%, rounded), up from 569.
The additions contain 24 clean inputs, 12 dictionary cases and 24 explicit
self-corrections. Brackets delimit the superseded wording and correction
cue. A pipe separates dictionary entries. Only the text inside brackets
is removed from the reference. The markup never enters the model prompt.

Check that both manifests report the same validation digest. Compare the
saved predictions and review changes to words separately from punctuation.
A model that copies everything preserves every identity but performs no
cleanup. The experiment changes both mixture and content, so differences
cannot be attributed solely to the identity fraction.

## Local pilot

Install uv and Just. Run `just setup-training` for a CPU environment.
Use reviewed synthetic pairs for the general model.

```sh
just train .local/approved.jsonl --output .local/run-01
```

The first run downloads Qwen/Qwen3.5-0.8B-Base. For a CUDA machine with
PyTorch already installed, install transformers==5.27.1 and peft==0.22.0
in that environment and run `python -m federfine.training.train` with the same arguments.
Keep private inputs and adapters local. For a separate personal baseline,
see the [local recording workflow](../../README.md#with-local-recordings).
The [two-stage strategy](../internals/01_architecture.md#general-cleanup-first)
requires continued training from a general adapter, which is still planned.

## Model contract

The text-only trainer fits LoRA on attention query and value projections
for one shuffled epoch. A sorted JSON object containing raw and terms,
followed by a newline, is the prompt. Only the corrected completion and
end token contribute to loss. Use the same serialization for inference.
The chat evaluator uses a separate prompt for stock instruction models.

Reserve unseen source texts before generating variants. The loader blocks
exact reuse of evaluation targets and conflicting labels for one prompt.
It cannot detect paraphrases or judge meaning. Split long examples before
training. The pilot refuses sequences over 2,048 tokens.

The output directory holds a PEFT adapter and tokenizer. Keep the matching
base model available. This pilot has no checkpoint selection or GGUF export.

## Review meaning before publication

Preserve comparisons, uncertainty, emphasis and negation. In “ask like the
teacher”, removing “like” changes who gets asked. In “morgen, nee, übermorgen”,
the speaker explicitly replaces the day. Keep “übermorgen”. Drop the pair if
the intended correction depends on intonation.

Public uploads check for duplicate texts, changes to selected protected words,
repeated clauses and some reversed day corrections. Review the remaining edits
manually. Keep personal corrections separate for private fine-tuning.

## Evaluate

Run `just benchmark meaning.jsonl` for the copy baseline on 24 boundary cases.
Add `--adapter .local/run-01` to compare a trained adapter. These cases informed
the review rules and are unsuitable for estimating general performance.

Run `just benchmark --adapter .local/run-01` for the public examples. To use
a reviewed holdout, add its validation.jsonl path. The evaluator reports the
copy baseline and adapter on the same inputs. Exact matches include case and
punctuation. WER uses whitespace tokens and CER uses Unicode code points.
Both rates sum edits across the corpus before dividing by reference length.
Length ratio compares total characters. Term recall counts distinct expected
terms per example. Distractor rate counts new insertions of terms absent
from both the transcript and target. Missing denominators produce null.
Generation is capped at twice the prompt length or 512 new tokens, whichever
is smaller. Inspect long examples separately.

## Private registry

For an optional remote run, first create a private Hugging Face dataset
repository and a separate private model repository. Use a locally authenticated
Hub client or HF_TOKEN in the environment. Keep credentials out of commands.
Run `just push-reviewed OWNER/DATASET PATH_TO_TRAIN_JSONL` only for data
cleared for remote use. This replaces train.jsonl in that repository and
prints the dataset commit ID. Only raw, terms and target are transferred.
Only send reviewed synthetic pairs. Keep personal corrections local.

Open the [Colab notebook](../../notebooks/train_colab.ipynb) on a fresh GPU runtime.
Set both private repository IDs and the full dataset commit ID. Configure
HF_TOKEN in Colab Secrets. The notebook checks visibility, trains from a
pinned source revision, runs the public benchmark and uploads the adapter
and tokenizer to the private model repository. It disconnects after success.
On failure, disconnect manually. Record the adapter commit and GPU time.

## Local Colab CLI

Install with `uv tool install google-colab-cli` and authenticate using
`just colab-usage`. Check active VMs with `just colab-status`. These two
commands allocate no runtime. An L4 job consumes account compute units.

Run `just train-colab-smoke .local/approved.jsonl` for a small reviewed file
or `just train-colab .local/approved.jsonl` for a longer run. Both send the
selected raw text, dictionary and correction directly to Google together
with the training code and public benchmark. Only use approved synthetic pairs.
The CLI route needs no private Hub credentials. It downloads the public base
on the VM and returns the adapter and metrics to .local/federfine-*/.

The smoke command limits remote execution to ten minutes, the longer command
to four hours. Provisioning and transfers are separate. The runner requests
shutdown even on training errors. After a network failure or forced exit,
check sessions and run `just colab-stop NAME` for the printed session if needed.
The before, running and after snapshots show account-wide usage. Metering may
lag and other sessions can affect the balance.

The dedicated CLI worker checks for an L4 and native BF16 before training.
It disables optional Hub kernels for reproducible startup and installs
dependencies in a runtime-local environment. Training and evaluation select
BF16 for base weights on native hardware. CPU and T4 use FP32. LoRA parameters
may remain in FP32 for optimizer stability.

## Local Radeon run

The second pilot also runs locally on an RX 7700S with 8 GB VRAM. It uses
a separate environment and a microbatch of two. Start in the repository
root with a working ROCm driver. Run `just setup-training` and `just pilot-v2`
first. Check which GPU index refers to the discrete card on your system.

```sh
uv venv --python 3.12 .local/rocm-v2
uv pip install --python .local/rocm-v2/bin/python --torch-backend rocm7.2 torch==2.14.1
uv pip install --python .local/rocm-v2/bin/python transformers==5.27.1 peft==0.22.0
export HIP_VISIBLE_DEVICES=0 USE_HUB_KERNELS=0 OMP_NUM_THREADS=4
export PYTORCH_ALLOC_CONF=expandable_segments:True
.local/rocm-v2/bin/python -m federfine.training.train .local/pilot-v2/train.jsonl \
  --batch-size 4 --micro-batch-size 2 --output .local/v2-radeon/adapter
.local/rocm-v2/bin/python -m federfine.evaluation.benchmark .local/pilot-v2/validation.jsonl \
  --adapter .local/v2-radeon/adapter --predictions .local/v2-radeon/validation.jsonl
```

PyTorch reports ROCm devices as `cuda`. Confirm that the training log reports
BF16. Choose a new output directory for each run. Each microbatch contributes
in proportion to its number of supervised tokens, including the end token.
The optimizer updates once per batch of four, including one final partial
batch. Set `HF_HUB_OFFLINE=1` for local evaluation after caching the base
model. Always keep personal transcripts and predictions off remote runtimes.

## Balanced third pilot

Run `just pilot-v3` to prepare the fixed split under `.local/pilot-v3/`.
This keeps the 60 examples from the second pilot and adds 80 [intent
examples](../../federfine/training/intent.txt) in the next formatting slots.
Forty contain explicit corrections. The other forty require retaining all
words, including repeated emphasis, alternative dates and question tags.
The input for each is lowercased with terminal punctuation removed.
461 other formatting slots become exact identities, giving 1,054 unchanged
pairs in 3,834 training rows (27.5% rounded).

After [Radeon setup](#local-radeon-run), run the following from the root.

```sh
.local/rocm-v2/bin/python -m federfine.training.train .local/pilot-v3/train.jsonl \
  --batch-size 4 --micro-batch-size 2 --output .local/v3-radeon/adapter
.local/rocm-v2/bin/python -m federfine.evaluation.benchmark .local/pilot-v3/validation.jsonl \
  --adapter .local/v3-radeon/adapter --predictions .local/v3-radeon/validation.jsonl
just benchmark tests/intent_cases.jsonl --adapter .local/v3-radeon/adapter
```

The [paired regression cases](../../tests/intent_cases.jsonl) alternate
between explicit corrections and similar wording where both values,
emphasis or negation must survive. Keep these out of training. Use the
same device and precision for adapter comparisons.

## Full text fine-tuning (v4)

Run `just setup-training` and `just pilot-v4-colab`. Pass `A100` as the
last argument to select that GPU instead of the default L4. The v3 split
is regenerated locally. Only the public pilot and evaluation cases are
packaged. The worker starts from the pinned base, trains every parameter
of the causal text model and saves standalone BF16 weights and tokenizer.
It does not load a v3 adapter or train the vision encoder.

One epoch uses 240 AdamW steps at 8e-6, gradient norm clipping at 1,
FP32 master weights and BF16 autocast. Each batch of 16 is split into
microbatches of four, weighted by answer token count. The final batch has
10 examples. Batch size and learning rate also differ from v3.

The launcher retrieves the checkpoint in 24 MiB pieces, checks each SHA-256
digest before installing the weights and releases the runtime. Allow at
least 4 GB of free disk space. Publication is a separate manual step.

### Optional public Colab API

Enable the Colab API on a dedicated Google Cloud quota project. The signed-in
Colab user needs `serviceusage.services.use` there. For a uv installation of
google-colab-cli 0.8.1, check eligible GPUs before requesting a paid runtime:

```sh
export FEDERFINE_COLAB_PROJECT="your-project-id"
export FEDERFINE_COLAB_PYTHON="$(uv tool dir)/google-colab-cli/bin/python"
"$FEDERFINE_COLAB_PYTHON" -m federfine.colab.public_api "$FEDERFINE_COLAB_PROJECT"
just pilot-v4-colab
```

The experimental client uses the CLI's OAuth session and session store.
It requests a runtime through v1beta and checks its operation through v1.
The CLI handles file transfers and kernel execution. Eligibility does not
guarantee capacity. Check `colab sessions` after any interrupted run.
Unset both variables to restore the default CLI allocation path.
The [browser notebook](https://colab.research.google.com/github/KyleDerZweite/federfine/blob/main/notebooks/train_v4.ipynb)
works without these variables or a quota project.
