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

## Local pilot

Install uv and Just. Run `just setup-training` for a CPU environment.
Use one or both files as appropriate.

```sh
just train .local/approved.jsonl .local/personal.jsonl --output .local/run-01
```

The first run downloads Qwen/Qwen3.5-0.8B-Base. For a CUDA machine with
PyTorch already installed, install transformers==5.27.1 and peft==0.22.0
in that environment and run `python train.py` with the same arguments.
Keep private inputs local unless explicitly cleared for the machine in use.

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
base model available. This pilot has no validation loop, automatic model
selection, GGUF export or Hub upload yet.
