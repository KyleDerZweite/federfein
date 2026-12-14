"""Offline BF16 cleanup experiment. Run from repo root with python -m experiments.weight_space CHECKPOINT PILOT_DIR."""

import json
import sys
import copy
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from federfine.training.train import BASE, REVISION, serialize


def rows(path):
    return list(map(json.loads, Path(path).read_text().splitlines()))


@torch.inference_mode()
def run(checkpoint, pilot, mode="main"):
    if mode not in ("main", "fewshot"):
        raise ValueError(mode)
    torch.set_num_threads(6)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    Path(".local").mkdir(exist_ok=True)
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(
        BASE, revision=REVISION, local_files_only=True, padding_side="left"
    )
    eos = tok.eos_token_id
    cal = rows("examples.jsonl")
    test = rows("meaning.jsonl") + [
        r for r in rows(Path(pilot) / "validation.jsonl") if len(r["raw"]) <= 100
    ]
    test += rows("experiments/contrast.jsonl")
    assert not {r["raw"] for r in test} & {
        r["raw"] for r in cal + rows(Path(pilot) / "train.jsonl")
    }

    def load(path, **kw):
        return (
            AutoModelForCausalLM.from_pretrained(
                path, dtype=torch.bfloat16, local_files_only=True, **kw
            )
            .eval()
            .to(device)
        )

    m = load(BASE, revision=REVISION)

    def batch(texts):
        return tok(
            texts,
            padding=True,
            return_tensors="pt",
            add_special_tokens=False,
            return_token_type_ids=False,
        ).to(device)

    prefix = ""
    if mode == "fewshot":
        prefix = "".join(serialize(r) + r["target"] + "\n" for r in cal[:4])

    def generate(group):
        b = batch([prefix + serialize(r) for r in group])
        out = m.generate(
            **b, max_new_tokens=48, do_sample=False, pad_token_id=eos, eos_token_id=eos
        )[:, b.input_ids.size(1) :]
        return [
            (tok.decode(ids[: ids.index(eos)] if eos in ids else ids), eos in ids)
            for ids in out.tolist()
        ]

    def evaluate(name):
        with open(".local/" + name + ".jsonl", "w") as f:
            for i in range(0, len(test), 48):
                group = test[i : i + 48]
                for r, (pred, stop) in zip(group, generate(group), strict=True):
                    print(
                        json.dumps(dict(**r, pred=pred, stop=stop), ensure_ascii=False),
                        file=f,
                        flush=True,
                    )
                print(name, i, flush=True)

    if mode == "fewshot":
        evaluate("fewshot")
        return

    baseline = generate(cal)
    assert baseline == generate(cal)
    evaluate("base")

    # Estimate a completion direction in final hidden space, removing the mean prompt component.
    def hidden(suffix):
        b = batch([serialize(r) + suffix(r) for r in cal])
        return m.model(**b, use_cache=False).last_hidden_state[:, -1].float()

    end = hidden(lambda r: r["target"])
    start = hidden(lambda r: "")
    x = end.mean(0)
    c = start.mean(0)
    x -= c * (x @ c) / (c @ c)
    assert x @ x > 1e-6
    head = m.lm_head
    assert head.weight.data_ptr() == m.get_input_embeddings().weight.data_ptr()
    m.lm_head = copy.deepcopy(head)
    w = m.lm_head.weight
    old = w[eos].clone()

    def margin(h):
        logits = m.lm_head(h.bfloat16()).float()
        return logits[:, eos] - logits.max(1).values

    gain = 2 - margin(end).median()
    print("gain", gain.item(), "shape", w.shape, "eos", eos, flush=True)
    for name, v in [("random", torch.randn_like(x)), ("rank1", x)]:
        delta = v / v.norm() * gain / x.norm()
        assert torch.isfinite(delta).all()
        w[eos].copy_(old.float() + delta)
        print(name, margin(end).tolist(), margin(start).tolist(), flush=True)
        evaluate(name)
        w[eos].copy_(old)
    m.lm_head = head
    assert generate(cal) == baseline
    del w, head
    fine = load(checkpoint)
    for a, b in zip(m.named_parameters(), fine.named_parameters(), strict=True):
        assert a[0] == b[0]
        a[1].copy_(torch.lerp(a[1].float(), b[1].float(), 0.8))
    evaluate("blend")
    m = fine
    evaluate("fine")


if __name__ == "__main__":
    run(*sys.argv[1:])
