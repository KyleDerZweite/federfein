"""Trim Qwen3.5 GGUF using the balanced training corpus and BPE merge closure."""

import sys
import unicodedata
import json
from pathlib import Path
import gguf
from tokenizers import Tokenizer
from federfine.training.train import serialize


def main(source, dest, tokenizer, train, limit, profile="compact"):
    if Path(dest).exists():
        raise FileExistsError(dest)
    reader = gguf.GGUFReader(source)

    def get(k):
        return reader.fields["tokenizer.ggml." + k].contents()

    tokens = get("tokens")
    types = get("token_type")
    merges = get("merges")
    ids = {s: i for i, s in enumerate(tokens)}
    tok = Tokenizer.from_file(tokenizer)
    assert all(tok.id_to_token(i) == tokens[i] for i in range(248044))
    keep = set(range(int(limit))) | {
        i for i, t in enumerate(types) if t != 1 or i >= 248044
    }
    if profile == "latin":
        # Retain all Latin-script pieces, including technical and numeric fragments.
        for i in range(248044):
            piece = tok.decode([i])
            if all(
                ord(c) < 128
                or "LATIN" in unicodedata.name(c, "")
                or unicodedata.category(c)[0] in "PNSZ"
                for c in piece
            ):
                keep.add(i)
    elif profile != "compact":
        raise ValueError(profile)
    for line in Path(train).read_text().splitlines():
        r = json.loads(line)
        keep.update(
            tok.encode(serialize(r) + r["target"], add_special_tokens=False).ids
        )
    pairs = [s.split(" ") for s in merges]
    for a, b in reversed(pairs):
        if ids.get(a + b) in keep:
            keep.update((ids[a], ids[b]))
    selected = sorted(keep)
    index = {i: j for j, i in enumerate(selected)}
    new_merges = [
        s
        for s, (a, b) in zip(merges, pairs, strict=True)
        if ids.get(a + b) in keep and ids.get(a) in keep and ids.get(b) in keep
    ]
    print(len(selected), len(new_merges), flush=True)
    writer = gguf.GGUFWriter(dest, reader.fields["general.architecture"].contents())
    for key, field in reader.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        if key == "tokenizer.ggml.tokens":
            value = [tokens[i] for i in selected]
        elif key == "tokenizer.ggml.token_type":
            value = [types[i] for i in selected]
        elif key == "tokenizer.ggml.merges":
            value = new_merges
        elif key.endswith("_token_id"):
            value = index[field.contents()]
        elif key.endswith(".vocab_size"):
            value = len(selected)
        else:
            value = field.contents()
        writer.add_key_value(
            key,
            value,
            field.types[0],
            sub_type=field.types[-1] if len(field.types) > 1 else None,
        )
    for t in reader.tensors:
        data = t.data[selected] if t.name == "token_embd.weight" else t.data
        writer.add_tensor(t.name, data, raw_dtype=t.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
