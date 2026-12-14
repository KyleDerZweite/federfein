"""Remove low-energy intermediate channels from a compact BF16 Qwen3.5 GGUF."""

import sys
from pathlib import Path
import numpy as np
import gguf


def main(source, importance, dest, width, mode="prune"):
    assert mode in ("prune", "dim", "random")
    rng = np.random.default_rng(42)
    width = int(width)
    if width not in range(256, 3584, 256) or Path(dest).exists():
        raise ValueError((dest, width))
    reader = gguf.GGUFReader(source)
    imp = {t.name: t.data for t in gguf.GGUFReader(importance).tensors}
    writer = gguf.GGUFWriter(dest, reader.fields["general.architecture"].contents())
    retained = {}
    for t in reader.tensors:
        if t.name.endswith(".ffn_down.weight"):
            assert t.tensor_type == gguf.GGMLQuantizationType.BF16
            w = (t.data.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
            energy = imp[t.name + ".in_sum2"] * (w * w).sum(axis=0)
            assert (
                energy.shape == (3584,)
                and np.isfinite(energy).all()
                and energy.max() > 0
            )
            idx = np.sort(
                rng.choice(3584, width, replace=False)
                if mode == "random"
                else energy.argsort()[-width:]
            )
            retained[t.name.split(".")[1]] = idx
            print(t.name, 1 - energy[idx].sum() / energy.sum())
    assert len(retained) == 24
    for key, field in reader.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        value = (
            width
            if mode != "dim" and key.endswith(".feed_forward_length")
            else field.contents()
        )
        writer.add_key_value(
            key,
            value,
            field.types[0],
            sub_type=field.types[-1] if len(field.types) > 1 else None,
        )
    for t in reader.tensors:
        data = t.data
        if ".ffn_" in t.name and t.name.endswith(
            ("_up.weight", "_gate.weight", "_down.weight")
        ):
            idx = retained[t.name.split(".")[1]]
            if mode == "dim":
                if t.name.endswith("_down.weight"):
                    w = (data.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
                    w[:, np.setdiff1d(np.arange(3584), idx)] *= 0.5
                    data = (w.view(np.uint32) >> 16).astype(np.uint16).view(np.uint8)
            elif t.name.endswith("_down.weight"):
                data = np.ascontiguousarray(data.view(np.uint16)[:, idx]).view(np.uint8)
            else:
                data = data[idx]
        writer.add_tensor(t.name, data, raw_dtype=t.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
