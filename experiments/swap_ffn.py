"""Combine the Latin vocabulary with the pruned FFNs from the same Q4 checkpoint."""

import sys
from pathlib import Path
import gguf


def main(target, donor, dest):
    if Path(dest).exists():
        raise FileExistsError(dest)
    reader = gguf.GGUFReader(target)
    source = gguf.GGUFReader(donor)
    tensors = {t.name: t for t in source.tensors}
    writer = gguf.GGUFWriter(dest, reader.fields["general.architecture"].contents())
    for key, field in reader.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        value = (
            source.fields[key].contents()
            if key.endswith(".feed_forward_length")
            else field.contents()
        )
        writer.add_key_value(
            key,
            value,
            field.types[0],
            sub_type=field.types[-1] if len(field.types) > 1 else None,
        )
    for t in reader.tensors:
        if ".ffn_" in t.name:
            t = tensors[t.name]
        writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
