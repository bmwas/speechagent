#!/usr/bin/env python3
"""Turn an expert-packed ("LES") MoE GGUF back into the standard layout. No value changes.

  les_unpack.py check  ENGINE_DIR FILE        prints "les" or "standard"
  les_unpack.py unpack ENGINE_DIR IN OUT
"""
import json
import sys
from pathlib import Path


def load(engine_dir):
    sys.path.insert(0, str(Path(engine_dir) / "gguf-py"))
    import gguf
    return gguf


def unpack(gguf, src, out):
    import numpy as np
    reader = gguf.GGUFReader(src)
    arch = str(reader.fields["general.architecture"].contents())
    layout = json.loads(str(reader.fields["les.moe.layout"].contents()))
    n_embd = int(reader.fields[f"{arch}.embedding_length"].contents())
    tensors = {t.name: t for t in reader.tensors}
    carriers = {}
    for layer in layout["layers"]:
        if len(layer["groups"]) != 1:
            raise SystemExit(f"layer {layer['layer']}: more than one expert group; not supported")
        carriers[layer["groups"][0]["tensor_name"]] = layer

    writer = gguf.GGUFWriter(out, arch, use_temp_file=True)
    for name, field in reader.fields.items():
        if name.startswith(("GGUF.", "les.moe.")) or name in ("general.architecture", "general.alignment"):
            continue
        vtype = field.types[0]
        sub = field.types[-1] if vtype == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(name, field.contents(), vtype, sub_type=sub)

    for name, tensor in tensors.items():
        if name not in carriers:
            writer.add_tensor(name, tensor.data, raw_shape=tensor.data.shape,
                              raw_dtype=tensor.tensor_type, tensor_endianess=reader.endianess)
            continue
        layer = carriers[name]
        group = layer["groups"][0]
        n_expert, stride = int(layer["n_expert"]), int(group["expert_stride"])
        raw = np.asarray(tensor.data).view(np.uint8).reshape(n_expert, stride)
        for part in group["tensors"]:
            family = part["tensor_family"]
            offset, size = int(part["offset_in_expert"]), int(part["bytes_per_expert"])
            qtype = gguf.GGMLQuantizationType[part["type"]]
            block, type_size = gguf.GGML_QUANT_SIZES[qtype]
            values = size // type_size * block
            # gate/up rows are n_embd long; down is the transposed matrix.
            row = values // n_embd if family == "ffn_down_exps" else n_embd
            rows = values // row
            if row * rows != values or row % block:
                raise SystemExit(f"layer {layer['layer']} {family}: unexpected shape")
            row_bytes = row // block * type_size
            data = np.ascontiguousarray(raw[:, offset:offset + size]).reshape(n_expert, rows, row_bytes)
            if qtype == gguf.GGMLQuantizationType.F16:
                data = data.view(np.float16)
            elif qtype == gguf.GGMLQuantizationType.F32:
                data = data.view(np.float32)
            writer.add_tensor(f"blk.{layer['layer']}.{family}.weight", data, raw_dtype=qtype,
                              tensor_endianess=reader.endianess)
        print(f"layer {layer['layer']} done", flush=True)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] not in ("check", "unpack"):
        raise SystemExit(__doc__)
    g = load(sys.argv[2])
    if sys.argv[1] == "check":
        print("les" if "les.moe.layout" in g.GGUFReader(sys.argv[3]).fields else "standard")
    else:
        unpack(g, sys.argv[3], sys.argv[4])
