# ACE Music v1 Flash, upstream dd00bae, Apache License 2.0.
# https://github.com/ACE-Music/ACE-Music-V1-Flash
"""Turn llama.cpp's GGUF of the language model into the looped model the C++ backend runs.

Input: the GGUF that llama.cpp's own ``convert_hf_to_gguf.py`` writes from the ``lm/``
directory (24 physical layers), and that directory for its ``loop/`` files.

The language model visits its core layers 8-15 ``depth`` times. As in the vLLM and MLX
backends, the looped model is written as one layer per visit, so that every visit has its
own attention cache and recurrent state in a runtime that knows nothing about the loop:
layers 0-7, the core once per visit, then layers 16-23. The core's tensors are stored under
their first visit only; llama.cpp gives the later visits the same weights.

In front of the first core layer of each visit the model applies the loop boundary, which
llama.cpp's Qwen3.5 graph does when these tensors are present (see src/cpp/llama.patch):

    first visit:   write = (hidden @ projection.T) * scale
                   hidden = initial_state[position] * decay + write
    later visits:  hidden = hidden * decay + write

``scale`` and ``decay`` are stored as the boundary uses them: ``softplus(dt_bias)`` and
``exp(-softplus(dt_bias) * exp(log_a))``. ``initial_state`` is the table of
``loop/initial_state.safetensors`` when the checkpoint has one, otherwise standard normal
values from NumPy's generator with seed 42, divided by ``sqrt(width)``; ``--initial-state``
names another table. The context length is set to the table's length.
"""

import argparse
import json
from pathlib import Path

import gguf
import numpy as np

from convert_dit import open_safetensors

CORE = range(8, 16)
CONTEXT = 24576


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True, help="GGUF of the 24-layer checkpoint")
    parser.add_argument("--lm", type=Path, required=True, help="language model directory (for loop/)")
    parser.add_argument("--initial-state", type=Path, help="safetensors file with an initial_state table")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    reader = gguf.GGUFReader(args.gguf)
    architecture = reader.fields["general.architecture"].contents()
    config = json.loads((args.lm / "loop/config.json").read_text())
    # All three layouts share one set of tensors. The graph skips inactive slots.
    depth = 3
    epsilon = float(config["ortho_eps"]) if config.get("injection") == "orthoinj" else 0.0
    if config.get("injection") == "orthoinj" and not (np.isfinite(epsilon) and epsilon > 0):
        raise ValueError("orthoinj requires a positive finite epsilon")
    physical = max(int(t.name.split(".")[1]) for t in reader.tensors if t.name.startswith("blk.")) + 1
    layout = [*range(CORE.start), *(list(CORE) * depth), *range(CORE.stop, physical)]
    recurrent = reader.fields[f"{architecture}.attention.recurrent_layers"].contents()
    extra = reader.fields[f"{architecture}.block_count"].contents() - physical  # blocks after the trunk

    loop, _ = open_safetensors(args.lm / "loop/weights.safetensors")
    step = np.logaddexp(0.0, loop("dt_bias").astype(np.float64))  # softplus
    table = args.initial_state or args.lm / "loop/initial_state.safetensors"
    width = len(step)
    if table.is_file():
        initial = open_safetensors(table)[0]("initial_state")
    else:
        initial = np.random.default_rng(42).standard_normal((CONTEXT, width), np.float32) / np.sqrt(width)

    writer = gguf.GGUFWriter(args.out, architecture)
    replaced = {
        f"{architecture}.block_count": len(layout) + extra,
        f"{architecture}.context_length": len(initial),
        f"{architecture}.attention.recurrent_layers": [recurrent[layer] for layer in layout] + recurrent[physical:],
    }
    for field in reader.fields.values():
        if field.name == "general.architecture" or field.name.startswith("GGUF."):
            continue
        kind = field.types[0]
        writer.add_key_value(
            field.name,
            replaced.get(field.name, field.contents()),
            kind,
            sub_type=field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None,
        )
    writer.add_uint32(f"{architecture}.loop.start", CORE.start)
    writer.add_uint32(f"{architecture}.loop.length", len(CORE))
    writer.add_uint32(f"{architecture}.loop.depth", depth)

    writer.add_float32(f"{architecture}.loop.ortho_epsilon", epsilon)

    by_layer = {}
    for tensor in reader.tensors:
        parts = tensor.name.split(".")
        by_layer.setdefault(int(parts[1]) if parts[0] == "blk" else None, []).append(tensor)
    tensors = [(tensor.name, tensor) for tensor in by_layer[None]]
    for logical, layer in enumerate(layout):
        if layout.index(layer) == logical:  # the first visit of this layer
            tensors += [(f"blk.{logical}." + tensor.name.split(".", 2)[2], tensor) for tensor in by_layer[layer]]
    for name, tensor in tensors:
        writer.add_tensor(name, tensor.data, raw_dtype=tensor.tensor_type)
    writer.add_tensor("loop.projection", loop("projection.weight").astype(np.float16))
    writer.add_tensor("loop.scale", step.astype(np.float32))
    writer.add_tensor("loop.decay", np.exp(-step * np.exp(loop("log_a").astype(np.float64))).astype(np.float32))
    writer.add_tensor("loop.initial_state", np.ascontiguousarray(initial, np.float32))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(
        json.dumps(
            {
                "out": str(args.out),
                "bytes": args.out.stat().st_size,
                "layers": len(layout),
                "depth": depth,
                "initial_state": str(table) if table.is_file() else "numpy seed 42",
            }
        )
    )


if __name__ == "__main__":
    main()
