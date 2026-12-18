"""Convert mcnameface's MS2 Flash latent encoder (safetensors) to the GGUF that flash/flash-ms2-encoder.h reads.

Source: https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder (ms2_latent_encoder.safetensors).
Kernels and linear weights are stored as F16; biases, norms, mean, std and the bass-patch subspace stay F32.
Tensor names are the reference's state_dict names; numpy's row-major shapes reverse into ggml's ne order, so a
Conv2d weight [out, in, time, freq] becomes ne [freq, time, in, out], the layout ggml_conv_2d_direct wants.

    python engine/tools/convert-flash-ms2.py ms2_latent_encoder.safetensors flash-latent-encoder-ms2-f16.gguf
"""
import argparse
import hashlib
from pathlib import Path

import gguf
import numpy as np
from safetensors.numpy import load_file

SOURCE = "https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder"
F32_NAMES = ("mean", "std", "subspace")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    state = load_file(args.checkpoint)
    if state["subspace"].shape != (128, 16) or state["head.1.weight"].shape != (128, 640):
        parser.error("unexpected MS2 geometry: subspace %s, head %s" % (state["subspace"].shape, state["head.1.weight"].shape))

    writer = gguf.GGUFWriter(args.output, "flash-ms2-encoder")
    writer.add_name("MS2 Flash latent encoder")
    writer.add_string("general.license", "ACE Music v1 Flash Community License")
    writer.add_string("general.source.url", SOURCE)
    writer.add_uint32("flash_ms2_encoder.subspace", state["subspace"].shape[1])
    writer.add_string("flash_ms2_encoder.source_sha256", hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())
    for name in sorted(state):
        tensor = state[name].astype(np.float32)
        f16 = tensor.ndim > 1 and name not in F32_NAMES
        writer.add_tensor(name, np.ascontiguousarray(tensor, dtype=np.float16 if f16 else np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    main()
