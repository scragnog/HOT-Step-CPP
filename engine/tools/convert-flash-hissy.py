# Hissyfilter, https://huggingface.co/mcnameface/ACE-Music-v1-Flash-hissyfilter. Code Apache License 2.0;
# the weights are under the ACE Music v1 Flash Community License (https://acemusic.ai).
"""Convert Hissyfilter's ``hissyfilter.safetensors`` to the GGUF file engine/src/post/hissyfilter.h loads.

The PyTorch convolutions keep their (out, in, kernel_freq, kernel_time) layout: ggml reads it as
[kernel_time, kernel_freq, in, out], and the C++ graph holds activations as [time, frequency, channels],
the reference's (batch, channels, frequency, time) memory order. Kernels are stored as float16 (only F16
kernels reach the tensor-core and simdgroup conv paths on CUDA and Metal); biases and norms stay float32.

The file declares the grid the filter was trained on (sample rate, FFT size, hop) and each residual
block's (time, frequency) dilation, so the engine needs no constants of its own.
"""

import argparse
import json
from pathlib import Path

import gguf
import numpy as np
from safetensors.numpy import load_file

# (time dilation, frequency dilation) of the ten residual blocks, from hissyfilter/model.py.
DILATIONS = [(1, 1), (2, 1), (4, 2), (8, 1), (16, 4), (1, 2), (2, 1), (4, 1), (8, 2), (16, 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="hissyfilter.safetensors")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--f32", action="store_true", help="store kernels as float32 (parity experiments only)")
    args = parser.parse_args()

    state = load_file(str(args.weights))
    if "blocks.0.norm.norm.weight" not in state:
        raise SystemExit("only the ChanNorm release is supported (the GroupNorm pf4 variant is not)")
    blocks = len({k.split(".")[1] for k in state if k.startswith("blocks.")})
    if blocks != len(DILATIONS):
        raise SystemExit(f"expected {len(DILATIONS)} residual blocks, found {blocks}")
    kernel_type = np.float32 if args.f32 else np.float16

    writer = gguf.GGUFWriter(str(args.out), "hissyfilter")
    writer.add_uint32("hissyfilter.sample_rate", 48000)
    writer.add_uint32("hissyfilter.fft_size", 4096)
    writer.add_uint32("hissyfilter.hop_size", 480)
    writer.add_uint32("hissyfilter.channels", int(state["inp.weight"].shape[0]))
    writer.add_array("hissyfilter.dilation_time", [t for t, _ in DILATIONS])
    writer.add_array("hissyfilter.dilation_freq", [f for _, f in DILATIONS])

    for name, value in state.items():
        kernel = name.endswith(".weight") and value.ndim == 4
        writer.add_tensor(name, np.ascontiguousarray(value, kernel_type if kernel else np.float32))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(json.dumps({"out": str(args.out), "bytes": args.out.stat().st_size, "f32": args.f32}))


if __name__ == "__main__":
    main()
