# ACE Music v1 Flash, upstream dd00bae, Apache License 2.0.
# https://github.com/ACE-Music/ACE-Music-V1-Flash
"""Convert the audio decoder's release weights to the GGUF file the C++ decoder loads.

Input: the distributed release directory (``config.json`` and ``weights.safetensors``).

The C++ graph runs every 2-D layer as a plain convolution, so the transposed convolutions
are rewritten here, once, into that form.

A transposed convolution with stride ``s``, kernel ``2 * s`` and padding ``s / 2`` writes
``s`` output positions for every input position. Output ``s * j + q`` (phase ``q``) reads
exactly two inputs:

    q <  s / 2:   y = x[j - 1] * W[q + p + s] + x[j] * W[q + p]
    q >= s / 2:   y = x[j] * W[q + p] + x[j + 1] * W[q + p - s]

A 2-tap convolution with padding 1 produces ``length + 1`` outputs ``x[j' - 1] * V[0] +
x[j'] * V[1]``. The first group is that output at ``j' = j``, the second at ``j' = j + 1``.
Storing phase ``q`` in channel slot ``(q + s / 2) mod s`` makes both groups land at the same
offset after the phases are interleaved: output position ``u`` sits at ``u + s / 2``, and the
C++ side crops there. No multiplication by a zero coefficient is left.

On an axis with stride 1 the kernel has 3 taps and is only flipped.

Phase channels are ordered ``freq_slot + stride_freq * (time_slot + stride_time * channel)``.
The block's shortcut (a 1x1 projection of the nearest-upsampled input) stays a 1x1
convolution; the C++ side upsamples its output. The two biases are summed.
"""

import argparse
import json
from pathlib import Path

import gguf
import numpy as np
from safetensors.numpy import load_file

# (time stride, frequency stride) of the pre-split block and the seven stream blocks.
BLOCKS = [("pre_split_block", (1, 1))] + [
    (f"decoder_stream.{index}", stride)
    for index, stride in enumerate([(2, 2), (2, 2), (1, 2), (1, 2), (1, 4), (1, 2), (1, 2)])
]


def release(assets):
    """The folded weights and the configuration of the release directory."""
    return load_file(assets / "weights.safetensors"), json.loads((assets / "config.json").read_text())


def conv_weight(stored):
    """Release layout (out, kernel_time, kernel_freq, in) to (out, in, kernel_time, kernel_freq)."""
    return np.ascontiguousarray(stored.transpose(0, 3, 1, 2))


def axis_taps(stride):
    """For one axis: (slot, [kernel index per tap]) for every phase of a transposed convolution."""
    if stride == 1:
        return [(0, [2, 1, 0])]  # kernel 3, padding 1: the flipped kernel
    pad = stride // 2
    return [
        (
            (phase + pad) % stride,
            [phase + pad + stride, phase + pad] if phase < pad else [phase + pad, phase + pad - stride],
        )
        for phase in range(stride)
    ]


def upsampling_kernel(stored, stride):
    """The convolution equal to one transposed convolution, one output channel per phase."""
    out, _, _, inputs = stored.shape
    time, freq = axis_taps(stride[0]), axis_taps(stride[1])
    kernel = np.empty((out * len(time) * len(freq), inputs, len(time[0][1]), len(freq[0][1])), np.float32)
    channel = np.arange(out)
    for slot_time, taps_time in time:
        for slot_freq, taps_freq in freq:
            rows = slot_freq + stride[1] * (slot_time + stride[0] * channel)
            for tap_time, index_time in enumerate(taps_time):
                for tap_freq, index_freq in enumerate(taps_freq):
                    kernel[rows, :, tap_time, tap_freq] = stored[:, index_time, index_freq, :]
    return kernel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decoder", type=Path, required=True, help="release directory of the audio decoder")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--f16", action="store_true", help="store matrix and convolution weights as float16")
    args = parser.parse_args()

    weights, config = release(args.decoder)
    matrix_type = np.float16 if args.f16 else np.float32
    writer = gguf.GGUFWriter(str(args.out), "ace-music-flash-audio-decoder")
    for key in (
        "width",
        "latent_channels",
        "fft_size",
        "hop_size",
        "samples_per_latent",
        "chunk_frames",
        "chunk_overlap",
    ):
        writer.add_uint32(f"audio_decoder.{key}", config[key])

    def add(name, values, matrix=False):
        writer.add_tensor(name, np.ascontiguousarray(values, matrix_type if matrix else np.float32))

    for name in ("act", "act2"):
        add(f"bottleneck.{name}.alpha", weights[f"bottleneck_block.{name}.alpha"])
        add(f"bottleneck.{name}.inverse_beta", weights[f"bottleneck_block.{name}.inverse_beta"])
    for name in ("conv1", "conv2", "shortcut"):
        add(f"bottleneck.{name}.weight", weights[f"bottleneck_block.{name}.weight"], matrix=True)
        add(f"bottleneck.{name}.bias", weights[f"bottleneck_block.{name}.bias"])

    for index, (source, stride) in enumerate(BLOCKS):
        name = f"block.{index}"
        add(f"{name}.alpha", weights[f"{source}.act.alpha"])
        add(f"{name}.inverse_beta", weights[f"{source}.act.inverse_beta"])
        add(f"{name}.conv1.weight", conv_weight(weights[f"{source}.conv1.weight"]), matrix=True)
        add(f"{name}.conv1.bias", weights[f"{source}.conv1.bias"])
        add(
            f"{name}.upsample.weight",
            upsampling_kernel(weights[f"{source}.transposed_conv.weight"], stride),
            matrix=True,
        )
        add(f"{name}.shortcut.weight", weights[f"{source}.projection.weight"][:, :, None, None], matrix=True)
        add(f"{name}.bias", weights[f"{source}.transposed_conv.bias"] + weights[f"{source}.projection.bias"])
    add("output.weight", conv_weight(weights["output_conv.weight"]), matrix=True)
    add("output.bias", weights["output_conv.bias"])

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(json.dumps({"out": str(args.out), "bytes": args.out.stat().st_size, "f16": args.f16}))


if __name__ == "__main__":
    main()
