#!/usr/bin/env python3
"""Pack DreamVAE's F32 decoder with the encoder from the stock ACE-Step VAE.

Requires gguf, numpy and safetensors. Pass the upstream model.safetensors
(with its config.json alongside it) and the installed vae-BF16.gguf. The
default output, vae-DreamVAE-F32.gguf, is written beside the stock VAE.
A successful conversion replaces any existing output at that path.
"""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import gguf
import numpy as np
from safetensors import SafetensorError, safe_open

ARCH = "acestep-vae"
DECODER_SIZE = 206_773_504
DECODER_SHA256 = "41141656aef8e45852c492b6e0aa0b7e49a2eb6f77c99068bd129811810fa91f"
OUTPUT_NAME = "vae-DreamVAE-F32.gguf"


def decoder_names():
    """Map upstream parameter names to the names consumed by vae_ggml_load."""
    layers = {
        "conv1": "decoder.conv1",
        "conv2": "decoder.conv2",
        "final_snake": "decoder.snake1",
    }
    for block in range(5):
        src, dst = f"blocks.{block}", f"decoder.block.{block}"
        layers[f"{src}.snake1"] = f"{dst}.snake1"
        layers[f"{src}.conv_t"] = f"{dst}.conv_t1"
        for unit in (1, 2):
            for layer in ("snake1", "conv1", "snake2", "conv2"):
                layers[f"{src}.res{unit}.{layer}"] = f"{dst}.res_unit{unit}.{layer}"

    names = {}
    for src, dst in layers.items():
        if src.rsplit(".", 1)[-1].startswith("conv"):
            params = ("weight_g", "weight_v")
            if src != "conv2":  # The final convolution has no bias.
                params += ("bias",)
        else:
            params = ("alpha", "beta")
        for param in params:
            names[f"{src}.{param}"] = f"{dst}.{param}"
    return names


def add_decoder(writer, source):
    names = decoder_names()
    upstream = set(source.keys())
    missing, unmapped = names.keys() - upstream, upstream - names.keys()
    if missing or unmapped:
        raise ValueError(f"Decoder tensor mismatch. Missing: {sorted(missing)}. Unmapped: {sorted(unmapped)}")
    for name, target in names.items():
        tensor = source.get_tensor(name)
        if tensor.dtype != np.dtype("float32"):
            raise ValueError(f"Expected F32 decoder tensor {name}, got {tensor.dtype}")
        writer.add_tensor(target, tensor)


def convert(decoder_path, stock_path, output):
    config_path = decoder_path.with_name("config.json")
    if output.resolve() in {path.resolve() for path in (decoder_path, config_path, stock_path)}:
        raise ValueError("Output must differ from the input files")

    if decoder_path.stat().st_size != DECODER_SIZE:
        raise ValueError(f"Expected {DECODER_SIZE:,} bytes in {decoder_path}")
    with decoder_path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != DECODER_SHA256:
            raise ValueError(f"Unexpected SHA-256 for {decoder_path}")

    config = config_path.read_bytes().decode("utf-8")
    if not isinstance(json.loads(config), dict):
        raise ValueError(f"Expected a JSON object in {config_path}")

    stock = gguf.GGUFReader(stock_path)
    arch = stock.get_field("general.architecture")
    if arch is None or arch.contents() != ARCH or stock.endianess != gguf.GGUFEndian.LITTLE:
        raise ValueError("Expected a little-endian acestep-vae GGUF for the stock VAE")
    encoder = [t for t in stock.tensors if t.name.startswith("encoder.")]
    if len(encoder) != 183:
        raise ValueError(f"Expected 183 stock encoder tensors, found {len(encoder)}")

    # Write outside the model scan until the complete GGUF can replace the target.
    with TemporaryDirectory(dir=output.parent) as temp:
        pending = Path(temp) / OUTPUT_NAME
        writer = gguf.GGUFWriter(pending, ARCH)
        try:
            writer.add_name("DreamVAE")
            writer.add_string("acestep.config_json", config)
            with safe_open(decoder_path, framework="np") as source:
                add_decoder(writer, source)
            for tensor in encoder:
                # GGUFReader exposes BF16 as a byte array. raw_dtype preserves
                # both the GGML type and the logical shape of the original tensor.
                writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
        finally:
            writer.close()
        pending.replace(output)
    print(f"Wrote {output} ({output.stat().st_size:,} bytes)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decoder", type=Path, help="DreamVAE model.safetensors")
    parser.add_argument("stock_vae", type=Path, help="stock vae-BF16.gguf")
    parser.add_argument("--output", type=Path, help=f"defaults to {OUTPUT_NAME} beside the stock VAE")
    args = parser.parse_args()
    output = args.output or args.stock_vae.with_name(OUTPUT_NAME)
    try:
        convert(args.decoder, args.stock_vae, output)
    except (OSError, ValueError, SafetensorError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
