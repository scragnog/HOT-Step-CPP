"""Convert romananderson's Apache-2.0 AceSpecEncoderV2 to the forward-only Flash encoder GGUF."""
import argparse
import hashlib
import json
from pathlib import Path

import gguf
import numpy as np
import torch
from safetensors import safe_open

SOURCE = "https://huggingface.co/romananderson/ACE-Music-V1-Flash-utils"
VERSION = "2.0"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with safe_open(args.checkpoint, framework="pt") as source:
        config = json.loads(source.metadata()["ace_spec_encoder_config"])
        expected = dict(arch="AceSpecEncoderV2", version=VERSION, latent_dim=128,
                        seq_dim=768, seq_layers=6, seq_heads=12)
        if any(config.get(key) != value for key, value in expected.items()):
            parser.error(f"unsupported encoder geometry: {config}")

        writer = gguf.GGUFWriter(args.output, "flash-spec-encoder")
        writer.add_name("AceSpecEncoder V2 (one pass)")
        writer.add_string("general.license", "Apache-2.0")
        writer.add_string("general.source.url", SOURCE)
        writer.add_string("flash_spec_encoder.version", VERSION)
        with args.checkpoint.open("rb") as checkpoint:
            writer.add_string("flash_spec_encoder.source_sha256", hashlib.file_digest(checkpoint, "sha256").hexdigest())

        for name in source.keys():
            if name.startswith("residual_corrector.") or name.endswith(".parametrizations.weight.original0"):
                continue
            tensor = source.get_tensor(name).float()
            if name.endswith(".parametrizations.weight.original1"):
                stem = name.removesuffix(".parametrizations.weight.original1")
                gain = source.get_tensor(stem + ".parametrizations.weight.original0").float()
                # Fold in FP32, as from_pretrained does before casting conv weights for CUDA.
                tensor = torch._weight_norm(tensor, gain, 0)
                name = stem + ".weight"
            if name.endswith((".alpha", ".beta")):
                tensor = (tensor if name.endswith(".alpha") else -tensor).flatten().exp()
            elif name.endswith(".bias") and tensor.ndim == 1:
                tensor = tensor.bfloat16().float()

            if tensor.ndim > 1:
                # Match the reference CUDA weight rounding and store in the kernel's F16 format.
                array = np.ascontiguousarray(tensor.bfloat16().float().numpy(), dtype=np.float16)
            else:
                array = np.ascontiguousarray(tensor.numpy(), dtype=np.float32)
            writer.add_tensor(name, array)

        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()


if __name__ == "__main__":
    main()
