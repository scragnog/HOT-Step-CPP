# ACE Music v1 Flash, upstream dd00bae, Apache License 2.0.
# https://github.com/ACE-Music/ACE-Music-V1-Flash
"""Convert the DiT's release weights to the GGUF file the C++ DiT loads.

Input: the release directory (``weights.safetensors`` in bfloat16, ``config.json``).

The file holds three towers of Qwen3.5 layers (``backbone``, ``prompt``, ``lyric``) and the
projections around the backbone. Values are stored the way the C++ graph uses them:

- matrices of linear layers as float16, every other tensor as float32;
- the zero-centred RMS norm weights as ``1 + weight``, which is what the layer multiplies by;
- the decay of a gated delta layer as ``-exp(A_log)``;
- the input projection split into the part applied to the noisy latent (``proj_in.target``)
  and the part applied to the source latent, mask and time embeddings (``proj_in.static``);
- the output projection, a transposed 1x1 convolution in the checkpoint, as the matrix of the
  equal linear layer.

The unconditional text embeddings are left out, so that guidance needed no new DiT files. With
``--null-embeds`` the script writes only those two, to the small file that guidance above 1 reads
(``flash-dit-null-embeds.gguf``). They are the same for every DiT quant.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


# Also support running the converter directly from a source checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def open_safetensors(path):
    """Return ``get(name) -> float32 array`` over a safetensors file, without loading it."""
    with open(path, "rb") as file:
        length = int.from_bytes(file.read(8), "little")
        header = json.loads(file.read(length))
    data = np.memmap(path, mode="r", offset=8 + length)

    def get(name):
        info = header[name]
        start, end = info["data_offsets"]
        if info["dtype"] == "BF16":
            # bfloat16 is the upper half of the float32 with the same value.
            values = (np.frombuffer(data[start:end], np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            values = np.frombuffer(data[start:end], np.float32)
        return values.reshape(info["shape"])

    return get, [name for name in header if name != "__metadata__"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dit", type=Path, required=True, help="release directory of the DiT")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--null-embeds", action="store_true", help="write only the unconditional text embeddings")
    args = parser.parse_args()

    if args.null_embeds:
        import gguf

        get, _ = open_safetensors(args.dit / "weights.safetensors")
        writer = gguf.GGUFWriter(str(args.out), "ace-music-flash-dit-null")
        for name in ("prompt_null_emb", "lyrics_null_emb"):
            data = get(name).reshape(-1)
            if not np.isfinite(data).all():
                parser.error(f"Nonfinite values in {name}")
            writer.add_tensor(name, np.ascontiguousarray(data, np.float32))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        print(json.dumps({"out": str(args.out), "bytes": args.out.stat().st_size}))
        return

    from acemusic.dit_refiner import refiner_digest

    try:
        get, names = open_safetensors(args.dit / "weights.safetensors")
        digest = refiner_digest(args.dit / "weights.safetensors")
    except ValueError as exc:
        parser.error(str(exc))
    import gguf

    config = json.loads((args.dit / "config.json").read_text())
    writer = gguf.GGUFWriter(str(args.out), "ace-music-flash-dit")
    writer.add_string("dit.refiner.sha256", digest)
    for index in range(18, 24):
        for field in ("refiner_key", "refiner_value", "refiner_scale"):
            data = get(f"model.transformer.layers.{index}.{field}")
            if not np.isfinite(data).all():
                parser.error(f"Nonfinite refiner buffer at layer {index}: {field}")
            # Keep the exact BF16 values in F32. GGUF represents the scalar as one element.
            writer.add_tensor(f"backbone.layer.{index}.{field}", np.ascontiguousarray(data, np.float32))
    rounded = 0

    def matrix(name, values):
        """A linear layer's weight, float16. Counts the values float16 cannot hold exactly."""
        nonlocal rounded
        half = values.astype(np.float16)
        rounded += int(np.count_nonzero(half.astype(np.float32) != values))
        writer.add_tensor(name, half)

    def plain(name, values):
        writer.add_tensor(name, np.ascontiguousarray(values, np.float32))

    def tower(target, source, norm, spec):
        """One stack of Qwen3.5 layers and its final norm."""
        for key in (
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "linear_num_value_heads",
            "linear_key_head_dim",
            "linear_conv_kernel_dim",
        ):
            writer.add_uint32(f"dit.{target}.{key}", spec[key])
        rope = spec["rope_parameters"]
        writer.add_float32(f"dit.{target}.rope_theta", rope["rope_theta"])
        writer.add_uint32(f"dit.{target}.rope_dimensions", int(spec["head_dim"] * rope["partial_rotary_factor"]))
        writer.add_float32(f"dit.{target}.rms_norm_eps", spec["rms_norm_eps"])
        for index in range(spec["num_hidden_layers"]):
            layer, to = f"{source}layers.{index}.", f"{target}.layer.{index}."
            plain(to + "norm1", 1 + get(layer + "input_layernorm.weight"))
            plain(to + "norm2", 1 + get(layer + "post_attention_layernorm.weight"))
            for name in ("gate", "up", "down"):
                matrix(to + f"mlp.{name}", get(layer + f"mlp.{name}_proj.weight"))
            if layer + "self_attn.q_proj.weight" in names:
                for name in ("q", "k", "v", "o"):
                    matrix(to + f"attn.{name}", get(layer + f"self_attn.{name}_proj.weight"))
                plain(to + "attn.q_norm", 1 + get(layer + "self_attn.q_norm.weight"))
                plain(to + "attn.k_norm", 1 + get(layer + "self_attn.k_norm.weight"))
            else:
                gdn = layer + "linear_attn."
                for name in ("qkv", "z", "a", "b"):
                    matrix(to + f"gdn.{name}", get(gdn + f"in_proj_{name}.weight"))
                matrix(to + "gdn.out", get(gdn + "out_proj.weight"))
                plain(to + "gdn.conv", get(gdn + "conv1d.weight")[:, 0].T)  # [taps, channels]
                plain(to + "gdn.dt_bias", get(gdn + "dt_bias"))
                plain(to + "gdn.decay", -np.exp(get(gdn + "A_log")))
                plain(to + "gdn.norm", get(gdn + "norm.weight"))
        plain(f"{target}.norm", 1 + get(norm))

    tower("backbone", "model.transformer.", "model.final_norm.weight", config["tower"])
    for target, source in (("prompt", "prompt_encoder"), ("lyric", "lyrics_encoder")):
        tower(target, f"{source}.transformer.", f"{source}.norm.weight", config["text_tower"])
        # Looked up on the host, one row per token.
        matrix(f"{target}.embed", get(f"{source}.embed_tokens.weight"))
    writer.add_float32("dit.shift", config["sampler"]["shift"])

    hidden = config["tower"]["hidden_size"]
    for name in ("target_proj", "src_proj", "prompt_proj", "lyric_proj", "flow_head", "t_embed.mlp.0", "t_embed.mlp.2"):
        matrix(f"{name}.weight", get(f"model.{name}.weight"))
        plain(f"{name}.bias", get(f"model.{name}.bias"))
    proj_in = get("model.proj_in.weight")[:, :, 0]
    matrix("proj_in.target", proj_in[:, :hidden])
    matrix("proj_in.static", proj_in[:, hidden:])
    plain("proj_in.bias", get("model.proj_in.bias"))
    matrix("proj_out.weight", get("model.proj_out.weight")[:, :, 0].T)
    plain("proj_out.bias", get("model.proj_out.bias"))
    plain("mask_embed", get("model.embeddings.mask_embed.weight"))
    plain("time_embed", get("model.embeddings.time_embed.weight"))
    plain("ace_music_token_embed", get("model.embeddings.ace_music_token_embed.weight"))
    matrix("ace_music_token_proj", get("model.embeddings.ace_music_token_proj.weight"))
    plain("null_vocal", get("model.vocal_ref_encoder.null_token").reshape(-1))
    plain("silence", get("silence_latents")[0])

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(json.dumps({"out": str(args.out), "bytes": args.out.stat().st_size, "values_rounded_by_float16": rounded}))


if __name__ == "__main__":
    main()
