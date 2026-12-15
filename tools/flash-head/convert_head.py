"""Flash token head (train_head.py's head.pt) -> flash-token-head-<type>.gguf for ace-train flash-prepare.

  python tools/flash-head/convert_head.py <head.pt> <out.gguf> [--outtype f16|f32]

Tensor names follow convert-yue2-tok.py's tok.* layout, so the engine loads the transformer with
yue2-tok-head.h's loader; the block mix is one more tensor, flash_tok.mix (the raw logits, softmaxed
at load), and the MERT blocks it reads are the KV flash_tok.blocks (block 20 = the head-input
features, as in train_head.py). Matmul weights are stored at --outtype, everything else F32.
"""
import argparse

import gguf
import numpy as np
import torch

D, LAYERS, FF, DIN, VOCAB, WIN = 512, 8, 2048, 1024, 32768, 512


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("head")
    ap.add_argument("out")
    ap.add_argument("--outtype", choices=["f16", "f32"], default="f16")
    a = ap.parse_args()
    state = torch.load(a.head, map_location="cpu", weights_only=True)
    blocks = state.get("blocks") or [20]
    if len(blocks) > 1 and state.get("mix", "softmax") != "softmax":
        raise SystemExit(f"{a.head}: mix {state['mix']} is not supported, only softmax")
    src = {k: v.float().numpy() for k, v in state["model"].items()}
    used = set()

    w = gguf.GGUFWriter(a.out, "flash-tok")
    w.add_array("flash_tok.blocks", [int(b) for b in blocks])
    w.add_uint32("flash_tok.window", WIN)
    w.add_uint32("flash_tok.stride", 384)  # train_head.predict(): stride 384, keep each window's middle
    w.add_string("flash_tok.activation", "gelu_erf")  # autocast turns off PyTorch's fused (tanh) fast path
    w.add_uint32("flash_tok.trained_step", int(state.get("step", 0)))
    w.add_float32("flash_tok.trained_top1", float(state.get("top1", 0.0)))

    def put(name, key, shape, matmul=False):
        arr = np.ascontiguousarray(src[key].reshape(shape), dtype=np.float32)
        used.add(key)
        if matmul and a.outtype == "f16":
            w.add_tensor(name, arr.astype(np.float16))
        else:
            w.add_tensor(name, arr)

    put("tok.pos", "pos", (WIN, D))
    put("tok.inp.weight", "inp.weight", (D, DIN), True)
    put("tok.inp.bias", "inp.bias", (D,))
    for n in range(LAYERS):
        s, d = f"enc.layers.{n}", f"tok.blk.{n}"
        put(f"{d}.norm1.weight", f"{s}.norm1.weight", (D,))
        put(f"{d}.norm1.bias", f"{s}.norm1.bias", (D,))
        put(f"{d}.attn_qkv.weight", f"{s}.self_attn.in_proj_weight", (3 * D, D), True)
        put(f"{d}.attn_qkv.bias", f"{s}.self_attn.in_proj_bias", (3 * D,))
        put(f"{d}.attn_output.weight", f"{s}.self_attn.out_proj.weight", (D, D), True)
        put(f"{d}.attn_output.bias", f"{s}.self_attn.out_proj.bias", (D,))
        put(f"{d}.norm2.weight", f"{s}.norm2.weight", (D,))
        put(f"{d}.norm2.bias", f"{s}.norm2.bias", (D,))
        put(f"{d}.ffn_up.weight", f"{s}.linear1.weight", (FF, D), True)
        put(f"{d}.ffn_up.bias", f"{s}.linear1.bias", (FF,))
        put(f"{d}.ffn_down.weight", f"{s}.linear2.weight", (D, FF), True)
        put(f"{d}.ffn_down.bias", f"{s}.linear2.bias", (D,))
    put("tok.norm.weight", "norm.weight", (D,))
    put("tok.norm.bias", "norm.bias", (D,))
    put("tok.head.weight", "head.weight", (VOCAB, D), True)
    put("tok.head.bias", "head.bias", (VOCAB,))
    mix = src.get("mix", np.zeros(1, np.float32))  # one block: weight 1 after the softmax
    used.add("mix")
    if mix.shape != (len(blocks),):
        raise SystemExit(f"{a.head}: mix has {mix.shape} for blocks {blocks}")
    w.add_tensor("flash_tok.mix", np.ascontiguousarray(mix, dtype=np.float32))
    if set(src) - used:
        raise SystemExit(f"{a.head}: tensors not converted: {sorted(set(src) - used)}")
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"{a.out}: blocks {blocks}, mix {np.exp(mix) / np.exp(mix).sum()}, {a.outtype}")


if __name__ == "__main__":
    main()
