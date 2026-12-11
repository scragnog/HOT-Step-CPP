"""Gates 2 and 3 fixtures: LoRA gradients of the Flash LM from upstream's looped Transformers model.

The model is upstream's ``load_looped_model`` (stock Transformers ``Qwen3_5ForCausalLM`` with
the loop boundary), in float32 on the CPU, with every weight then replaced by the value in our
``lm.gguf``: the C++ trainer runs the GGUF, so the gates compare graphs, not converters. The
script reports how far the checkpoint and the GGUF differ before the swap.

One adapter (rank 8, alpha 16, non-zero A and B) covers every physical layer, named by GGUF
tensor. Gate 2 uses layer 0's six factors; gate 3 uses all of them. Also written:

- the forward parity of the base model against upstream's llama.cpp oracle logits;
- each gate rerun with the delta rule swapped for the float64 recurrent reference, as the
  oracle's own noise floor;
- the cosine between the exact gradient of the attention and MLP factors and the residual-only
  one, where the delta mixers pass no gradient to their input.

Usage: python lm_oracle.py <flash-dir> <out-dir>
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import gguf
import numpy as np
from safetensors.torch import save_file
import torch
import torch.nn as nn
import torch.nn.functional as F

from gdn_ref import forward as recurrent_reference

RANK, ALPHA = 8, 16
GATE2_TOKENS = 256
WINDOW = 512
PREFIX_MUSIC = 512  # music tokens in the detached prefix, after the prompt

# GGUF tensor -> (Transformers module, first row, last row) of each piece; a fused GGUF tensor
# carries one factor pair whose B rows are split across the Transformers modules.
DELTA = {
    "attn_qkv_gate": [("linear_attn.in_proj_qkv", 0, 6144), ("linear_attn.in_proj_z", 6144, 8192)],
    "ssm_beta_alpha": [("linear_attn.in_proj_b", 0, 16), ("linear_attn.in_proj_a", 16, 32)],
    "ssm_out": [("linear_attn.out_proj", None, None)],
}
ATTENTION = {
    "attn_q": [("self_attn.q_proj", None, None)],
    "attn_k": [("self_attn.k_proj", None, None)],
    "attn_v": [("self_attn.v_proj", None, None)],
    "attn_output": [("self_attn.o_proj", None, None)],
}
MLP = {
    "ffn_gate": [("mlp.gate_proj", None, None)],
    "ffn_up": [("mlp.up_proj", None, None)],
    "ffn_down": [("mlp.down_proj", None, None)],
}
LORA_ON = True


class Factor(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.lora_a = nn.Parameter(a)  # (rank, in)
        self.lora_b = nn.Parameter(b)  # (out, rank)


class LoRALinear(nn.Module):
    def __init__(self, base, factor, first, last):
        super().__init__()
        self.base, self.factor, self.rows = base, factor, slice(first, last)

    def forward(self, x):
        y = self.base(x)
        if not LORA_ON:
            return y
        return y + (ALPHA / RANK) * F.linear(F.linear(x, self.factor.lora_a), self.factor.lora_b[self.rows])


def gguf_block(physical):
    """Our GGUF stores layers 0-15 in place and the suffix after three core visits."""
    return physical if physical < 16 else physical + 16


def decoder(model, logical):
    layer = model.model.layers[logical]
    return getattr(layer, "layer", layer)  # unwrap the loop boundary


def adopt_gguf(model, layout, path):
    """Copy every weight from the GGUF; return the worst relative difference per tensor kind."""
    tensors = {t.name: t for t in gguf.GGUFReader(path).tensors}
    worst = {}

    def get(name):
        return torch.from_numpy(np.array(tensors[name].data, dtype=np.float32))

    def put(param, name, value, before=None):
        value = value.reshape(param.shape)
        reference = param.detach() if before is None else before(param.detach())
        kind = name.split(".")[2] if name.startswith("blk.") else name
        diff = float((reference - (value if before is None else get(name).reshape(reference.shape))).abs().max())
        scale = float(get(name).abs().max()) or 1.0
        worst[kind] = max(worst.get(kind, 0.0), diff / scale)
        with torch.no_grad():
            param.copy_(value)

    put(model.model.embed_tokens.weight, "token_embd.weight", get("token_embd.weight"))
    put(model.model.norm.weight, "output_norm.weight", get("output_norm.weight") - 1, lambda w: w + 1)
    loop = model.loop_injection
    for buffer, name in (("projection", "loop.projection"), ("scale", "loop.scale"), ("decay", "loop.decay"),
                         ("initial_state", "loop.initial_state")):
        put(getattr(loop, buffer), name, get(name))
    for physical in sorted(set(layout)):
        layer, b = decoder(model, layout.index(physical)), f"blk.{gguf_block(physical)}"
        put(layer.input_layernorm.weight, f"{b}.attn_norm.weight", get(f"{b}.attn_norm.weight") - 1, lambda w: w + 1)
        put(layer.post_attention_layernorm.weight, f"{b}.post_attention_norm.weight",
            get(f"{b}.post_attention_norm.weight") - 1, lambda w: w + 1)
        for name, module in (("ffn_gate", "gate_proj"), ("ffn_up", "up_proj"), ("ffn_down", "down_proj")):
            put(getattr(layer.mlp, module).weight, f"{b}.{name}.weight", get(f"{b}.{name}.weight"))
        if hasattr(layer, "linear_attn"):
            la = layer.linear_attn
            qkvz, ba = get(f"{b}.attn_qkv_gate.weight"), get(f"{b}.ssm_beta_alpha.weight")
            fused = lambda first, second: lambda _: torch.cat([first.detach(), second.detach()])  # noqa: E731
            put(la.in_proj_qkv.weight, f"{b}.attn_qkv_gate.weight", qkvz[:6144],
                fused(la.in_proj_qkv.weight, la.in_proj_z.weight))
            put(la.in_proj_z.weight, f"{b}.attn_qkv_gate.weight", qkvz[6144:],
                fused(la.in_proj_qkv.weight, la.in_proj_z.weight))
            put(la.in_proj_b.weight, f"{b}.ssm_beta_alpha.weight", ba[:16], fused(la.in_proj_b.weight, la.in_proj_a.weight))
            put(la.in_proj_a.weight, f"{b}.ssm_beta_alpha.weight", ba[16:], fused(la.in_proj_b.weight, la.in_proj_a.weight))
            put(la.conv1d.weight, f"{b}.ssm_conv1d.weight", get(f"{b}.ssm_conv1d.weight"))
            put(la.dt_bias, f"{b}.ssm_dt.bias", get(f"{b}.ssm_dt.bias"))
            put(la.A_log, f"{b}.ssm_a", torch.log(-get(f"{b}.ssm_a")), lambda w: -w.exp())
            put(la.norm.weight, f"{b}.ssm_norm.weight", get(f"{b}.ssm_norm.weight"))
            put(la.out_proj.weight, f"{b}.ssm_out.weight", get(f"{b}.ssm_out.weight"))
        else:
            sa = layer.self_attn
            for name, module in (("attn_q", "q_proj"), ("attn_k", "k_proj"), ("attn_v", "v_proj"),
                                 ("attn_output", "o_proj")):
                put(getattr(sa, module).weight, f"{b}.{name}.weight", get(f"{b}.{name}.weight"))
            put(sa.q_norm.weight, f"{b}.attn_q_norm.weight", get(f"{b}.attn_q_norm.weight") - 1, lambda w: w + 1)
            put(sa.k_norm.weight, f"{b}.attn_k_norm.weight", get(f"{b}.attn_k_norm.weight") - 1, lambda w: w + 1)
    return worst


def install_lora(model, layout, seed):
    """One factor pair per physical layer and GGUF tensor, shared by every visit of that layer."""
    gen = torch.Generator().manual_seed(seed)
    factors = {}
    for logical, physical in enumerate(layout):
        layer = decoder(model, logical)
        kinds = (DELTA if hasattr(layer, "linear_attn") else ATTENTION) | MLP
        for tensor, pieces in kinds.items():
            name = f"blk.{gguf_block(physical)}.{tensor}"
            bases = [layer.get_submodule(path) for path, _, _ in pieces]
            if name not in factors:
                fan_in = bases[0].in_features
                rows = sum(base.out_features for base in bases)
                factors[name] = Factor(torch.randn(RANK, fan_in, generator=gen) / fan_in**0.5,
                                       torch.randn(rows, RANK, generator=gen) * 0.01 / RANK**0.5)
            for (path, first, last), base in zip(pieces, bases):
                parent, _, leaf = path.rpartition(".")
                setattr(layer.get_submodule(parent), leaf, LoRALinear(base, factors[name], first, last))
    return factors


def patch_transformers():
    """Let the window's backward see the prefix state: Transformers copies new recurrent states
    into the cached tensor in place, which autograd rejects once the old value was used."""
    from transformers import cache_utils

    def update_recurrent_state(self, recurrent_states, state_idx=0, **kwargs):
        if not self.is_recurrent_states_initialized[state_idx]:
            self.lazy_initialization(recurrent_states=recurrent_states, state_idx=state_idx)
        self.recurrent_states[state_idx] = recurrent_states
        return recurrent_states

    cache_utils.LinearAttentionLayer.update_recurrent_state = update_recurrent_state


def use_reference_rule(enabled):
    """Swap Transformers' chunked delta rule for the float64 recurrent reference, or back."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m

    if not hasattr(use_reference_rule, "chunk"):
        use_reference_rule.chunk = m.torch_chunk_gated_delta_rule

    def reference(query, key, value, g, beta, initial_state=None, output_final_state=False,
                  use_qk_l2norm_in_kernel=False, **kwargs):
        dtype = query.dtype
        if use_qk_l2norm_in_kernel:
            query, key = m.l2norm(query.float(), dim=-1, eps=1e-6), m.l2norm(key.float(), dim=-1, eps=1e-6)
        q, k, v, gg, bb = (x[0].double() for x in (query, key, value, g, beta))
        s0 = torch.zeros(q.shape[1], q.shape[2], v.shape[2], dtype=torch.float64) if initial_state is None \
            else initial_state[0].double()
        o, s = recurrent_reference(q, k, v, gg, bb, s0)
        return o[None].to(dtype), s[None].float()

    m.torch_chunk_gated_delta_rule = reference if enabled else use_reference_rule.chunk


def residual_only(model, enabled, handles=[]):  # noqa: B006
    """Detach every delta mixer's input, so gradient passes those layers on the residual path only."""
    while handles:
        handles.pop().remove()
    if enabled:
        for module in model.modules():
            if type(module).__name__ == "Qwen3_5GatedDeltaNet":
                handles.append(module.register_forward_pre_hook(
                    lambda _, args, kwargs: (args, {**kwargs, "hidden_states": kwargs["hidden_states"].detach()}),
                    with_kwargs=True))


def grads(factors, names=None):
    out = {}
    for name, factor in factors.items():
        if names is None or name in names:
            out[f"{name}.lora_a"] = factor.lora_a.grad.detach().clone()
            out[f"{name}.lora_b"] = factor.lora_b.grad.detach().clone()
    return out


def zero(factors):
    for factor in factors.values():
        factor.lora_a.grad = factor.lora_b.grad = None


def cosine(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return float(a @ b / (a.norm() * b.norm()))


def rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm())


def compare(test, ref):
    per = {name: (cosine(test[name], ref[name]), rel(test[name], ref[name])) for name in ref}
    flat = lambda d: torch.cat([d[n].double().flatten() for n in sorted(ref)])  # noqa: E731
    cos = sorted(c for c, _ in per.values())
    return {"global_cosine": cosine(flat(test), flat(ref)), "min_cosine": cos[0], "median_cosine": cos[len(cos) // 2],
            "max_rel_l2": max(r for _, r in per.values()), "worst": min(per, key=lambda n: per[n][0])}


def gate2(model, factors, tokens, out):
    """Layer 0 (delta net plus MLP) alone, from position 0, loss = sum(y * dY)."""
    layer = decoder(model, 0)
    names = [n for n in factors if n.startswith("blk.0.")]
    gen = torch.Generator().manual_seed(2)
    d_y = torch.randn(1, len(tokens), model.config.hidden_size, generator=gen)
    positions = torch.arange(len(tokens))[None]
    x0 = model.model.embed_tokens(torch.tensor(tokens)[None]).detach()

    def run():
        zero(factors)
        x = x0.clone().requires_grad_()
        y = layer(x, position_embeddings=model.model.rotary_emb(x, positions[None].expand(3, 1, -1)),
                  attention_mask=None, position_ids=positions, past_key_values=None)
        loss = (y * d_y).sum()
        loss.backward()
        return y.detach(), float(loss.detach()), x.grad.detach().clone(), grads(factors, names)

    y, loss, dx, g = run()
    use_reference_rule(True)
    y_ref, _, dx_ref, g_ref = run()
    use_reference_rule(False)
    out.mkdir(parents=True, exist_ok=True)
    np.asarray(tokens, dtype=np.int32).tofile(out / "tokens.i32")
    for name, tensor in (("x", x0), ("dY", d_y), ("y", y), ("dx", dx)):
        tensor.float().contiguous().numpy().tofile(out / f"{name}.f32")
    save_file(g, out / "grads.safetensors")
    noise = compare(g, g_ref) | {"y_rel_l2": rel(y, y_ref), "dx_rel_l2": rel(dx, dx_ref)}
    meta = {"layer": {"physical": 0, "gguf_block": 0}, "tokens": len(tokens), "loss": loss, "factors": names,
            "chunk_vs_f64_recurrent_rule": noise}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def gate3(model, config, factors, sequence, prefix_len, oracle_rows, out):
    """Depth 2, the whole model: a no-grad prefix, then a 512-token window with mean cross-entropy."""
    from transformers import DynamicCache

    global LORA_ON
    window = torch.tensor(sequence[prefix_len : prefix_len + WINDOW])[None]
    targets = torch.tensor(sequence[prefix_len + 1 : prefix_len + WINDOW + 1])
    prefix = torch.tensor(sequence[:prefix_len])[None]

    def run(backward=True, hidden=False):
        zero(factors)
        cache = DynamicCache(config=config)
        with torch.no_grad():
            model(input_ids=prefix, past_key_values=cache, use_cache=True, logits_to_keep=1,
                  position_ids=torch.arange(prefix_len)[None])
        states = {}
        if hidden:
            for i, layer in enumerate(cache.layers):
                if hasattr(layer, "recurrent_states"):
                    states[f"layer{i}.conv"] = layer.conv_states[0][0].clone()
                    states[f"layer{i}.ssm"] = layer.recurrent_states[0][0].clone()
                else:
                    states[f"layer{i}.k"], states[f"layer{i}.v"] = layer.keys[0].clone(), layer.values[0].clone()
        with torch.enable_grad() if backward else torch.no_grad():
            result = model(input_ids=window, past_key_values=cache, use_cache=True, output_hidden_states=hidden,
                           position_ids=torch.arange(prefix_len, prefix_len + WINDOW)[None])
            logits = result.logits[0].float()
            loss = F.cross_entropy(logits, targets)
            if backward:
                loss.backward()
        extra = torch.stack([h[0] for h in result.hidden_states]).detach() if hidden else None
        return float(loss.detach()), logits.detach(), extra, states

    timings = {}
    started = time.perf_counter()
    loss, logits, hidden, states = run(hidden=True)
    timings["exact_s"] = time.perf_counter() - started
    exact = grads(factors)

    residual_only(model, True)
    run()
    residual_only(model, False)
    residual = grads(factors)
    kept = [n for n in exact if not n.split(".")[2].startswith(("attn_qkv_gate", "ssm_"))]
    deltas = sorted({n.rsplit(".", 1)[0] for n in exact} - {n.rsplit(".", 1)[0] for n in kept})
    residual_report = compare({n: residual[n] for n in kept}, {n: exact[n] for n in kept})
    for kind in ("attn_", "ffn_"):
        names = [n for n in kept if n.split(".")[2].startswith(kind)]
        residual_report[f"global_cosine_{kind.rstrip('_')}"] = compare({n: residual[n] for n in names},
                                                                       {n: exact[n] for n in names})["global_cosine"]

    use_reference_rule(True)
    started = time.perf_counter()
    loss_ref, _, _, _ = run()
    timings["reference_rule_s"] = time.perf_counter() - started
    use_reference_rule(False)
    noise = compare(grads(factors), exact) | {"loss_abs_diff": abs(loss_ref - loss)}

    LORA_ON = False
    base_loss, base_logits, _, _ = run(backward=False)
    LORA_ON = True
    first, width, rows, table = oracle_rows
    ours = base_logits[:, first : first + width]
    parity = {
        "rows": [int(r) for r in (rows[0], rows[-1])],
        "rel_l2": rel(ours, table),
        "max_abs": float((ours - table).abs().max()),
        "argmax_agreement": float((ours.argmax(-1) == table.argmax(-1)).double().mean()),
        "base_loss": base_loss,
    }

    out.mkdir(parents=True, exist_ok=True)
    np.asarray(sequence[: prefix_len + WINDOW + 1], dtype=np.int32).tofile(out / "tokens.i32")
    hidden.float().contiguous().numpy().tofile(out / "hidden.f32")
    save_file(exact, out / "grads.safetensors")
    save_file(residual, out / "grads_residual_only.safetensors")
    save_file({k: v.contiguous() for k, v in states.items()}, out / "prefix_states.safetensors")
    meta = {
        "depth": 2, "prefix_tokens": prefix_len, "window_tokens": WINDOW, "loss": loss,
        "loss_definition": "mean cross-entropy over the full 280845-row tied head, window positions predicting the next token",
        "hidden_shape": list(hidden.shape), "factors": len(factors), "delta_mixer_factors": deltas,
        "base_forward_vs_llamacpp_oracle": parity,
        "chunk_vs_f64_recurrent_rule": noise,
        "residual_only_vs_exact": residual_report,
        "timings": timings,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flash", type=Path, help="hotstep-1500-flash directory (source/, assets/, gguf/, fixtures/)")
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    os.environ["ACEMUSIC_LOOP_DEPTH"] = "2"  # upstream reads the depth from here; the fixtures are depth 2
    sys.path.insert(0, str(args.flash / "source"))
    from acemusic.backend.pytorch.lm_transformers import load_looped_model, logical_layout

    patch_transformers()
    started = time.perf_counter()
    model, config = load_looped_model(args.flash / "assets/lm", device="cpu", dtype=torch.float32)
    layout = list(logical_layout(2))
    if not config.num_hidden_layers == len(model.model.layers) == len(layout) == 32:
        raise RuntimeError(f"expected the 32-layer depth-2 loop, got {config.num_hidden_layers} layers")
    weight_diff = adopt_gguf(model, layout, args.flash / "gguf/lm.gguf")
    factors = install_lora(model, layout, seed=3)
    print(f"model ready in {time.perf_counter() - started:.0f} s; checkpoint vs GGUF: {json.dumps(weight_diff)}")

    song = json.loads((args.flash / "fixtures/song/lm.json").read_text())
    call = next(c for c in song["sampling_calls"] if c["stage"] == "music")
    sequence = call["prompt_ids"] + call["history_ids"] + call["generated_ids"]
    music_start = len(call["prompt_ids"]) + len(call["history_ids"])
    prefix_len = music_start + PREFIX_MUSIC

    # Upstream's llama.cpp oracle logits for the same song: row r follows music token r - 1.
    depth2 = json.loads((args.flash / "fixtures/logits/d2.json").read_text())
    index = next(i for i, e in enumerate(depth2) if e["stage"] == "music")
    entry = depth2[index]
    table = np.memmap(args.flash / "fixtures/logits" / entry["logits"], dtype=np.float32, mode="r").reshape(-1, entry["width"])
    rows = np.arange(prefix_len, prefix_len + WINDOW) + 1 - music_start
    oracle = (entry["first_id"], entry["width"], rows, torch.from_numpy(np.array(table[rows])))

    adapter = {}
    for name, factor in factors.items():
        adapter[f"{name}.lora_a"], adapter[f"{name}.lora_b"] = factor.lora_a.detach(), factor.lora_b.detach()
    args.out.mkdir(parents=True, exist_ok=True)
    save_file(adapter, args.out / "adapter.safetensors", metadata={"rank": str(RANK), "alpha": str(ALPHA)})
    (args.out / "weights.json").write_text(json.dumps({"checkpoint_vs_gguf_max_rel": weight_diff}, indent=2))

    half = GATE2_TOKENS // 2
    meta2 = gate2(model, factors, sequence[music_start - half : music_start + half], args.out / "gate2")
    print("gate 2:", json.dumps(meta2["chunk_vs_f64_recurrent_rule"]))
    meta3 = gate3(model, config, factors, sequence, prefix_len, oracle, args.out / "gate3")
    for key in ("base_forward_vs_llamacpp_oracle", "chunk_vs_f64_recurrent_rule", "residual_only_vs_exact", "timings"):
        print(f"gate 3 {key}:", json.dumps(meta3[key]))


if __name__ == "__main__":
    main()
