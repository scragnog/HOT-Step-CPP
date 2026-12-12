"""Gates 2 and 3 fixtures for Flash DiT LoRA training, from upstream's PyTorch DiT.

The model is upstream's ``AceMusicFlashDiT`` (``FlowText2Music`` on Transformers' Qwen3.5 layers),
in float32 on the CPU, with every weight then replaced by the value in our ``dit.gguf``: the C++
trainer runs the GGUF, so the gates compare graphs, not converters. The delta rule is
Transformers' torch fallback (``torch_chunk_gated_delta_rule``); fla is not installed, and the
script fails if anything else is in place.

One adapter (rank 8, alpha 16, non-zero A and B) covers every matrix of the 24 backbone layers,
named by GGUF tensor. The text towers and the projections around the backbone stay frozen.

Training recipe (Architect, HOTSTEP-1510): x_t = (1 - t) x0 + t eps, target eps - x0, one
conditional evaluation, conditions built as inference builds them (silence source, mask, a time
mark every fifth frame, null vocal, a 768-frame window). Loss = mean squared error over the
window's frames and channels.

- Gate 2: single backbone layers (forward delta, reversed delta, and both refiner kinds) on 256
  rows of the gate 3 sequence, loss = sum(y * dY).
- Gate 3: the whole backbone on one corpus song's first 768-frame window at a fixed t.

Each gate is rerun with the delta rule swapped for the float64 recurrent reference, as the
oracle's own noise floor.

Usage: python dit_oracle.py <flash-dir> <corpus-dir> <out-dir> [--song fc01984]
"""

import argparse
import json
from pathlib import Path
import sys
import time

import gguf
import numpy as np
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

import lm_oracle
from lm_oracle import Factor, LoRALinear, compare, grads, rel, use_reference_rule, zero

RANK, ALPHA = lm_oracle.RANK, lm_oracle.ALPHA
WINDOW = 768
TIME = 0.65
GATE2_ROWS, GATE2_TEXT = 256, 32  # rows per layer test, of which the first 32 are text and prefix
# Backbone layers for gate 2: a forward delta layer, a reversed one, and the two refiner kinds
# (a reversed delta layer and an attention layer, both reading the refiner on audio rows).
GATE2_LAYERS = {16: "delta forward", 17: "delta reversed", 21: "delta reversed + refiner", 23: "attention + refiner"}

# GGUF tensor -> Transformers module in a backbone layer.
DELTA = {"gdn.qkv": "linear_attn.in_proj_qkv", "gdn.z": "linear_attn.in_proj_z", "gdn.a": "linear_attn.in_proj_a",
         "gdn.b": "linear_attn.in_proj_b", "gdn.out": "linear_attn.out_proj"}
ATTENTION = {"attn.q": "self_attn.q_proj", "attn.k": "self_attn.k_proj", "attn.v": "self_attn.v_proj",
             "attn.o": "self_attn.o_proj"}
MLP = {"mlp.gate": "mlp.gate_proj", "mlp.up": "mlp.up_proj", "mlp.down": "mlp.down_proj"}


def adopt_gguf(dit, path):
    """Copy every weight from the GGUF; return the worst relative difference per tensor kind."""
    tensors = {t.name: t for t in gguf.GGUFReader(path).tensors}
    used, worst = set(), {}

    def put(param, name, value):
        value = torch.from_numpy(np.array(value, dtype=np.float32)).reshape(param.shape)
        kind = ".".join(p for p in name.split(".") if not p.isdigit() and p != "layer")
        scale = float(value.abs().max()) or 1.0
        worst[kind] = max(worst.get(kind, 0.0), float((param.detach().float() - value).abs().max()) / scale)
        # Swap the storage: a float32 checkpoint tensor (refiner_scale) still sits on upstream's
        # read-only file mapping, and writing into it is an access violation.
        param.data = value

    def get(name):
        used.add(name)
        return np.array(tensors[name].data, dtype=np.float32)

    model = dit.model
    towers = {"backbone": model.transformer, "prompt": dit.encoders["prompt"][1], "lyric": dit.encoders["lyric"][1]}
    for target, tower in towers.items():
        for i, layer in enumerate(tower.layers):
            p = f"{target}.layer.{i}."
            put(layer.input_layernorm.weight, p + "norm1", get(p + "norm1") - 1)
            put(layer.post_attention_layernorm.weight, p + "norm2", get(p + "norm2") - 1)
            for gguf_name, module in MLP.items():
                put(layer.get_submodule(module).weight, p + gguf_name, get(p + gguf_name))
            if hasattr(layer, "self_attn"):
                for gguf_name, module in ATTENTION.items():
                    put(layer.get_submodule(module).weight, p + gguf_name, get(p + gguf_name))
                put(layer.self_attn.q_norm.weight, p + "attn.q_norm", get(p + "attn.q_norm") - 1)
                put(layer.self_attn.k_norm.weight, p + "attn.k_norm", get(p + "attn.k_norm") - 1)
            else:
                la = layer.linear_attn
                for gguf_name, module in DELTA.items():
                    put(layer.get_submodule(module).weight, p + gguf_name, get(p + gguf_name))
                put(la.conv1d.weight, p + "gdn.conv", get(p + "gdn.conv").T)  # stored [taps, channels]
                put(la.dt_bias, p + "gdn.dt_bias", get(p + "gdn.dt_bias"))
                put(la.A_log, p + "gdn.decay", np.log(-get(p + "gdn.decay")))
                put(la.norm.weight, p + "gdn.norm", get(p + "gdn.norm"))
            if target == "backbone" and 18 <= i < 24:
                for field in ("refiner_key", "refiner_value", "refiner_scale"):
                    put(getattr(layer, field), p + field, get(p + field))
        put(tower.norm.weight, f"{target}.norm", get(f"{target}.norm") - 1)
    for name in ("prompt", "lyric"):
        put(dit.encoders[name][0].weight, f"{name}.embed", get(f"{name}.embed"))
    for name in ("target_proj", "src_proj", "prompt_proj", "lyric_proj", "flow_head"):
        put(getattr(model, name).weight, f"{name}.weight", get(f"{name}.weight"))
        put(getattr(model, name).bias, f"{name}.bias", get(f"{name}.bias"))
    for index in (0, 2):
        put(model.t_embed.mlp[index].weight, f"t_embed.mlp.{index}.weight", get(f"t_embed.mlp.{index}.weight"))
        put(model.t_embed.mlp[index].bias, f"t_embed.mlp.{index}.bias", get(f"t_embed.mlp.{index}.bias"))
    hidden = model.proj_in.weight.shape[0]
    put(model.proj_in.weight, "proj_in", np.concatenate([get("proj_in.target"), get("proj_in.static")], 1)[:, :, None])
    put(model.proj_in.bias, "proj_in.bias", get("proj_in.bias"))
    put(model.proj_out.weight, "proj_out.weight", get("proj_out.weight").T[:, :, None])
    put(model.proj_out.bias, "proj_out.bias", get("proj_out.bias"))
    emb = model.embeddings
    for name in ("mask_embed", "time_embed", "ace_music_token_embed"):
        put(getattr(emb, name).weight, name, get(name))
    put(emb.ace_music_token_proj.weight, "ace_music_token_proj", get("ace_music_token_proj"))
    put(model.vocal_ref_encoder.null_token, "null_vocal", get("null_vocal"))
    put(dit.silence, "silence", get("silence"))
    missing = set(tensors) - used
    if missing:
        raise RuntimeError(f"GGUF tensors the oracle did not adopt: {sorted(missing)[:8]}")
    assert hidden == 2048
    return worst


def install_lora(backbone, seed):
    """One factor pair per backbone matrix, named by GGUF tensor."""
    gen = torch.Generator().manual_seed(seed)
    factors = {}
    for i, layer in enumerate(backbone.layers):
        kinds = (DELTA if hasattr(layer, "linear_attn") else ATTENTION) | MLP
        for tensor, path in kinds.items():
            base = layer.get_submodule(path)
            factor = Factor(torch.randn(RANK, base.in_features, generator=gen) / base.in_features**0.5,
                            torch.randn(base.out_features, RANK, generator=gen) * 0.01 / RANK**0.5)
            factors[f"backbone.layer.{i}.{tensor}"] = factor
            parent, _, leaf = path.rpartition(".")
            setattr(layer.get_submodule(parent), leaf, LoRALinear(base, factor, None, None))
    return factors


def patch_refiner_query():
    """Upstream recovers a delta layer's refiner query from the base qkv weight alone. With an
    adapter the layer's own query includes the adapter, and that is what the C++ graph reads
    (the post-SiLU query channels of the adapted projection), so take it from the module."""
    from acemusic.backend.pytorch import dit_tower

    def gdn_with_query(mixer, hidden):
        output = mixer(hidden)
        width = mixer.key_dim
        projected = mixer.in_proj_qkv(hidden)[..., :width].transpose(1, 2)
        conv = mixer.conv1d
        assert conv.bias is None
        q = F.conv1d(projected, conv.weight[:width], None, padding=conv.padding, groups=width)
        q = F.silu(q[..., : hidden.shape[1]])
        return output, q.transpose(1, 2).reshape(*hidden.shape[:2], -1, mixer.head_k_dim)

    assert dit_tower.qwen.causal_conv1d_fn is None or "modeling_qwen3_5" in dit_tower.kernel_name(
        dit_tower.qwen.causal_conv1d_fn)
    dit_tower._gdn_with_query = gdn_with_query


def layer_forward(tower, index, hidden, positions, reverse, audio_start):
    """One iteration of upstream's ``Tower.forward``, for a single layer."""
    from acemusic.backend.pytorch import dit_tower

    layer = tower.layers[index]
    if tower.has_refiner and index >= 18:
        direction = reverse if index % 2 and hasattr(layer, "linear_attn") else None
        return dit_tower._refiner_layer(layer, hidden, positions, None, direction, audio_start, tower.attention)
    if hasattr(layer, "self_attn"):
        return layer(hidden, position_embeddings=positions, attention_mask=None)
    if index % 2:
        return layer(hidden[:, reverse], position_embeddings=positions)[:, reverse]
    return layer(hidden, position_embeddings=positions)


def encode_text(dit, entry):
    """The two text conditions, as the C++ pipeline builds them from a corpus song's plan."""
    from acemusic.lm.conditions import Condition, format_condition

    condition = Condition(caption=entry["plan_caption"], lyrics=entry["lyrics"],
                          duration_seconds=entry["plan_duration"], bpm=entry["plan_bpm"] or None,
                          timesignature=entry["plan_timesig"] or None, keyscale=entry["plan_key"] or None,
                          vocal_language=entry["plan_language"])
    texts, ids, hidden = format_condition(condition), {}, {}
    for name, text, limit in zip(("prompt", "lyric"), texts, (512, 2048)):
        ids[name] = dit.tokenizer(text, add_special_tokens=False, truncation=True, max_length=limit,
                                  return_tensors="pt").input_ids
        embed, tower = dit.encoders[name]
        with torch.no_grad():
            tokens = embed(ids[name])
            hidden[name] = tower(tokens, tower.positions(ids[name].shape[1], tokens.dtype))
    return texts, ids, hidden


def capture_backbone(model):
    """Record the backbone's input and output on the next forward."""
    seen = {}

    def hook(module, args, kwargs, output):
        seen.update(packed=args[0].detach(), positions=args[1], reverse=kwargs["reverse"],
                    audio_start=kwargs["audio_start"], output=output.detach())

    handle = model.transformer.register_forward_hook(hook, with_kwargs=True)
    return seen, handle


def write_f32(path, tensor):
    tensor.detach().float().contiguous().numpy().tofile(path)


def gate2(tower, factors, seen, out):
    """Each chosen layer alone on 256 rows of the gate 3 sequence, loss = sum(y * dY)."""
    start = seen["audio_start"] - GATE2_TEXT
    reverse = torch.arange(GATE2_ROWS).flip(0)
    positions = tower.positions(GATE2_ROWS, torch.float32)
    inputs = seen["layer_inputs"]
    report = {}
    for index, kind in GATE2_LAYERS.items():
        names = [n for n in factors if n.startswith(f"backbone.layer.{index}.")]
        x0 = inputs[index][:, start : start + GATE2_ROWS].clone()
        d_y = torch.randn(x0.shape, generator=torch.Generator().manual_seed(100 + index))

        def run():
            zero(factors)
            x = x0.clone().requires_grad_()
            y = layer_forward(tower, index, x, positions, reverse, GATE2_TEXT)
            (y * d_y).sum().backward()
            return y.detach(), x.grad.detach().clone(), grads(factors, names)

        y, dx, g = run()
        use_reference_rule(True)
        y_ref, dx_ref, g_ref = run()
        use_reference_rule(False)
        folder = out / f"layer{index:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        for name, tensor in (("x", x0[0]), ("dY", d_y[0]), ("y", y[0]), ("dx", dx[0])):
            write_f32(folder / f"{name}.f32", tensor)
        save_file(g, folder / "grads.safetensors")
        for name, tensor in g.items():
            assert tensor.norm() > 0, f"layer {index}: {name} is zero"
        noise = compare(g, g_ref) | {"y_rel_l2": rel(y, y_ref), "dx_rel_l2": rel(dx, dx_ref)}
        meta = {"layer": index, "kind": kind, "rows": GATE2_ROWS, "audio_start": GATE2_TEXT,
                "source_rows": [start, start + GATE2_ROWS], "positions": "0..255", "factors": names,
                "chunk_vs_f64_recurrent_rule": noise}
        (folder / "meta.json").write_text(json.dumps(meta, indent=2))
        report[index] = noise
    return report


def gate3(dit, factors, entry, corpus, text_ids, text_hidden, out):
    """The whole backbone on the song's first 768-frame window at t = TIME, flow-matching MSE."""
    from acemusic.backend.pytorch.dit_noise import seeded_noise

    model, backbone = dit.model, dit.model.transformer
    x0 = torch.from_numpy(np.load(corpus / entry["latents"])[:WINDOW].astype(np.float32))
    codes = torch.from_numpy(np.load(corpus / entry["tokens"])[:WINDOW].astype(np.int64))
    if len(x0) != WINDOW or len(codes) != WINDOW:
        raise RuntimeError(f"{entry['id']} is shorter than one window")
    noise = seeded_noise(WINDOW, entry["seed"])
    source = dit.silence[:WINDOW]  # the silence table repeated to the window; it has 10,000 rows
    chunk_mask = torch.ones(WINDOW, dtype=torch.long)
    value = (1 - TIME) * x0 + TIME * noise
    target = noise - x0
    time_t = torch.tensor([TIME])

    def run(backward=True, capture=False):
        zero(factors)
        seen, handle = capture_backbone(model) if capture else ({}, None)
        with torch.enable_grad() if backward else torch.no_grad():
            velocity = model(value, source, chunk_mask, codes, time_t, text_hidden["prompt"], text_hidden["lyric"])
            loss = F.mse_loss(velocity.float(), target)
            if backward:
                loss.backward()
        if handle:
            handle.remove()
        return float(loss.detach()), velocity.detach(), seen

    timings = {}
    started = time.perf_counter()
    loss, velocity, seen = run(capture=True)
    timings["exact_s"] = time.perf_counter() - started
    exact = grads(factors)
    for name, tensor in exact.items():
        assert tensor.norm() > 0, f"{name} is zero"

    # Replay the backbone layer by layer from its captured input: per-layer hidden states for
    # debugging, the gate 2 inputs, and a check that layer_forward is upstream's Tower.forward.
    hidden = [seen["packed"]]
    with torch.no_grad():
        for index in range(len(backbone.layers)):
            hidden.append(layer_forward(backbone, index, hidden[-1], seen["positions"], seen["reverse"],
                                        seen["audio_start"]))
        replay = backbone.norm(hidden[-1])
    seen["layer_inputs"] = hidden
    replay_rel = rel(replay, seen["output"])
    assert replay_rel < 1e-6, f"layer replay differs from Tower.forward: {replay_rel}"

    use_reference_rule(True)
    started = time.perf_counter()
    loss_ref, _, _ = run()
    timings["reference_rule_s"] = time.perf_counter() - started
    use_reference_rule(False)
    noise_floor = compare(grads(factors), exact) | {"loss_abs_diff": abs(loss_ref - loss)}

    lm_oracle.LORA_ON = False
    base_loss, _, _ = run(backward=False)
    lm_oracle.LORA_ON = True

    out.mkdir(parents=True, exist_ok=True)
    write_f32(out / "x0.f32", x0)
    write_f32(out / "noise.f32", noise)
    write_f32(out / "velocity.f32", velocity)
    np.asarray(codes, dtype=np.int32).tofile(out / "codes.i32")
    for name in ("prompt", "lyric"):
        np.asarray(text_ids[name][0], dtype=np.int32).tofile(out / f"{name}_ids.i32")
        write_f32(out / f"{name}_hidden.f32", text_hidden[name][0])
    write_f32(out / "hidden.f32", torch.stack([h[0] for h in hidden] + [replay[0]]))
    save_file(exact, out / "grads.safetensors")
    meta = {
        "song": entry["id"], "window_frames": [0, WINDOW], "t": TIME, "noise_seed": entry["seed"],
        "loss": loss, "loss_without_adapter": base_loss,
        "loss_definition": "mean over 768 x 128 of (velocity - (noise - x0))^2, velocity at x_t = (1 - t) x0 + t noise",
        "target_mean_square": float((target**2).mean()),
        "sequence": {"prompt": int(text_ids["prompt"].shape[1]), "lyric": int(text_ids["lyric"].shape[1]),
                     "vocal": 1, "time": 1, "audio": WINDOW, "total": int(seen["packed"].shape[1]),
                     "audio_start": int(seen["audio_start"])},
        "hidden_shape": [len(hidden) + 1, int(seen["packed"].shape[1]), int(seen["packed"].shape[2])],
        "factors": len(factors), "layer_replay_vs_tower_rel_l2": replay_rel,
        "chunk_vs_f64_recurrent_rule": noise_floor, "timings": timings,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta, seen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flash", type=Path, help="hotstep-1500-flash directory (source/, assets/, gguf/)")
    parser.add_argument("corpus", type=Path, help="Flash corpus directory (manifest.jsonl, latents/, tokens/)")
    parser.add_argument("out", type=Path)
    parser.add_argument("--song", default="fc01984", help="corpus id; its plan must name a language")
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    sys.path.insert(0, str(args.flash / "source"))
    from acemusic.backend.pytorch.dit import AceMusicFlashDiT
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    from acemusic.backend.pytorch.dit_tower import kernel_name

    rule = kernel_name(qwen.torch_chunk_gated_delta_rule)
    if rule != "transformers.models.qwen3_5.modeling_qwen3_5.torch_chunk_gated_delta_rule":
        raise RuntimeError(f"expected Transformers' torch delta rule, got {rule}")
    patch_refiner_query()

    started = time.perf_counter()
    dit = AceMusicFlashDiT(args.flash / "assets/dit", "cpu")
    dit.model.float()
    for modules in dit.encoders.values():
        for module in modules:
            module.float()
    dit.silence = dit.silence.float().clone()
    weight_diff = adopt_gguf(dit, args.flash / "gguf/dit.gguf")
    factors = install_lora(dit.model.transformer, seed=4)
    print(f"model ready in {time.perf_counter() - started:.0f} s; checkpoint vs GGUF: {json.dumps(weight_diff)}")

    entry = next(json.loads(line) for line in (args.corpus / "manifest.jsonl").open(encoding="utf-8")
                 if json.loads(line)["id"] == args.song)
    texts, text_ids, text_hidden = encode_text(dit, entry)

    args.out.mkdir(parents=True, exist_ok=True)
    adapter = {}
    for name, factor in factors.items():
        adapter[f"{name}.lora_a"], adapter[f"{name}.lora_b"] = factor.lora_a.detach(), factor.lora_b.detach()
    save_file(adapter, args.out / "adapter.safetensors", metadata={"rank": str(RANK), "alpha": str(ALPHA)})
    (args.out / "weights.json").write_text(json.dumps({"checkpoint_vs_gguf_max_rel": weight_diff,
                                                       "delta_rule": rule, "texts": texts}, indent=2))

    meta3, seen = gate3(dit, factors, entry, args.corpus, text_ids, text_hidden, args.out / "gate3")
    for key in ("loss", "loss_without_adapter", "target_mean_square", "sequence", "chunk_vs_f64_recurrent_rule",
                "timings"):
        print(f"gate 3 {key}:", json.dumps(meta3[key]))
    report = gate2(dit.model.transformer, factors, seen, args.out / "gate2")
    for index, noise in report.items():
        print(f"gate 2 layer {index}:", json.dumps(noise))


if __name__ == "__main__":
    main()
