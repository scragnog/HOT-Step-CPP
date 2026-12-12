"""Gate 1 fixtures: a float64 recurrent reference for GGML_OP_GATED_DELTA_NET and its gradients.

Writes one directory per sequence length under ``<out>/gate1``. Inputs are float32 (what the
op consumes); the forward outputs and the five gradients are float64, computed by autograd
from those same float32 values. The script also checks three things and records them in each
``meta.json``:

- the hand-written per-token backward (the one the ggml op implements) against autograd;
- Transformers' own recurrent and chunked delta rules, forward and backward, against it;
- the float32 noise floor: the same reference run in float32, against float64.

Usage: python gdn_ref.py <out-dir>
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

S, H = 128, 16
# (T, zero initial state): the LM gate's lengths from a carried state, then the DiT addendum,
# a scan as long as the DiT's (text plus a 768-frame window, rounded up) from the zero state
# every DiT layer starts from.
CASES = ((1, False), (7, False), (64, False), (300, False), (2048, True))
GRADS = ("dq", "dk", "dv", "dg", "dbeta")


def forward(q, k, v, g, beta, s0):
    """The ggml op, token by token. q, k, v: (T, H, S); g (log gate), beta: (T, H); s0: (H, Sk, Sv)."""
    scale = q.shape[-1] ** -0.5
    s, out = s0, []
    for t in range(q.shape[0]):
        s = s * g[t].exp()[:, None, None]
        kv = torch.einsum("hij,hi->hj", s, k[t])
        delta = (v[t] - kv) * beta[t][:, None]
        s = s + k[t][:, :, None] * delta[:, None, :]
        out.append(torch.einsum("hij,hi->hj", s, q[t]) * scale)
    return torch.stack(out), s


def manual_backward(q, k, v, g, beta, s0, d_o):
    """Architect's nine-line backward: replay the forward into a state tape, then walk it in reverse."""
    scale = q.shape[-1] ** -0.5
    tape, s = [s0], s0
    for t in range(q.shape[0]):
        s = s * g[t].exp()[:, None, None]
        kv = torch.einsum("hij,hi->hj", s, k[t])
        s = s + k[t][:, :, None] * ((v[t] - kv) * beta[t][:, None])[:, None, :]
        tape.append(s)
    dq, dk, dv = (torch.zeros_like(x) for x in (q, k, v))
    dg, dbeta = torch.zeros_like(g), torch.zeros_like(beta)
    grad = torch.zeros_like(s0)  # G', the gradient arriving on the state after token t
    for t in reversed(range(q.shape[0])):
        prev, after = tape[t], tape[t + 1]
        decay = g[t].exp()[:, None]  # (H, 1)
        b = beta[t][:, None]
        kv = torch.einsum("hij,hi->hj", prev, k[t])  # S^T k with the state before decay
        delta = b * (v[t] - decay * kv)
        grad = grad + scale * q[t][:, :, None] * d_o[t][:, None, :]
        dq[t] = scale * torch.einsum("hij,hj->hi", after, d_o[t])
        dd = torch.einsum("hi,hij->hj", k[t], grad)
        dv[t] = b * dd
        dkv = -b * decay * dd
        dbeta[t] = (dd * (v[t] - decay * kv)).sum(-1)
        dk[t] = torch.einsum("hij,hj->hi", grad, delta) + torch.einsum("hij,hj->hi", prev, dkv)
        dg[t] = decay[:, 0] * ((grad * prev).sum((1, 2)) - b[:, 0] * (dd * kv).sum(-1))
        grad = decay[:, :, None] * grad + k[t][:, :, None] * dkv[:, None, :]
    return dict(dq=dq, dk=dk, dv=dv, dg=dg, dbeta=dbeta)


def autograd(fn, inputs, d_o):
    leaves = {name: x.detach().clone().requires_grad_(name in "q k v g beta".split()) for name, x in inputs.items()}
    o, s_final = fn(**leaves)
    (o * d_o).sum().backward()
    grads = {f"d{name}": leaves[name].grad for name in "q k v g beta".split()}
    return o.detach(), s_final.detach(), grads


def transformers_rules():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m

    def wrap(rule):
        # Transformers: (B, T, H, D) tensors, (B, T, H) gates, state (B, H, K, V).
        def run(q, k, v, g, beta, s0):
            o, s = rule(q[None], k[None], v[None], g[None], beta[None], initial_state=s0[None], output_final_state=True)
            return o[0], s[0]

        return run

    return {"recurrent": wrap(m.torch_recurrent_gated_delta_rule), "chunk": wrap(m.torch_chunk_gated_delta_rule)}


def rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm())


def make_inputs(T, seed, zero_state):
    gen = torch.Generator().manual_seed(seed)
    randn = lambda *shape: torch.randn(*shape, generator=gen)  # noqa: E731
    # Shapes and ranges as the model feeds the op: unit q and k, beta in (0, 1), log gates <= 0
    # with per-head decay rates from 0.99 to about 0.4 per token, and a non-zero carried state.
    q, k = (F.normalize(randn(T, H, S), dim=-1) for _ in range(2))
    rate = 10 ** torch.linspace(-2, 0, H)
    return dict(
        q=q,
        k=k,
        v=randn(T, H, S),
        g=-F.softplus(randn(T, H)) * rate,
        beta=torch.sigmoid(randn(T, H)),
        s0=torch.zeros(H, S, S) if zero_state else 0.1 * randn(H, S, S),
    ), randn(T, H, S)


def write(path, tensor, dtype):
    tensor.detach().to(dtype).contiguous().numpy().tofile(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    rules = transformers_rules()
    for T, zero_state in CASES:
        inputs, d_o = make_inputs(T, seed=1000 + T, zero_state=zero_state)
        inputs = {name: x.float() for name, x in inputs.items()}  # the op's inputs, rounded once
        d_o = d_o.float()
        f64 = {name: x.double() for name, x in inputs.items()}
        o, s_final, ref = autograd(forward, f64, d_o.double())
        meta = {"T": T, "S_v": S, "H": H, "seed": 1000 + T, "zero_state": zero_state, "norms": {},
                "nonzero_fraction": {}}
        for name in GRADS:
            g = ref[name]
            meta["norms"][name] = float(g.norm())
            meta["nonzero_fraction"][name] = float((g != 0).double().mean())
            assert g.norm() > 0 and (g != 0).double().mean() > 0.99, f"T={T}: {name} is (nearly) zero"

        manual = manual_backward(**f64, d_o=d_o.double())
        meta["manual_backward_vs_autograd_f64"] = {name: rel(manual[name], ref[name]) for name in GRADS}

        o32, s32, g32 = autograd(forward, inputs, d_o)
        meta["f32_reference_vs_f64"] = {"o": rel(o32, o), "s_final": rel(s32, s_final)} | {
            name: rel(g32[name], ref[name]) for name in GRADS
        }
        for label, rule in rules.items():
            # Transformers' rules compute in float32 whatever the input; this is their backward.
            ot, st, gt = autograd(rule, inputs, d_o)
            meta[f"transformers_{label}_f32_vs_f64"] = {"o": rel(ot, o), "s_final": rel(st, s_final)} | {
                name: rel(gt[name], ref[name]) for name in GRADS
            }

        folder = args.out / "gate1" / f"T{T:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        for name in "q k v g beta".split():
            write(folder / f"{name}.f32", inputs[name], torch.float32)
        # ggml state layout: element (i, j, h) at h*S*S + j*S + i holds S[i][j] (i = key, j = value).
        write(folder / "s0.f32", inputs["s0"].transpose(1, 2), torch.float32)
        write(folder / "dO.f32", d_o, torch.float32)
        write(folder / "o.f64", o, torch.float64)
        write(folder / "s_final.f64", s_final.transpose(1, 2), torch.float64)
        for name in GRADS:
            write(folder / f"{name}.f64", ref[name], torch.float64)
        (folder / "meta.json").write_text(json.dumps(meta, indent=2))
        worst = lambda key: max(meta[key].values())  # noqa: E731
        print(
            f"T={T:3d}  manual-vs-autograd {worst('manual_backward_vs_autograd_f64'):.2e}  "
            f"f32 floor {worst('f32_reference_vs_f64'):.2e}  "
            f"HF recurrent {worst('transformers_recurrent_f32_vs_f64'):.2e}  "
            f"HF chunk {worst('transformers_chunk_f32_vs_f64'):.2e}"
        )


if __name__ == "__main__":
    torch.set_num_threads(16)
    main()
