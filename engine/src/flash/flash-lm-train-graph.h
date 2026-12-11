#pragma once
// Flash LM training graph: one logical layer of the looped LM (lm.h), the loop boundary
// and the head, built only from ops that have a backward pass. flash-lm-train-stack.h
// runs them one block at a time with recompute.
//
// Where the inference graph uses an op with no backward, this one differs:
// - The kernel-4 causal conv is four shifted views of the padded input times one weight
//   column each, summed (no CONCAT, no SSM_CONV). The detached prefix tail is padded in
//   as a constant and the window's inputs are added into it with ACC.
// - Attention is the exact chain (scores, masked softmax, values) with the KV heads
//   expanded to the query heads. The detached prefix K/V is a constant, padded the same
//   way. The fused training attention refuses Flash's D = 256.
// - The delta net's initial state is a constant of the graph (the detached prefix); its
//   backward is GGML_OP_GATED_DELTA_NET_BACK.
//
// LoRA: y = W x + scale * B (A x), A as ggml [in, r] and B as [r, out] (torch (r, in)
// and (out, r)). One pair per GGUF tensor, fused tensors included (qkv then z, beta
// then alpha). Core layers share their pair across loop visits.

#include "lm.h"

#include <cmath>
#include <vector>

enum FlashLoraSlot {
    FLASH_LORA_QKV_GATE,
    FLASH_LORA_BETA_ALPHA,
    FLASH_LORA_SSM_OUT,
    FLASH_LORA_Q,
    FLASH_LORA_K,
    FLASH_LORA_V,
    FLASH_LORA_O,
    FLASH_LORA_FFN_GATE,
    FLASH_LORA_FFN_UP,
    FLASH_LORA_FFN_DOWN,
    FLASH_LORA_SLOTS
};

// GGUF tensor names, as the adapter keys use them: blk.<gguf block>.<name>.lora_a / .lora_b
static const char * const flash_lora_slot_names[FLASH_LORA_SLOTS] = {
    "attn_qkv_gate", "ssm_beta_alpha", "ssm_out", "attn_q",   "attn_k",
    "attn_v",        "attn_output",    "ffn_gate", "ffn_up", "ffn_down",
};

static bool flash_lora_slot_on(bool recurrent, int slot) {
    if (slot >= FLASH_LORA_FFN_GATE) {
        return true;
    }
    return recurrent ? slot <= FLASH_LORA_SSM_OUT : slot >= FLASH_LORA_Q;
}

struct FlashLoraPair {
    ggml_tensor * a = nullptr;  // [in, r]
    ggml_tensor * b = nullptr;  // [r, out]
};

struct FlashLoraLayer {
    FlashLoraPair f[FLASH_LORA_SLOTS];
};

// Detached state a window starts from, per logical layer. A delta layer needs both of its
// fields (zeros for a cold start); an attention layer reads k and v only when P > 0.
struct FlashLayerPrefix {
    ggml_tensor * conv = nullptr;  // [conv_ch, d_conv - 1], oldest input first
    ggml_tensor * ssm  = nullptr;  // [S_v, S_v, H] as the op's state (i keys, j values)
    ggml_tensor * k    = nullptr;  // [D, P, Hkv], after norm and RoPE
    ggml_tensor * v    = nullptr;  // [D, P, Hkv]
};

// Per-window inputs shared by every layer.
struct FlashWindowInputs {
    int           n      = 0;        // window tokens
    int           prefix = 0;        // P, tokens before the window
    ggml_tensor * pos    = nullptr;  // I32 [4 n]: [p, p, p, 0] per token, p = P + t
    ggml_tensor * mask   = nullptr;  // F32 [P + n, n]: 0 where key j <= P + t, -inf after
};

// What a forward-only pass keeps for the next window: the conv tail, the final delta
// state, and this window's K/V.
struct FlashLayerCapture {
    ggml_tensor * conv = nullptr, *ssm = nullptr, *k = nullptr, *v = nullptr;
};

static ggml_tensor * flash_lt_linear(ggml_context * ctx, ggml_tensor * w, const FlashLoraPair & p, float scale,
                                     ggml_tensor * x) {
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    if (p.a) {
        y = ggml_add(ctx, y, ggml_scale(ctx, ggml_mul_mat(ctx, p.b, ggml_mul_mat(ctx, p.a, x)), scale));
    }
    return y;
}

static ggml_tensor * flash_lt_delta(const FlashLM * m, ggml_context * ctx, const FlashLMLayer & L,
                                    const FlashLoraLayer & lora, float scale, ggml_tensor * x, int n,
                                    const FlashLayerPrefix & pre, FlashLayerCapture * cap) {
    const int64_t hk = m->d_state, nk = m->n_group, nv = m->dt_rank, hv = m->d_inner / nv;
    const int64_t key_dim = hk * nk, conv_ch = flash_lm_conv_channels(m), tail = m->d_conv - 1;

    ggml_tensor * qkvz = flash_lt_linear(ctx, L.qkv_gate, lora.f[FLASH_LORA_QKV_GATE], scale, x);  // [conv_ch + d_inner, n]
    ggml_tensor * qkv  = ggml_cont(ctx, ggml_view_2d(ctx, qkvz, conv_ch, n, qkvz->nb[1], 0));
    ggml_tensor * z    = ggml_cont(ctx, ggml_view_2d(ctx, qkvz, m->d_inner, n, qkvz->nb[1],
                                                     ggml_row_size(qkvz->type, conv_ch)));

    ggml_tensor * ba    = flash_lt_linear(ctx, L.beta_alpha, lora.f[FLASH_LORA_BETA_ALPHA], scale, x);  // [2 nv, n]
    ggml_tensor * beta  = ggml_sigmoid(ctx, ggml_cont(ctx, ggml_view_2d(ctx, ba, nv, n, ba->nb[1], 0)));
    ggml_tensor * alpha = ggml_cont(ctx, ggml_view_2d(ctx, ba, nv, n, ba->nb[1], ggml_row_size(ba->type, nv)));
    ggml_tensor * gate  = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, L.dt_bias)), L.ssm_a);
    beta                = ggml_reshape_4d(ctx, beta, 1, nv, n, 1);
    gate                = ggml_reshape_4d(ctx, gate, 1, nv, n, 1);

    // xpad rows: d_conv - 1 prefix inputs, then the window. conv[t] = sum_k w[k] xpad[t + k].
    ggml_tensor * base = ggml_pad(ctx, pre.conv, 0, n, 0, 0);
    ggml_tensor * xpad = ggml_acc(ctx, base, qkv, base->nb[1], base->nb[2], base->nb[3], tail * base->nb[1]);
    ggml_tensor * wT   = ggml_cont(ctx, ggml_transpose(ctx, L.conv1d));  // [conv_ch, d_conv]
    ggml_tensor * conv = nullptr;
    for (int k = 0; k < m->d_conv; k++) {
        ggml_tensor * xs = ggml_view_2d(ctx, xpad, conv_ch, n, xpad->nb[1], k * xpad->nb[1]);
        ggml_tensor * wk = ggml_view_2d(ctx, wT, conv_ch, 1, wT->nb[1], k * wT->nb[1]);
        ggml_tensor * t  = ggml_mul(ctx, xs, wk);
        conv             = conv ? ggml_add(ctx, conv, t) : t;
    }
    if (cap) {
        cap->conv = ggml_view_2d(ctx, xpad, conv_ch, tail, xpad->nb[1], n * xpad->nb[1]);
    }
    conv = ggml_silu(ctx, conv);  // [conv_ch, n]

    const size_t  es = ggml_element_size(conv);
    ggml_tensor * q  = ggml_cont(ctx, ggml_view_3d(ctx, conv, hk, nk, n, hk * es, conv->nb[1], 0));
    ggml_tensor * k  = ggml_cont(ctx, ggml_view_3d(ctx, conv, hk, nk, n, hk * es, conv->nb[1], key_dim * es));
    ggml_tensor * v  = ggml_cont(ctx, ggml_view_3d(ctx, conv, hv, nv, n, hv * es, conv->nb[1], 2 * key_dim * es));
    q                = ggml_reshape_4d(ctx, flash_lm_l2(ctx, q, m->eps), hk, nk, n, 1);
    k                = ggml_reshape_4d(ctx, flash_lm_l2(ctx, k, m->eps), hk, nk, n, 1);
    v                = ggml_reshape_4d(ctx, v, hv, nv, n, 1);

    ggml_tensor * s0  = ggml_reshape_4d(ctx, pre.ssm, hv, hv, nv, 1);
    ggml_tensor * r   = ggml_gated_delta_net(ctx, q, k, v, gate, beta, s0, 1);
    ggml_tensor * out = ggml_view_4d(ctx, r, hv, nv, n, 1, ggml_row_size(r->type, hv), ggml_row_size(r->type, hv * nv),
                                     ggml_row_size(r->type, hv * nv * n), 0);
    if (cap) {
        cap->ssm = ggml_view_1d(ctx, r, hv * hv * nv, ggml_row_size(r->type, hv * nv * n));
    }
    out = ggml_mul(ctx, flash_lm_rms(ctx, out, L.ssm_norm, m->eps), ggml_silu(ctx, ggml_reshape_4d(ctx, z, hv, nv, n, 1)));
    return flash_lt_linear(ctx, L.ssm_out, lora.f[FLASH_LORA_SSM_OUT], scale, ggml_reshape_2d(ctx, out, m->d_inner, n));
}

// [D, rows, Hkv] -> [D, rows, H]: query head h reads KV head h / (H / Hkv), as in
// flash_attn_ext and llama.cpp.
static ggml_tensor * flash_lt_expand_heads(ggml_context * ctx, ggml_tensor * t, int H) {
    const int64_t D = t->ne[0], rows = t->ne[1], Hkv = t->ne[2];
    if (Hkv == H) {
        return t;
    }
    ggml_tensor * r = ggml_repeat_4d(ctx, ggml_reshape_4d(ctx, t, D, rows, 1, Hkv), D, rows, H / Hkv, Hkv);
    return ggml_reshape_3d(ctx, r, D, rows, H);
}

static ggml_tensor * flash_lt_attention(const FlashLM * m, ggml_context * ctx, const FlashLMLayer & L,
                                        const FlashLoraLayer & lora, float scale, ggml_tensor * x,
                                        const FlashWindowInputs & in, const FlashLayerPrefix & pre,
                                        FlashLayerCapture * cap) {
    const int D = m->head_dim, H = m->n_head, Hkv = m->n_head_kv, n = in.n, P = in.prefix;

    ggml_tensor * qg   = flash_lt_linear(ctx, L.wq, lora.f[FLASH_LORA_Q], scale, x);  // [2 D H, n], query then gate per head
    const size_t  es   = ggml_element_size(qg);
    ggml_tensor * q    = ggml_cont(ctx, ggml_view_3d(ctx, qg, D, H, n, es * D * 2, es * D * 2 * H, 0));
    ggml_tensor * gate = ggml_cont(ctx, ggml_view_3d(ctx, qg, D, H, n, es * D * 2, es * D * 2 * H, es * D));
    ggml_tensor * k    = ggml_reshape_3d(ctx, flash_lt_linear(ctx, L.wk, lora.f[FLASH_LORA_K], scale, x), D, Hkv, n);
    ggml_tensor * v    = ggml_reshape_3d(ctx, flash_lt_linear(ctx, L.wv, lora.f[FLASH_LORA_V], scale, x), D, Hkv, n);
    q                  = flash_lm_rms(ctx, q, L.q_norm, m->eps);
    k                  = flash_lm_rms(ctx, k, L.k_norm, m->eps);
    q = ggml_rope_multi(ctx, q, in.pos, nullptr, m->n_rot, (int *) m->rope_sections, GGML_ROPE_TYPE_IMROPE,
                        m->n_ctx_train, m->rope_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    k = ggml_rope_multi(ctx, k, in.pos, nullptr, m->n_rot, (int *) m->rope_sections, GGML_ROPE_TYPE_IMROPE,
                        m->n_ctx_train, m->rope_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);

    q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));  // [D, n, H]
    k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));  // [D, n, Hkv]
    v = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));
    if (cap) {
        cap->k = k, cap->v = v;
    }
    ggml_tensor * kf = k, *vf = v;
    if (P > 0) {
        ggml_tensor * kb = ggml_pad(ctx, pre.k, 0, n, 0, 0);  // [D, P + n, Hkv]
        ggml_tensor * vb = ggml_pad(ctx, pre.v, 0, n, 0, 0);
        kf               = ggml_acc(ctx, kb, k, kb->nb[1], kb->nb[2], kb->nb[3], (size_t) P * kb->nb[1]);
        vf               = ggml_acc(ctx, vb, v, vb->nb[1], vb->nb[2], vb->nb[3], (size_t) P * vb->nb[1]);
    }
    kf = flash_lt_expand_heads(ctx, kf, H);                                      // [D, L, H]
    vf = ggml_cont(ctx, ggml_transpose(ctx, flash_lt_expand_heads(ctx, vf, H)));  // [L, D, H]

    ggml_tensor * s = ggml_mul_mat(ctx, kf, q);  // [L, n, H]
    s               = ggml_soft_max_ext(ctx, s, in.mask, 1.0f / sqrtf((float) D), 0.0f);
    ggml_tensor * a = ggml_mul_mat(ctx, vf, s);                         // [D, n, H]
    a               = ggml_cont(ctx, ggml_permute(ctx, a, 0, 2, 1, 3));  // [D, H, n]
    a               = ggml_mul(ctx, a, ggml_sigmoid(ctx, gate));
    return flash_lt_linear(ctx, L.wo, lora.f[FLASH_LORA_O], scale, ggml_reshape_2d(ctx, a, D * H, n));
}

// One decoder layer: mixer and MLP, each with its residual.
static ggml_tensor * flash_lt_layer(const FlashLM * m, ggml_context * ctx, int il, const FlashLoraLayer & lora,
                                    float scale, ggml_tensor * h, const FlashWindowInputs & in,
                                    const FlashLayerPrefix & pre, FlashLayerCapture * cap) {
    const FlashLMLayer & L   = m->layers[il];
    ggml_tensor *        cur = flash_lm_rms(ctx, h, L.attn_norm, m->eps);
    cur = L.recurrent ? flash_lt_delta(m, ctx, L, lora, scale, cur, in.n, pre, cap) :
                        flash_lt_attention(m, ctx, L, lora, scale, cur, in, pre, cap);
    h   = ggml_add(ctx, cur, h);
    cur = flash_lm_rms(ctx, h, L.post_norm, m->eps);
    cur = ggml_swiglu_split(ctx, flash_lt_linear(ctx, L.ffn_gate, lora.f[FLASH_LORA_FFN_GATE], scale, cur),
                            flash_lt_linear(ctx, L.ffn_up, lora.f[FLASH_LORA_FFN_UP], scale, cur));
    return ggml_add(ctx, flash_lt_linear(ctx, L.ffn_down, lora.f[FLASH_LORA_FFN_DOWN], scale, cur), h);
}

// The prelude's single write into the loop: [n_embd, n].
static ggml_tensor * flash_lt_write(const FlashLM * m, ggml_context * ctx, ggml_tensor * prelude_out) {
    return ggml_mul(ctx, ggml_mul_mat(ctx, m->loop_proj, prelude_out), m->loop_scale);
}

// Orthogonal injection at the start of a core visit (as flash_lm_build).
static ggml_tensor * flash_lt_inject(const FlashLM * m, ggml_context * ctx, ggml_tensor * h, ggml_tensor * write) {
    ggml_tensor * kept = ggml_mul(ctx, h, m->loop_decay);
    if (m->ortho_eps > 0.0f) {
        ggml_tensor * dot  = ggml_sum_rows(ctx, ggml_mul(ctx, kept, write));
        ggml_tensor * norm = ggml_scale_bias(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, write)), 1.0f, m->ortho_eps);
        kept               = ggml_sub(ctx, kept, ggml_mul(ctx, write, ggml_div(ctx, dot, norm)));
    }
    return ggml_add(ctx, kept, write);
}

// The first visit's state: the learned per-position table (positions are the first n of pos).
static ggml_tensor * flash_lt_initial(const FlashLM * m, ggml_context * ctx, const FlashWindowInputs & in) {
    return ggml_get_rows(ctx, m->loop_initial, ggml_view_1d(ctx, in.pos, in.n, 0));
}

// Mean cross-entropy of the tied head over every vocabulary row. labels: F32 one-hot [n_vocab, n].
static ggml_tensor * flash_lt_head_loss(const FlashLM * m, ggml_context * ctx, ggml_tensor * h, ggml_tensor * labels) {
    ggml_tensor * logits = ggml_mul_mat(ctx, m->tok_embd, flash_lm_rms(ctx, h, m->output_norm, m->eps));
    return ggml_cross_entropy_loss(ctx, logits, labels);
}
