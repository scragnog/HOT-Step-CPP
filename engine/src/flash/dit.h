#pragma once
// Ported from ACE Music v1 Flash (github.com/ACE-Music/ACE-Music-V1-Flash), src/cpp/src/dit.h
// at dd00bae, Apache License 2.0 (the upstream code derives from acestep.cpp, MIT). HOT-Step
// changes: engine include paths and the flash namespace.
// dit.h: the Flash DiT via ggml: music tokens and two text conditions to audio latents
//
// Three towers of Qwen3.5 layers. Two causal text encoders (caption, lyrics) run once per
// condition. The backbone runs once per solver evaluation on the sequence
//
//     [caption, lyrics, vocal reference, time, audio frames]
//
// and predicts the flow velocity of every audio frame. A layer is either full attention
// (every fourth one) or a gated delta network (GDN). The backbone is bidirectional: its
// attention is unmasked and every second GDN layer scans the sequence backwards.
//
// Reference: acemusic/backend/pytorch/dit_model.py and dit_tower.py, which run
// Transformers' Qwen3_5DecoderLayer. Hidden states are [hidden, tokens], the token index
// slowest, as numpy stores [tokens, hidden].

#include "../backend.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "../gguf-weights.h"
#include "../safetensors.h"
#include "../weight-ctx.h"
#include "flash-adapter-scales.h"
#include "flash-adapter-sites.h"
#include "flash-safetensors.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

// Adapter on the backbone (ace-train flash-dit-train): LoRA, DoRA or LoKr on every backbone matrix
// (flash-adapter-sites.h). The adapter keys are backbone.layer.<i>.<name>.lora_a (r, in) and
// .lora_b (out, r) for LoRA, and the site keys flash-adapter-sites.h lists for the others.
enum {
    FLASH_DIT_LORA_QKV,
    FLASH_DIT_LORA_Z,
    FLASH_DIT_LORA_A,
    FLASH_DIT_LORA_B,
    FLASH_DIT_LORA_OUT,
    FLASH_DIT_LORA_Q,
    FLASH_DIT_LORA_K,
    FLASH_DIT_LORA_V,
    FLASH_DIT_LORA_O,
    FLASH_DIT_LORA_GATE,
    FLASH_DIT_LORA_UP,
    FLASH_DIT_LORA_DOWN,
    FLASH_DIT_LORA_SLOTS
};

// GGUF tensor names, as the adapter keys use them.
static const char * const flash_dit_lora_names[FLASH_DIT_LORA_SLOTS] = {
    "gdn.qkv", "gdn.z", "gdn.a", "gdn.b", "gdn.out", "attn.q", "attn.k", "attn.v", "attn.o",
    "mlp.gate", "mlp.up", "mlp.down"
};

namespace flash {

struct DitLayer {
    struct ggml_tensor *norm1, *norm2, *gate, *up, *down;
    struct ggml_tensor *refiner_key, *refiner_value, *refiner_scale;
    // Full attention; q is NULL in a GDN layer.
    struct ggml_tensor *q, *k, *v, *o, *q_norm, *k_norm;
    // Gated delta network.
    struct ggml_tensor *qkv, *z, *a, *b, *out, *conv, *dt_bias, *decay, *gdn_norm;
    // Inference adapter site per FLASH_DIT_LORA_* slot, empty without an adapter. Its scale is the
    // slot's strength now (dit_set_lora_scales); 0 skips the site.
    FlashLoraPair lora[FLASH_DIT_LORA_SLOTS];
};

static FlashAdapterGroup dit_lora_group(int slot) {
    return slot >= FLASH_DIT_LORA_GATE ? FLASH_GROUP_MLP : slot >= FLASH_DIT_LORA_Q ? FLASH_GROUP_ATTN : FLASH_GROUP_DELTA;
}

// The weight a LoRA slot adapts, or null where the layer has none.
static ggml_tensor * dit_lora_weight(const DitLayer & l, int slot) {
    ggml_tensor * const w[FLASH_DIT_LORA_SLOTS] = { l.qkv, l.z, l.a, l.b, l.out, l.q, l.k, l.v, l.o,
                                                    l.gate, l.up, l.down };
    return w[slot];
}

struct DitTower {
    int                   hidden, heads, kv_heads, head_dim, rope_dims;
    int                   delta_heads, delta_dim, taps;  // GDN: heads, width of one head, conv taps
    float                 rope_theta, eps;
    std::vector<DitLayer> layers;
    struct ggml_tensor *  norm;
};

struct Dit {
    std::vector<std::unique_ptr<ggml_fp16_t[]>> refiner_staging;
    DitTower             backbone, prompt, lyric;
    struct ggml_tensor * target_w, *target_b, *src_w, *src_b, *prompt_w, *prompt_b, *lyric_w, *lyric_b;
    struct ggml_tensor * in_target, *in_static, *in_b, *out_w, *out_b, *flow_w, *flow_b;
    struct ggml_tensor * t0_w, *t0_b, *t2_w, *t2_b, *mask_embed, *time_embed, *music_embed, *music_proj, *null_vocal;
    struct ggml_tensor * zero_state;  // initial GDN state, shared by every layer

    GGUFModel          file;          // stays open: text embedding rows are read from the mapping
    const ggml_fp16_t *prompt_embed, *lyric_embed;
    const float *      silence;
    int                silence_rows, time_marks;
    float              shift;

    BackendPair          backends;
    ggml_backend_sched_t sched;
    WeightCtx            weights;

    // Backbone adapter from ace-train flash-dit-train, run beside the weights (see dit_load_lora).
    float                 lora_base;   // the adapter file's alpha / rank
    FlashAdapterScales    lora_dials;  // master, group and third dials the pairs' strengths were filled from
    ggml_context *        lora_ctx;
    ggml_backend_buffer_t lora_buf;

    // The backbone graph of one (caption, lyrics, audio) length triple.
    struct ggml_context * graph_ctx;
    std::vector<uint8_t>  graph_memory;
    struct ggml_cgraph *  graph;
    int                   graph_prompt, graph_lyric, graph_audio;
    struct ggml_tensor *  in_value, *in_source, *in_mask, *in_marks, *in_codes, *in_prompt, *in_lyric, *in_time;
    struct ggml_tensor *  in_positions, *in_reverse, *velocity;

    // Called after each text-encoder compute, before its scheduler is reset (placement checks).
    std::function<void(const char * name, ggml_backend_sched_t, ggml_cgraph *)> on_text_graph;

    double seconds_backbone;  // time spent in backbone evaluations since load
    int    evaluations;
};

// Pack each refiner matrix once in the native attention kernel layout.
static ggml_tensor * dit_load_refiner(Dit * m, const std::string & name, int heads, int dim) {
    auto * raw = ggml_get_tensor(m->file.meta, name.c_str());
    GGML_ASSERT(raw && raw->type == GGML_TYPE_F32 && raw->ne[0] == heads * dim &&
                raw->ne[1] == 16 && ggml_nelements(raw) == 16 * heads * dim);
    auto idx = gguf_find_tensor(m->file.gguf, name.c_str());
    auto offset = m->file.data_offset + gguf_get_tensor_offset(m->file.gguf, idx);
    auto * src = reinterpret_cast<const float *>(m->file.mapping + offset);
    auto packed = std::make_unique<ggml_fp16_t[]>(ggml_nelements(raw));
    for (int h = 0; h < heads; ++h) {
        for (int token = 0; token < 16; ++token) {
            ggml_fp32_to_fp16_row(src + (token * heads + h) * dim,
                                  packed.get() + (h * 16 + token) * dim, dim);
        }
    }
    auto * tensor = ggml_new_tensor_3d(m->weights.ctx, GGML_TYPE_F16, dim, 16, heads);
    ggml_set_name(tensor, name.c_str());
    m->weights.pending.push_back({ tensor, packed.get(), ggml_nbytes(tensor), 0 });
    m->refiner_staging.push_back(std::move(packed));
    return tensor;
}

static void dit_load_tower(Dit * m, DitTower * t, const std::string & name) {
    auto u32 = [&](const char * key) {
        return (int) gf_get_u32(m->file, ("dit." + name + "." + key).c_str());
    };
    auto f32 = [&](const char * key) {
        return gf_get_f32(m->file, ("dit." + name + "." + key).c_str());
    };
    t->hidden      = u32("hidden_size");
    t->heads       = u32("num_attention_heads");
    t->kv_heads    = u32("num_key_value_heads");
    t->head_dim    = u32("head_dim");
    t->rope_dims   = u32("rope_dimensions");
    t->delta_heads = u32("linear_num_value_heads");
    t->delta_dim   = u32("linear_key_head_dim");
    t->taps        = u32("linear_conv_kernel_dim");
    t->rope_theta  = f32("rope_theta");
    t->eps         = f32("rms_norm_eps");
    t->layers.resize(u32("num_hidden_layers"));
    auto load = [&](const std::string & key) {
        return gf_load_tensor(&m->weights, m->file, key);
    };
    for (size_t i = 0; i < t->layers.size(); i++) {
        DitLayer &  l = t->layers[i];
        std::string p = name + ".layer." + std::to_string(i) + ".";
        l             = {};
        const bool has_refiner = name == "backbone" && i >= 18 && i < 24;
        for (const char * field : { "refiner_key", "refiner_value", "refiner_scale" }) {
            const bool present = gguf_find_tensor(m->file.gguf, (p + field).c_str()) >= 0;
            if (present != has_refiner) {
                fprintf(stderr, "[DiT] Incomplete or unexpected GGUF refiner at %s%s\n", p.c_str(), field);
                exit(1);
            }
        }
        if (has_refiner) {
            const bool attention = gguf_find_tensor(m->file.gguf, (p + "attn.q").c_str()) >= 0;
            const int dim = attention ? t->head_dim : t->delta_dim;
            l.refiner_key = dit_load_refiner(m, p + "refiner_key", t->hidden / dim, dim);
            l.refiner_value = dit_load_refiner(m, p + "refiner_value", t->hidden / dim, dim);
            l.refiner_scale = load(p + "refiner_scale");
            GGML_ASSERT(l.refiner_scale->type == GGML_TYPE_F32 && ggml_nelements(l.refiner_scale) == 1);
        }
        l.norm1       = load(p + "norm1");
        l.norm2       = load(p + "norm2");
        l.gate        = load(p + "mlp.gate");
        l.up          = load(p + "mlp.up");
        l.down        = load(p + "mlp.down");
        l.q           = gf_try_load_tensor(&m->weights, m->file, p + "attn.q");
        if (l.q) {
            l.k      = load(p + "attn.k");
            l.v      = load(p + "attn.v");
            l.o      = load(p + "attn.o");
            l.q_norm = load(p + "attn.q_norm");
            l.k_norm = load(p + "attn.k_norm");
        } else {
            l.qkv      = load(p + "gdn.qkv");
            l.z        = load(p + "gdn.z");
            l.a        = load(p + "gdn.a");
            l.b        = load(p + "gdn.b");
            l.out      = load(p + "gdn.out");
            l.conv     = load(p + "gdn.conv");
            l.dt_bias  = load(p + "gdn.dt_bias");
            l.decay    = load(p + "gdn.decay");
            l.gdn_norm = load(p + "gdn.norm");
        }
    }
    t->norm = load(name + ".norm");
}

static void dit_load(Dit * m, const char * path, const char * expected_refiner = NULL) {
    m->file = {};
    if (!gf_load(&m->file, path)) {
        fprintf(stderr, "[DiT] FATAL: cannot load %s\n", path);
        exit(1);
    }
    // A converted file can outlive the safetensors from which it was made.
    auto refiner = gguf_find_key(m->file.gguf, "dit.refiner.sha256");
    if (refiner < 0 || gguf_get_kv_type(m->file.gguf, refiner) != GGUF_TYPE_STRING) {
        fprintf(stderr,
                "[DiT] dit.gguf has no refiner (layers 18-23); without it the audio sounds wrong. "
                "Download the DiT weights again with `acemusic download` and reconvert dit.gguf.\n");
        exit(1);
    }
    if (expected_refiner && std::string(expected_refiner) != gguf_get_val_str(m->file.gguf, refiner)) {
        fprintf(stderr, "[DiT] GGUF refiner differs from source. Reconvert dit.gguf.\n");
        exit(1);
    }
    m->backends = backend_init("DiT");
    m->sched    = backend_sched_new(m->backends, 8192);
    if (flash_eval_callback) {
        ggml_backend_sched_set_eval_callback(m->sched, flash_eval_callback, flash_eval_data);
    }
    wctx_init(&m->weights, 1400);
    dit_load_tower(m, &m->backbone, "backbone");
    dit_load_tower(m, &m->prompt, "prompt");
    dit_load_tower(m, &m->lyric, "lyric");
    auto load = [&](const char * key) {
        return gf_load_tensor(&m->weights, m->file, key);
    };
    m->target_w   = load("target_proj.weight");
    m->target_b   = load("target_proj.bias");
    m->src_w      = load("src_proj.weight");
    m->src_b      = load("src_proj.bias");
    m->prompt_w   = load("prompt_proj.weight");
    m->prompt_b   = load("prompt_proj.bias");
    m->lyric_w    = load("lyric_proj.weight");
    m->lyric_b    = load("lyric_proj.bias");
    m->in_target  = load("proj_in.target");
    m->in_static  = load("proj_in.static");
    m->in_b       = load("proj_in.bias");
    m->out_w      = load("proj_out.weight");
    m->out_b      = load("proj_out.bias");
    m->flow_w     = load("flow_head.weight");
    m->flow_b     = load("flow_head.bias");
    m->t0_w       = load("t_embed.mlp.0.weight");
    m->t0_b       = load("t_embed.mlp.0.bias");
    m->t2_w       = load("t_embed.mlp.2.weight");
    m->t2_b       = load("t_embed.mlp.2.bias");
    m->mask_embed = load("mask_embed");
    m->time_embed = load("time_embed");
    m->music_embed = load("ace_music_token_embed");
    m->music_proj  = load("ace_music_token_proj");
    m->null_vocal = load("null_vocal");

    // Every GDN scan starts from an all-zero state.
    const DitTower & b      = m->backbone;
    const size_t     values = (size_t) b.delta_dim * b.delta_dim * b.delta_heads;
    m->zero_state = ggml_new_tensor_4d(m->weights.ctx, GGML_TYPE_F32, b.delta_dim, b.delta_dim, b.delta_heads, 1);
    auto zeros    = std::make_unique<float[]>(values);
    std::fill(zeros.get(), zeros.get() + values, 0.0f);
    m->weights.pending.push_back({ m->zero_state, zeros.get(), values * sizeof(float), 0 });
    m->weights.staging.push_back(std::move(zeros));

    if (!wctx_alloc(&m->weights, m->backends.backend)) {
        exit(1);
    }
    m->refiner_staging.clear();
    m->prompt_embed     = (const ggml_fp16_t *) gf_get_data(m->file, "prompt.embed");
    m->lyric_embed      = (const ggml_fp16_t *) gf_get_data(m->file, "lyric.embed");
    m->silence          = (const float *) gf_get_data(m->file, "silence");
    m->silence_rows     = (int) ggml_get_tensor(m->file.meta, "silence")->ne[1];
    m->time_marks       = (int) m->time_embed->ne[1];
    m->shift            = gf_get_f32(m->file, "dit.shift");
    m->graph_ctx        = NULL;
    m->graph_audio      = -1;
    m->seconds_backbone = 0;
    m->evaluations      = 0;
}

// Fill every pair's strength from the dials: master x group x third, the third by backbone layer.
static void dit_fill_lora_scales(Dit * m) {
    const int n = (int) m->backbone.layers.size();
    for (int il = 0; il < n; il++) {
        DitLayer & l = m->backbone.layers[il];
        for (int s = 0; s < FLASH_DIT_LORA_SLOTS; s++) {
            if (flash_pair_on(l.lora[s])) {
                l.lora[s].scale = flash_adapter_effective(m->lora_base, m->lora_dials, dit_lora_group(s), il, n);
            }
        }
    }
}

// Change the dials of a loaded adapter; the next evaluation rebuilds the backbone graph.
static void dit_set_lora_scales(Dit * m, const FlashAdapterScales & dials) {
    if (!m->lora_buf || dials == m->lora_dials) {
        return;
    }
    m->lora_dials = dials;
    dit_fill_lora_scales(m);
    m->graph_audio = -1;
}

// Load a backbone adapter written by ace-train flash-dit-train (LoRA, DoRA or LoKr) and run it
// beside the weights, scaled by its lora.scale (alpha / rank) times `multiplier`. Sites the file
// lacks stay off. It runs in the graph rather than merging: W in F16 or a quantized type would
// round away most of a delta. Call once after dit_load, before the first dit_velocity.
static bool dit_load_lora(Dit * m, const char * path, float multiplier) {
    if (m->lora_buf) {
        fprintf(stderr, "[DiT] an adapter is already loaded\n");
        return false;
    }
    STFile st = {};
    if (!st_open(&st, path)) {
        fprintf(stderr, "[DiT] cannot open adapter %s\n", path);
        return false;
    }
    const float * scale = flash_st_f32(st, "lora.scale", { 1 });
    struct Want {
        int           il, slot;
        FlashSiteData d;
    };
    std::vector<Want> want;
    int               bad = 0, kinds[3] = { 0, 0, 0 };
    for (int il = 0; il < (int) m->backbone.layers.size() && scale && std::isfinite(*scale); il++) {
        for (int s = 0; s < FLASH_DIT_LORA_SLOTS; s++) {
            const ggml_tensor * w = dit_lora_weight(m->backbone.layers[il], s);
            if (!w) {
                continue;
            }
            const std::string base = "backbone.layer." + std::to_string(il) + "." + flash_dit_lora_names[s];
            Want              one  = { il, s, {} };
            const int         got  = flash_site_read(st, base, w->ne[0], w->ne[1], &one.d);
            if (got < 0) {
                fprintf(stderr, "[DiT] adapter %s: %s does not fit the model\n", path, base.c_str());
                bad++;
            } else if (got > 0) {
                kinds[one.d.kind]++;
                want.push_back(one);
            }
        }
    }
    if (!scale || !std::isfinite(*scale) || bad || want.empty() || (kinds[0] + kinds[1] + kinds[2] != kinds[want[0].d.kind]) ||
        (kinds[FLASH_ADAPTER_DORA] && !(*scale > 0.0f))) {
        fprintf(stderr, "[DiT] adapter %s: %s\n", path,
                !scale || !std::isfinite(*scale) ? "no usable lora.scale" : bad ? "rejected" : want.empty() ? "no pairs" :
                kinds[0] + kinds[1] + kinds[2] != kinds[want[0].d.kind] ? "mixes LoRA, DoRA and LoKr sites" :
                                                                           "DoRA needs a lora.scale above 0");
        st_close(&st);
        return false;
    }
    ggml_init_params ip = { (4 * want.size() + 1) * ggml_tensor_overhead(), nullptr, true };
    m->lora_ctx         = ggml_init(ip);
    for (const Want & w : want) {
        DitLayer & l = m->backbone.layers[w.il];
        const ggml_tensor * base = dit_lora_weight(l, w.slot);
        flash_site_alloc(m->lora_ctx, w.d, base->ne[0], base->ne[1], &l.lora[w.slot]);
    }
    m->lora_buf = ggml_backend_alloc_ctx_tensors(m->lora_ctx, m->backends.backend);
    std::vector<FlashDoraJob> dora;
    if (m->lora_buf) {
        for (const Want & w : want) {
            DitLayer & l = m->backbone.layers[w.il];
            flash_site_upload(w.d, l.lora[w.slot]);
            if (l.lora[w.slot].g) {
                dora.push_back({ dit_lora_weight(l, w.slot), &l.lora[w.slot], w.d.m });
            }
        }
    }
    // the DoRA pass reads m from the mapping, so it runs before st_close
    if (!m->lora_buf || !flash_dora_factors(dora, *scale, "DiT-DoRA")) {
        fprintf(stderr, "[DiT] cannot allocate adapter %s\n", path);
        for (DitLayer & l : m->backbone.layers) {
            std::fill(std::begin(l.lora), std::end(l.lora), FlashLoraPair{});
        }
        if (m->lora_buf) {
            ggml_backend_buffer_free(m->lora_buf);
            m->lora_buf = nullptr;
        }
        ggml_free(m->lora_ctx);
        m->lora_ctx = nullptr;
        st_close(&st);
        return false;
    }
    m->lora_base         = *scale;  // before st_close unmaps it
    m->lora_dials        = {};
    m->lora_dials.master = multiplier;
    st_close(&st);
    dit_fill_lora_scales(m);
    m->graph_audio = -1;                  // the next evaluation rebuilds the graph with the sites
    const FlashSiteData & d0 = want[0].d;
    fprintf(stderr, "[DiT] adapter %s: %s, %zu sites, %s %lld, scale %g\n", path, flash_adapter_kind_name(d0.kind),
            want.size(), d0.kind == FLASH_ADAPTER_LOKR ? "dim" : "rank",
            (long long) (d0.kind == FLASH_ADAPTER_LOKR ? d0.k.dim : d0.r), m->lora_base * multiplier);
    return true;
}

// Qwen3.5's zero-centred RMS norm; `weight` holds 1 + the stored weight.
static struct ggml_tensor * dit_norm(struct ggml_context * ctx,
                                     struct ggml_tensor *  x,
                                     struct ggml_tensor *  weight,
                                     float                 eps) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), weight);
}

static struct ggml_tensor * dit_linear(struct ggml_context * ctx,
                                       struct ggml_tensor *  weight,
                                       struct ggml_tensor *  bias,
                                       struct ggml_tensor *  x) {
    return ggml_add(ctx, ggml_mul_mat(ctx, weight, x), bias);
}

// W x, plus the adapter's site for this slot when one is loaded.
static ggml_tensor * dit_mm(ggml_context * ctx, const Dit * m, const DitLayer & l, int slot, ggml_tensor * w,
                            ggml_tensor * x) {
    return flash_adapter_apply(ctx, l.lora[slot], m->lora_base, ggml_mul_mat(ctx, w, x), x);
}

// Both the native mixer and the audio refiner dispatch through ggml's backend-selected attention kernel.
static ggml_tensor * dit_sdpa(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * mask) {
    auto * out = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f / sqrtf((float) q->ne[0]), 0.0f, 0.0f);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    return out;
}

// Gated attention with grouped key/value heads: x [hidden, S] -> [hidden, S].
static struct ggml_tensor * dit_attention(struct ggml_context * ctx,
                                          const Dit *           m,
                                          const DitTower &      t,
                                          const DitLayer &      l,
                                          struct ggml_tensor *  x,
                                          struct ggml_tensor *  positions,
                                          struct ggml_tensor *  mask,
                                          ggml_tensor ** query) {
    const int64_t        S = x->ne[1], D = t.head_dim;
    // The query projection also yields the output gate: per head, D query values then D gate values.
    struct ggml_tensor * both = ggml_reshape_3d(ctx, dit_mm(ctx, m, l, FLASH_DIT_LORA_Q, l.q, x), 2 * D, t.heads, S);
    struct ggml_tensor * q    = ggml_cont(ctx, ggml_view_3d(ctx, both, D, t.heads, S, both->nb[1], both->nb[2], 0));
    struct ggml_tensor * gate =
        ggml_cont(ctx, ggml_view_3d(ctx, both, D, t.heads, S, both->nb[1], both->nb[2], (size_t) D * both->nb[0]));
    struct ggml_tensor * k = ggml_reshape_3d(ctx, dit_mm(ctx, m, l, FLASH_DIT_LORA_K, l.k, x), D, t.kv_heads, S);
    struct ggml_tensor * v = ggml_reshape_3d(ctx, dit_mm(ctx, m, l, FLASH_DIT_LORA_V, l.v, x), D, t.kv_heads, S);
    q                      = dit_norm(ctx, q, l.q_norm, t.eps);
    k                      = dit_norm(ctx, k, l.k_norm, t.eps);

    // Rotary positions on the first rope_dims of each head, pairing d with d + rope_dims / 2.
    q = ggml_rope_ext(ctx, q, positions, NULL, t.rope_dims, GGML_ROPE_TYPE_NEOX, 0, t.rope_theta, 1.0f, 0.0f, 1.0f,
                      0.0f, 0.0f);
    k = ggml_rope_ext(ctx, k, positions, NULL, t.rope_dims, GGML_ROPE_TYPE_NEOX, 0, t.rope_theta, 1.0f, 0.0f, 1.0f,
                      0.0f, 0.0f);

    if (query) {
        *query = ggml_reshape_2d(ctx, q, D * t.heads, S);
    }
    q = ggml_permute(ctx, q, 0, 2, 1, 3);  // [D, S, heads]
    k = ggml_permute(ctx, k, 0, 2, 1, 3);
    v = ggml_permute(ctx, v, 0, 2, 1, 3);
    if (m->backends.has_gpu) {
        // The device kernels read keys and values as float16, as llama.cpp feeds them.
        k = ggml_cast(ctx, k, GGML_TYPE_F16);
        v = ggml_cast(ctx, v, GGML_TYPE_F16);
    }
    auto * attn = dit_sdpa(ctx, q, k, v, mask);
    attn = ggml_reshape_2d(ctx, attn, D * t.heads, S);
    attn = ggml_mul(ctx, attn, ggml_sigmoid(ctx, ggml_reshape_2d(ctx, gate, D * t.heads, S)));
    return dit_mm(ctx, m, l, FLASH_DIT_LORA_O, l.o, attn);
}

// Gated delta network: x [hidden, S] -> [hidden, S], causal in the order of x.
static struct ggml_tensor * dit_gdn(struct ggml_context * ctx,
                                    const Dit *           m,
                                    const DitTower &      t,
                                    const DitLayer &      l,
                                    struct ggml_tensor *  x,
                                    ggml_tensor ** query) {
    const int64_t S = x->ne[1], D = t.delta_dim, H = t.delta_heads, key = D * H;

    // Query, key and value channels pass a causal depthwise convolution and SiLU. The
    // convolution is a sum over its taps of the sequence, shifted in time, times that tap's
    // weight per channel; this needs no transposed copy of the sequence.
    struct ggml_tensor * qkv      = dit_mm(ctx, m, l, FLASH_DIT_LORA_QKV, l.qkv, x);  // [2 * key + value, S]
    const int64_t        channels = qkv->ne[0];
    struct ggml_tensor * padded   = ggml_pad_ext(ctx, qkv, 0, 0, t.taps - 1, 0, 0, 0, 0, 0);
    struct ggml_tensor * mixed    = NULL;
    for (int tap = 0; tap < t.taps; tap++) {
        struct ggml_tensor * shifted = ggml_view_2d(ctx, padded, channels, S, padded->nb[1], tap * padded->nb[1]);
        struct ggml_tensor * weight  = ggml_view_1d(ctx, l.conv, channels, tap * l.conv->nb[1]);
        shifted                      = ggml_mul(ctx, shifted, weight);
        mixed                        = mixed ? ggml_add(ctx, mixed, shifted) : shifted;
    }
    mixed = ggml_silu(ctx, mixed);

    // Queries and keys are scaled to unit length per head: x * rsqrt(sum(x * x) + 1e-6). The
    // lengths are taken over all heads at once (the value heads' are not used), which keeps
    // the tensor in one piece.
    const int64_t        heads = channels / D;
    struct ggml_tensor * split = ggml_reshape_3d(ctx, mixed, D, heads, S);
    struct ggml_tensor * length =
        ggml_sqrt(ctx, ggml_scale_bias(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, split)), 1.0f, 1e-6f));
    struct ggml_tensor * unit = ggml_div(ctx, split, length);
    const size_t         nb = mixed->nb[0], row = mixed->nb[1];
    struct ggml_tensor * q = ggml_view_4d(ctx, unit, D, H, S, 1, D * nb, row, row * S, 0);
    struct ggml_tensor * k = ggml_view_4d(ctx, unit, D, H, S, 1, D * nb, row, row * S, key * nb);
    struct ggml_tensor * v = ggml_view_4d(ctx, mixed, D, H, S, 1, D * nb, row, row * S, 2 * key * nb);

    if (query) {
        // The message branch reads the post-SiLU query before the recurrence normalizes it.
        *query = ggml_view_2d(ctx, mixed, key, S, row, 0);
    }

    // Per head and token: the log of the state's decay and the write strength.
    struct ggml_tensor * decay = ggml_softplus(ctx, ggml_add(ctx, dit_mm(ctx, m, l, FLASH_DIT_LORA_A, l.a, x), l.dt_bias));
    decay                      = ggml_reshape_4d(ctx, ggml_mul(ctx, decay, l.decay), 1, H, S, 1);
    struct ggml_tensor * beta  = ggml_reshape_4d(ctx, ggml_sigmoid(ctx, dit_mm(ctx, m, l, FLASH_DIT_LORA_B, l.b, x)), 1, H, S, 1);

    // The result holds the S output rows followed by the final state; the op divides the
    // query by sqrt(D) itself.
    struct ggml_tensor * scan = ggml_gated_delta_net(ctx, q, k, v, decay, beta, m->zero_state, 1);
    struct ggml_tensor * out  = ggml_reshape_3d(ctx, ggml_view_2d(ctx, scan, D * H, S, scan->nb[1], 0), D, H, S);

    // RMS norm per head, then the SiLU gate of a separate projection.
    out                       = ggml_mul(ctx, ggml_rms_norm(ctx, out, t.eps), l.gdn_norm);
    struct ggml_tensor * gate = ggml_reshape_3d(ctx, dit_mm(ctx, m, l, FLASH_DIT_LORA_Z, l.z, x), D, H, S);
    out                       = ggml_mul(ctx, out, ggml_silu(ctx, gate));
    return dit_mm(ctx, m, l, FLASH_DIT_LORA_OUT, l.out, ggml_reshape_2d(ctx, out, D * H, S));
}

// Read the 16 fixed values for each audio row. The text and voice prefix bypasses this read.
static ggml_tensor * dit_refiner_read(ggml_context * ctx, const DitLayer & l, ggml_tensor * query,
                                    ggml_tensor * mixed, int64_t prefix, int64_t head_dim) {
    const int64_t width = mixed->ne[0], audio = mixed->ne[1] - prefix, heads = width / head_dim;
    auto rows = [&](ggml_tensor * tensor, int64_t start, int64_t count) {
        return ggml_view_2d(ctx, tensor, width, count, tensor->nb[1], start * tensor->nb[1]);
    };
    auto * q = ggml_reshape_3d(ctx, ggml_cont(ctx, rows(query, prefix, audio)), head_dim, heads, audio);
    q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
    auto * delta = dit_sdpa(ctx, q, l.refiner_key, l.refiner_value, nullptr);
    delta = ggml_mul(ctx, ggml_reshape_2d(ctx, delta, width, audio), l.refiner_scale);
    return ggml_concat(ctx, rows(mixed, 0, prefix), ggml_add(ctx, rows(mixed, prefix, audio), delta), 1);

}

// A stack of layers and its final norm. `reverse` (the token order reversed) makes every
// second GDN layer scan backwards; NULL keeps all of them causal.
static struct ggml_tensor * dit_tower(struct ggml_context * ctx,
                                      const Dit *           m,
                                      const DitTower &      t,
                                      struct ggml_tensor *  x,
                                      struct ggml_tensor *  positions,
                                      struct ggml_tensor *  mask,
                                      struct ggml_tensor *  reverse,
                                      bool                  scale_final_projection = false, int64_t prefix = 0) {
    for (size_t i = 0; i < t.layers.size(); i++) {
        const DitLayer &     l      = t.layers[i];
        struct ggml_tensor * normed = dit_norm(ctx, x, l.norm1, t.eps);
        struct ggml_tensor * update;
        ggml_tensor * query = nullptr;
        auto ** capture = l.refiner_key ? &query : nullptr;
        if (l.q) {
            update = dit_attention(ctx, m, t, l, normed, positions, mask, capture);
        } else if (reverse && i % 2) {
            update = ggml_get_rows(ctx, dit_gdn(ctx, m, t, l, ggml_get_rows(ctx, normed, reverse), capture), reverse);
            if (query) {
                query = ggml_get_rows(ctx, query, reverse);
            }
        } else {
            update = dit_gdn(ctx, m, t, l, normed, capture);
        }
        if (query) {
            update = dit_refiner_read(ctx, l, query, update, prefix, l.q ? t.head_dim : t.delta_dim);
        }
        x      = ggml_add(ctx, x, update);
        normed = dit_norm(ctx, x, l.norm2, t.eps);
        struct ggml_tensor * inner =
            ggml_swiglu_split(ctx, dit_mm(ctx, m, l, FLASH_DIT_LORA_GATE, l.gate, normed),
                              dit_mm(ctx, m, l, FLASH_DIT_LORA_UP, l.up, normed));
        ggml_tensor * projected;
        if (scale_final_projection && i + 1 == t.layers.size()) {
            // Reduce the magnitude of the FP16 product by a power of two.
            // Restore its scale after the result is back in the graph's F32 tensor.
            constexpr float scale = 32.0f;
            inner                 = ggml_scale(ctx, inner, 1.0f / scale);
            projected             = ggml_scale(ctx, dit_mm(ctx, m, l, FLASH_DIT_LORA_DOWN, l.down, inner), scale);
        } else {
            projected = dit_mm(ctx, m, l, FLASH_DIT_LORA_DOWN, l.down, inner);
        }
        x = ggml_add(ctx, x, projected);
    }
    return dit_norm(ctx, x, t.norm, t.eps);
}

// Encode one text with its causal tower: token ids -> [tokens, hidden] row-major.
static std::vector<float> dit_encode_text_once(Dit *               m,
                                               const DitTower &    t,
                                               const ggml_fp16_t * table,
                                               const int32_t *     ids,
                                               int                 n,
                                               bool                scale_final_projection) {
    std::vector<uint8_t>    memory(ggml_tensor_overhead() * 4096 + ggml_graph_overhead_custom(8192, false));
    struct ggml_init_params params = { memory.size(), memory.data(), true };
    struct ggml_context *   ctx    = ggml_init(params);

    struct ggml_tensor * tokens    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, t.hidden, n);
    struct ggml_tensor * positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
    struct ggml_tensor * mask      = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n, n);
    ggml_set_input(tokens);
    ggml_set_input(positions);
    ggml_set_input(mask);
    struct ggml_tensor * out = dit_tower(ctx, m, t, tokens, positions, mask, NULL, scale_final_projection);
    ggml_set_output(out);
    struct ggml_cgraph * graph = ggml_new_graph_custom(ctx, 8192, false);
    ggml_build_forward_expand(graph, out);

    // The backbone graph loses its buffers to this one and is rebuilt on its next use.
    ggml_backend_sched_reset(m->sched);
    m->graph_audio = -1;
    if (!ggml_backend_sched_alloc_graph(m->sched, graph)) {
        fprintf(stderr, "[DiT] FATAL: graph allocation failed for %d text tokens\n", n);
        exit(1);
    }

    std::vector<float>       rows((size_t) n * t.hidden);
    std::vector<int32_t>     order(n);
    std::vector<ggml_fp16_t> causal((size_t) n * n);
    for (int i = 0; i < n; i++) {
        ggml_fp16_to_fp32_row(table + (size_t) ids[i] * t.hidden, rows.data() + (size_t) i * t.hidden, t.hidden);
        order[i] = i;
        for (int j = 0; j < n; j++) {
            causal[(size_t) i * n + j] = ggml_fp32_to_fp16(j <= i ? 0.0f : -INFINITY);  // query i, key j
        }
    }
    ggml_backend_tensor_set(tokens, rows.data(), 0, rows.size() * sizeof(float));
    ggml_backend_tensor_set(positions, order.data(), 0, order.size() * sizeof(int32_t));
    ggml_backend_tensor_set(mask, causal.data(), 0, causal.size() * sizeof(ggml_fp16_t));
    if (!backend_compute_ok(ggml_backend_sched_graph_compute(m->sched, graph))) {
        fprintf(stderr, "[DiT] FATAL: text encoder compute failed for %d tokens\n", n);
        exit(1);
    }
    if (m->on_text_graph) {
        m->on_text_graph(&t == &m->lyric ? (scale_final_projection ? "lyric-retry" : "lyric") : "prompt", m->sched,
                         graph);
    }
    ggml_backend_tensor_get(out, rows.data(), 0, rows.size() * sizeof(float));
    ggml_backend_sched_reset(m->sched);
    ggml_free(ctx);
    return rows;
}

static std::vector<float> dit_encode_text(Dit *               m,
                                          const DitTower &    t,
                                          const ggml_fp16_t * table,
                                          const int32_t *     ids,
                                          int                 n) {
    auto rows = dit_encode_text_once(m, t, table, ids, n, false);
    if (&t != &m->lyric || t.layers.empty()) {
        return rows;
    }

    // Check once at the text-cache boundary. A long lyric can overflow on some
    // FP16 kernels even when the same device encoded a short warmup correctly.
    const auto finite = [](float value) {
        return std::isfinite(value);
    };
    if (std::all_of(rows.begin(), rows.end(), finite)) {
        return rows;
    }
    fprintf(stderr, "[DiT] Non-finite lyric encoding; retrying the final FP16 projection with scaling\n");
    rows = dit_encode_text_once(m, t, table, ids, n, true);
    if (!std::all_of(rows.begin(), rows.end(), finite)) {
        fprintf(stderr, "[DiT] FATAL: non-finite lyric encoding after the FP16 retry (%d tokens)\n", n);
        exit(1);
    }
    return rows;
}

// Build the backbone graph for `prompt` + `lyric` text tokens and `audio` frames.
static void dit_build(Dit * m, int prompt, int lyric, int audio) {
    if (m->graph_ctx) {
        ggml_backend_sched_reset(m->sched);
        ggml_free(m->graph_ctx);
    }
    m->graph_memory.resize(ggml_tensor_overhead() * 4096 + ggml_graph_overhead_custom(8192, false));
    struct ggml_init_params params = { m->graph_memory.size(), m->graph_memory.data(), true };
    struct ggml_context *   ctx    = ggml_init(params);
    const DitTower &        t      = m->backbone;
    const int               total  = prompt + lyric + 2 + audio;

    auto input = [&](enum ggml_type type, int64_t rows, int64_t columns) {
        struct ggml_tensor * tensor =
            columns ? ggml_new_tensor_2d(ctx, type, rows, columns) : ggml_new_tensor_1d(ctx, type, rows);
        ggml_set_input(tensor);
        return tensor;
    };
    m->in_value     = input(GGML_TYPE_F32, 128, audio);
    m->in_source    = input(GGML_TYPE_F32, 128, audio);
    m->in_mask      = input(GGML_TYPE_I32, audio, 0);
    m->in_marks     = input(GGML_TYPE_I32, audio, 0);
    m->in_codes     = input(GGML_TYPE_I32, audio, 0);
    m->in_prompt    = input(GGML_TYPE_F32, m->prompt.hidden, prompt);
    m->in_lyric     = input(GGML_TYPE_F32, m->lyric.hidden, lyric);
    m->in_time      = input(GGML_TYPE_F32, m->t0_w->ne[0], 1);
    m->in_positions = input(GGML_TYPE_I32, total, 0);
    m->in_reverse   = input(GGML_TYPE_I32, total, 0);

    // Audio tokens: one projection of [noisy latent, source latent, mask, time mark] per
    // frame, plus the frame's music token.
    struct ggml_tensor * target = dit_linear(ctx, m->target_w, m->target_b, m->in_value);
    struct ggml_tensor * fixed  = dit_linear(ctx, m->src_w, m->src_b, m->in_source);
    fixed                       = ggml_concat(ctx, fixed, ggml_get_rows(ctx, m->mask_embed, m->in_mask), 0);
    fixed                       = ggml_concat(ctx, fixed, ggml_get_rows(ctx, m->time_embed, m->in_marks), 0);
    struct ggml_tensor * frames =
        ggml_add(ctx, ggml_mul_mat(ctx, m->in_target, target), ggml_mul_mat(ctx, m->in_static, fixed));
    frames = ggml_add(ctx, frames, m->in_b);
    frames = ggml_add(ctx, frames, ggml_mul_mat(ctx, m->music_proj, ggml_get_rows(ctx, m->music_embed, m->in_codes)));

    // The ODE time enters as one token: sinusoid -> linear -> SiLU -> linear.
    struct ggml_tensor * time = ggml_silu(ctx, dit_linear(ctx, m->t0_w, m->t0_b, m->in_time));
    time                      = dit_linear(ctx, m->t2_w, m->t2_b, time);

    struct ggml_tensor * sequence = dit_linear(ctx, m->prompt_w, m->prompt_b, m->in_prompt);
    sequence                      = ggml_concat(ctx, sequence, dit_linear(ctx, m->lyric_w, m->lyric_b, m->in_lyric), 1);
    sequence                      = ggml_concat(ctx, sequence, ggml_reshape_2d(ctx, m->null_vocal, t.hidden, 1), 1);
    sequence                      = ggml_concat(ctx, sequence, time, 1);
    sequence                      = ggml_concat(ctx, sequence, frames, 1);

    struct ggml_tensor * hidden = dit_tower(ctx, m, t, sequence, m->in_positions, NULL, m->in_reverse, false, total - audio);
    hidden                      = ggml_cont(
        ctx, ggml_view_2d(ctx, hidden, t.hidden, audio, hidden->nb[1], (size_t) (total - audio) * hidden->nb[1]));
    m->velocity = dit_linear(ctx, m->flow_w, m->flow_b, dit_linear(ctx, m->out_w, m->out_b, hidden));
    ggml_set_output(m->velocity);

    m->graph = ggml_new_graph_custom(ctx, 8192, false);
    ggml_build_forward_expand(m->graph, m->velocity);
    if (!ggml_backend_sched_alloc_graph(m->sched, m->graph)) {
        fprintf(stderr, "[DiT] FATAL: graph allocation failed for %d tokens\n", total);
        exit(1);
    }
    m->graph_ctx    = ctx;
    m->graph_prompt = prompt;
    m->graph_lyric  = lyric;
    m->graph_audio  = audio;
    fprintf(stderr, "[DiT] graph: %d nodes for %d text + 2 + %d audio tokens\n", ggml_graph_n_nodes(m->graph),
            prompt + lyric, audio);
}

// Everything of one generation that stays the same across solver evaluations.
struct DitCondition {
    std::vector<float>   prompt, lyric;  // encoder outputs, [tokens, hidden] row-major
    std::vector<float>   source;         // [frames, 128]
    std::vector<int32_t> mask, marks, codes;
    int                  frames;
};

// The sinusoid of dit_model.TimestepEmbedding for the ODE time: cosines, then sines, of
// time * frequency, `width` values.
static std::vector<float> dit_time_wave(int width, float time) {
    const int          half = width / 2;
    std::vector<float> wave(2 * half);
    for (int i = 0; i < half; i++) {
        const float frequency = expf(-logf(10000.0f) * (float) i / (float) half);
        wave[i]               = cosf(time * frequency);
        wave[half + i]        = sinf(time * frequency);
    }
    return wave;
}

// The frame conditions of one generation, as inference builds them and training must: the
// silence table as the source latents, mask 1 on the first `real` frames (a padded frame is 0),
// a time mark on every fifth frame, and the music token of each frame (a padded frame repeats
// the last one). `frames` is the padded length.
static void dit_frame_condition(DitCondition * c, const float * silence, int silence_rows, int time_marks,
                                const int32_t * tokens, int real, int frames) {
    GGML_ASSERT(real > 0 && frames >= real && silence_rows > 0 && time_marks > 0);
    c->frames = frames;
    c->source.resize((size_t) frames * 128);
    c->mask.resize(frames);
    c->marks.resize(frames);
    c->codes.resize(frames);
    for (int i = 0; i < frames; i++) {
        std::copy_n(silence + (size_t) (i % silence_rows) * 128, 128, c->source.begin() + (size_t) i * 128);
        c->mask[i]  = i < real;
        c->marks[i] = i % 5 == 0 ? std::min(i / 5 + 1, time_marks - 1) : 0;
        c->codes[i] = tokens[std::min(i, real - 1)];
    }
}

static void dit_frame_condition(DitCondition * c, const Dit * m, const int32_t * tokens, int real, int frames) {
    dit_frame_condition(c, m->silence, m->silence_rows, m->time_marks, tokens, real, frames);
}

// One backbone evaluation: `value` [frames, 128] at ODE time `time` -> velocity [frames, 128].
static void dit_velocity(Dit * m, const DitCondition & c, const float * value, float time, float * velocity) {
    const int prompt = (int) (c.prompt.size() / m->prompt.hidden), lyric = (int) (c.lyric.size() / m->lyric.hidden);
    if (m->graph_audio != c.frames || m->graph_prompt != prompt || m->graph_lyric != lyric) {
        dit_build(m, prompt, lyric, c.frames);
    }
    auto started = std::chrono::steady_clock::now();

    const std::vector<float> wave = dit_time_wave((int) m->in_time->ne[0], time);
    const int            total = prompt + lyric + 2 + c.frames;
    std::vector<int32_t> positions(total), reverse(total);
    for (int i = 0; i < total; i++) {
        positions[i] = i;
        reverse[i]   = total - 1 - i;
    }
    // The allocator may reuse an input's memory after its last reader, so all are set again.
    auto set = [](struct ggml_tensor * tensor, const void * data) {
        ggml_backend_tensor_set(tensor, data, 0, ggml_nbytes(tensor));
    };
    set(m->in_value, value);
    set(m->in_source, c.source.data());
    set(m->in_mask, c.mask.data());
    set(m->in_marks, c.marks.data());
    set(m->in_codes, c.codes.data());
    set(m->in_prompt, c.prompt.data());
    set(m->in_lyric, c.lyric.data());
    set(m->in_time, wave.data());
    set(m->in_positions, positions.data());
    set(m->in_reverse, reverse.data());
    if (!backend_compute_ok(ggml_backend_sched_graph_compute(m->sched, m->graph))) {
        fprintf(stderr, "[DiT] FATAL: backbone compute failed for %d frames\n", c.frames);
        exit(1);
    }
    ggml_backend_tensor_get(m->velocity, velocity, 0, ggml_nbytes(m->velocity));
    m->seconds_backbone += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    m->evaluations++;
}

static void dit_free(Dit * m) {
    if (m->graph_ctx) {
        ggml_free(m->graph_ctx);
    }
    ggml_backend_sched_free(m->sched);
    if (m->lora_buf) {
        ggml_backend_buffer_free(m->lora_buf);
    }
    if (m->lora_ctx) {
        ggml_free(m->lora_ctx);
    }
    wctx_free(&m->weights);
    gf_close(&m->file);
    backend_release(m->backends.backend, m->backends.cpu_backend);
}

}  // namespace flash
