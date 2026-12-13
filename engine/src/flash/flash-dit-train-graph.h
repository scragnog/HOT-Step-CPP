#pragma once
// Flash DiT LoRA training: the backbone (dit.h) rebuilt from ops that have a backward pass,
// the flow loss, and the walker that runs it one layer per graph with recompute.
//
// Where the inference graph uses an op with no backward, this one differs:
// - The kernel-4 causal conv pads a zero constant and adds the projection into it with ACC
//   (inference pads the projection itself with PAD).
// - The delta net's per-head unit scaling, x / sqrt(sum(x * x) + 1e-6), is an RMS norm
//   (flash_lm_l2): DIV has no broadcast backward.
// - Attention is the exact chain (scores, softmax, values), unmasked, D = 256, with the KV
//   heads expanded to the query heads and no F16 cast of K/V.
// - The refiner read (layers 18 to 23) is the same exact chain over its 16 frozen rows, and
//   its result is added into the audio rows with ACC (inference uses CONCAT). Its gradient
//   flows into the query: the adapted post-SiLU delta query, or the attention query after
//   norm and RoPE (the oracle's patch_refiner_query rule).
// - Reversed delta layers gather the rows reversed, scan causally and gather back, as
//   inference does; GET_ROWS has a backward.
//
// The backbone input (projections of the noisy latent, source, mask, time marks, music
// tokens, text and time rows) and the text towers are frozen. The walker computes the input
// with a forward-only graph and keeps every layer input; the backward rebuilds one layer at
// a time with its input as a parameter. LoRA: y = W x + scale * B (A x) on every backbone
// matrix, the layout of the oracle's adapter (engine/tools/flash-train-oracle/README.md).
//
// Flow matching (Architect, HOTSTEP-1510): x_t = (1 - t) x0 + t eps, target eps - x0,
// loss = mean over frames and channels of (velocity - target)^2, one conditional evaluation.

#include "dit.h"
#include "flash-lm-train-stack.h"

#include <cmath>
#include <random>
#include <string>
#include <vector>

#define FLASH_DIT_MAX_LAYERS 32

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

// GGUF tensor names; the adapter keys are backbone.layer.<i>.<name>.lora_a / .lora_b.
static const char * const flash_dit_lora_names[FLASH_DIT_LORA_SLOTS] = {
    "gdn.qkv", "gdn.z", "gdn.a", "gdn.b", "gdn.out", "attn.q", "attn.k", "attn.v", "attn.o",
    "mlp.gate", "mlp.up", "mlp.down"
};

static ggml_tensor * flash_dit_lora_weight(const flash::DitLayer & l, int slot) {
    ggml_tensor * const w[FLASH_DIT_LORA_SLOTS] = { l.qkv, l.z, l.a, l.b, l.out, l.q, l.k, l.v, l.o,
                                                    l.gate, l.up, l.down };
    return w[slot];
}

// ---------------------------------------------------------------------------------------
// The frozen model on one backend: the backbone and what packs its input and reads its
// output. No text towers: the trainer encodes each song's text once with dit.h.

struct FlashDitTrain {
    flash::DitTower    t;  // backbone; refiner_key / refiner_value are the stored F32 [heads * dim, 16]
    ggml_tensor *      target_w, *target_b, *src_w, *src_b, *prompt_w, *prompt_b, *lyric_w, *lyric_b;
    ggml_tensor *      in_target, *in_static, *in_b, *out_w, *out_b, *flow_w, *flow_b;
    ggml_tensor *      t0_w, *t0_b, *t2_w, *t2_b, *mask_embed, *time_embed, *music_embed, *music_proj, *null_vocal;
    std::vector<float> silence;  // [rows, 128]
    int                silence_rows = 0, time_marks = 0, text_hidden = 0;
    int64_t            channels     = 0;  // delta conv channels: 2 keys + values
    GGUFModel          file;
    WeightCtx          weights;
};

// f32 converts every weight to F32 (the parity gates run this way); otherwise matrices keep
// the GGUF's types and the small tensors are F32.
static bool flash_dit_train_load(FlashDitTrain * m, const char * path, ggml_backend_t backend, bool f32) {
    *m = {};
    if (!gf_load(&m->file, path)) {
        fprintf(stderr, "[Flash-DiT-Train] cannot load %s\n", path);
        return false;
    }
    const GGUFModel & g = m->file;
    if (gguf_find_key(g.gguf, "dit.refiner.sha256") < 0 || gguf_find_key(g.gguf, "dit.backbone.hidden_size") < 0) {
        fprintf(stderr, "[Flash-DiT-Train] %s is not a Flash DiT GGUF with the refiner\n", path);
        gf_close(&m->file);
        return false;
    }
    flash::DitTower & t = m->t;
    auto u32 = [&](const char * key) { return (int) gf_get_u32(g, (std::string("dit.backbone.") + key).c_str()); };
    t.hidden      = u32("hidden_size");
    t.heads       = u32("num_attention_heads");
    t.kv_heads    = u32("num_key_value_heads");
    t.head_dim    = u32("head_dim");
    t.rope_dims   = u32("rope_dimensions");
    t.delta_heads = u32("linear_num_value_heads");
    t.delta_dim   = u32("linear_key_head_dim");
    t.taps        = u32("linear_conv_kernel_dim");
    t.rope_theta  = gf_get_f32(g, "dit.backbone.rope_theta");
    t.eps         = gf_get_f32(g, "dit.backbone.rms_norm_eps");
    const int n_layer = u32("num_hidden_layers");
    // The graph assumes these; dit.h reads the same checkpoint.
    if (n_layer <= 0 || n_layer > FLASH_DIT_MAX_LAYERS || t.heads <= 0 || t.kv_heads <= 0 || t.heads % t.kv_heads ||
        t.head_dim * t.heads != t.hidden || t.delta_dim * t.delta_heads != t.hidden || t.taps < 2) {
        fprintf(stderr, "[Flash-DiT-Train] unsupported backbone metadata in %s\n", path);
        gf_close(&m->file);
        return false;
    }
    t.layers.resize(n_layer);

    wctx_init(&m->weights, (int) gguf_get_n_tensors(g.gguf));
    int  missing = 0;
    auto load    = [&](const std::string & name, bool small) -> ggml_tensor * {
        if (gguf_find_tensor(g.gguf, name.c_str()) < 0) {
            fprintf(stderr, "[Flash-DiT-Train] %s: tensor %s missing\n", path, name.c_str());
            missing++;
            return nullptr;
        }
        return small || f32 ? gf_load_tensor_f32(&m->weights, g, name) : gf_load_tensor(&m->weights, g, name);
    };
    for (int i = 0; i < n_layer; i++) {
        flash::DitLayer & l = t.layers[i];
        const std::string p = "backbone.layer." + std::to_string(i) + ".";
        l                   = {};
        l.norm1             = load(p + "norm1", true);
        l.norm2             = load(p + "norm2", true);
        l.gate              = load(p + "mlp.gate", false);
        l.up                = load(p + "mlp.up", false);
        l.down              = load(p + "mlp.down", false);
        if (gguf_find_tensor(g.gguf, (p + "attn.q").c_str()) >= 0) {
            l.q      = load(p + "attn.q", false);
            l.k      = load(p + "attn.k", false);
            l.v      = load(p + "attn.v", false);
            l.o      = load(p + "attn.o", false);
            l.q_norm = load(p + "attn.q_norm", true);
            l.k_norm = load(p + "attn.k_norm", true);
        } else {
            l.qkv      = load(p + "gdn.qkv", false);
            l.z        = load(p + "gdn.z", false);
            l.a        = load(p + "gdn.a", false);
            l.b        = load(p + "gdn.b", false);
            l.out      = load(p + "gdn.out", false);
            l.conv     = load(p + "gdn.conv", true);
            l.dt_bias  = load(p + "gdn.dt_bias", true);
            l.decay    = load(p + "gdn.decay", true);
            l.gdn_norm = load(p + "gdn.norm", true);
        }
        // As dit_load_tower: layers 18-23 carry the whole refiner, no other layer any of it.
        const bool has_refiner = i >= 18 && i < 24;
        for (const char * field : { "refiner_key", "refiner_value", "refiner_scale" }) {
            if ((gguf_find_tensor(g.gguf, (p + field).c_str()) >= 0) != has_refiner) {
                fprintf(stderr, "[Flash-DiT-Train] incomplete or unexpected refiner at %s%s\n", p.c_str(), field);
                missing++;
            }
        }
        if (has_refiner) {
            l.refiner_key   = load(p + "refiner_key", true);
            l.refiner_value = load(p + "refiner_value", true);
            l.refiner_scale = load(p + "refiner_scale", true);
        }
    }
    t.norm        = load("backbone.norm", true);
    m->target_w   = load("target_proj.weight", false);
    m->target_b   = load("target_proj.bias", true);
    m->src_w      = load("src_proj.weight", false);
    m->src_b      = load("src_proj.bias", true);
    m->prompt_w   = load("prompt_proj.weight", false);
    m->prompt_b   = load("prompt_proj.bias", true);
    m->lyric_w    = load("lyric_proj.weight", false);
    m->lyric_b    = load("lyric_proj.bias", true);
    m->in_target  = load("proj_in.target", false);
    m->in_static  = load("proj_in.static", false);
    m->in_b       = load("proj_in.bias", true);
    m->out_w      = load("proj_out.weight", false);
    m->out_b      = load("proj_out.bias", true);
    m->flow_w     = load("flow_head.weight", false);
    m->flow_b     = load("flow_head.bias", true);
    m->t0_w       = load("t_embed.mlp.0.weight", false);
    m->t0_b       = load("t_embed.mlp.0.bias", true);
    m->t2_w       = load("t_embed.mlp.2.weight", false);
    m->t2_b       = load("t_embed.mlp.2.bias", true);
    m->mask_embed = load("mask_embed", true);
    m->time_embed = load("time_embed", true);
    m->music_embed = load("ace_music_token_embed", true);
    m->music_proj  = load("ace_music_token_proj", false);
    m->null_vocal  = load("null_vocal", true);
    ggml_tensor * silence = ggml_get_tensor(g.meta, "silence");
    if (missing || !silence || silence->type != GGML_TYPE_F32 || silence->ne[0] != 128 ||
        !wctx_alloc(&m->weights, backend)) {
        fprintf(stderr, "[Flash-DiT-Train] cannot load the weights of %s\n", path);
        wctx_free(&m->weights);
        gf_close(&m->file);
        return false;
    }
    m->silence_rows = (int) silence->ne[1];
    const float * s = (const float *) gf_get_data(g, "silence");
    m->silence.assign(s, s + (size_t) m->silence_rows * 128);
    m->time_marks  = (int) m->time_embed->ne[1];
    m->text_hidden = (int) m->prompt_w->ne[0];
    for (const flash::DitLayer & l : t.layers) {
        m->channels = l.qkv ? l.qkv->ne[1] : m->channels;  // 2 * key + value
    }
    gf_close(&m->file);
    return true;
}

static void flash_dit_train_unload(FlashDitTrain * m) {
    wctx_free(&m->weights);
    *m = {};
}

// ---------------------------------------------------------------------------------------
// Adapter: one pair per backbone matrix, plus a gradient sum of the same shape.

struct FlashDitAdapter {
    int                   rank  = 0;
    float                 scale = 0.0f;
    FlashLoraPair         w[FLASH_DIT_MAX_LAYERS][FLASH_DIT_LORA_SLOTS];
    FlashLoraPair         grad[FLASH_DIT_MAX_LAYERS][FLASH_DIT_LORA_SLOTS];
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
};

static void flash_dit_adapter_free(FlashDitAdapter * a) {
    if (a->buf) {
        ggml_backend_buffer_free(a->buf);
    }
    if (a->ctx) {
        ggml_free(a->ctx);
    }
    *a = {};
}

// Every backbone matrix gets a pair, zero-filled, with zeroed gradient sums.
static bool flash_dit_adapter_init(FlashDitAdapter * a, const FlashDitTrain * m, ggml_backend_t backend, int rank,
                                   float alpha) {
    *a                  = {};
    a->rank             = rank;
    a->scale            = alpha / (float) rank;
    ggml_init_params ip = { (size_t) 4 * FLASH_DIT_MAX_LAYERS * FLASH_DIT_LORA_SLOTS * ggml_tensor_overhead() + 1024,
                            nullptr, true };
    a->ctx              = ggml_init(ip);
    for (size_t i = 0; i < m->t.layers.size(); i++) {
        for (int s = 0; s < FLASH_DIT_LORA_SLOTS; s++) {
            ggml_tensor * W = flash_dit_lora_weight(m->t.layers[i], s);
            if (!W) {
                continue;
            }
            const std::string base = "backbone.layer." + std::to_string(i) + "." + flash_dit_lora_names[s];
            FlashLoraPair &   p    = a->w[i][s];
            FlashLoraPair &   g    = a->grad[i][s];
            p.a                    = ggml_new_tensor_2d(a->ctx, GGML_TYPE_F32, W->ne[0], rank);
            p.b                    = ggml_new_tensor_2d(a->ctx, GGML_TYPE_F32, rank, W->ne[1]);
            g.a                    = ggml_new_tensor_2d(a->ctx, GGML_TYPE_F32, W->ne[0], rank);
            g.b                    = ggml_new_tensor_2d(a->ctx, GGML_TYPE_F32, rank, W->ne[1]);
            ggml_set_name(p.a, (base + ".lora_a").c_str());
            ggml_set_name(p.b, (base + ".lora_b").c_str());
            ggml_set_name(g.a, (base + ".lora_a.grad").c_str());
            ggml_set_name(g.b, (base + ".lora_b.grad").c_str());
            ggml_set_param(p.a);
            ggml_set_param(p.b);
        }
    }
    a->buf = ggml_backend_alloc_ctx_tensors(a->ctx, backend);
    if (!a->buf) {
        fprintf(stderr, "[Flash-DiT-Train] cannot allocate the adapter\n");
        flash_dit_adapter_free(a);
        return false;
    }
    ggml_backend_buffer_clear(a->buf, 0);
    return true;
}

// Fill the pairs from safetensors: backbone.layer.<i>.<tensor>.lora_a (r, in) and .lora_b
// (out, r), F32. Every pair must be present.
static bool flash_dit_adapter_read(FlashDitAdapter * a, const char * path) {
    STFile st = {};
    if (!st_open(&st, path)) {
        fprintf(stderr, "[Flash-DiT-Train] cannot open adapter %s\n", path);
        return false;
    }
    int bad = 0;
    for (auto & layer : a->w) {
        for (const FlashLoraPair & p : layer) {
            for (ggml_tensor * t : { p.a, p.b }) {
                if (!t) {
                    continue;
                }
                const float * data = flash_st_f32(st, ggml_get_name(t), { t->ne[1], t->ne[0] });
                if (!data) {
                    fprintf(stderr, "[Flash-DiT-Train] adapter %s: %s missing, not F32 or the wrong size\n", path,
                            ggml_get_name(t));
                    bad++;
                    continue;
                }
                ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t));
            }
        }
    }
    st_close(&st);
    return bad == 0;
}

// Write the pairs in the layout flash_dit_adapter_read reads, plus lora.scale (alpha / rank).
static bool flash_dit_adapter_save(const FlashDitAdapter * a, const char * path) {
    std::vector<std::vector<float>> data;
    std::vector<STWTensor>          ts;
    data.reserve(2 * FLASH_DIT_MAX_LAYERS * FLASH_DIT_LORA_SLOTS + 1);
    for (const auto & layer : a->w) {
        for (const FlashLoraPair & p : layer) {
            for (ggml_tensor * t : { p.a, p.b }) {
                if (!t) {
                    continue;
                }
                data.emplace_back(ggml_nelements(t));
                ggml_backend_tensor_get(t, data.back().data(), 0, ggml_nbytes(t));
                ts.push_back({ ggml_get_name(t), { t->ne[1], t->ne[0] }, data.back().data() });
            }
        }
    }
    data.push_back({ a->scale });
    ts.push_back({ "lora.scale", { 1 }, data.back().data() });
    const std::vector<std::pair<std::string, std::string>> meta = {
        { "format", "flash-dit-lora-v1" }, { "rank", std::to_string(a->rank) },
        { "alpha", std::to_string(a->scale * a->rank) } };
    return st_write_file(path, ts, meta, STW_F32);
}

static void flash_dit_adapter_zero_grad(FlashDitAdapter * a) {
    for (auto & layer : a->grad) {
        for (FlashLoraPair & p : layer) {
            if (p.a) {
                ggml_backend_tensor_memset(p.a, 0, 0, ggml_nbytes(p.a));
                ggml_backend_tensor_memset(p.b, 0, 0, ggml_nbytes(p.b));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// One window: [caption, lyrics, vocal, time, audio frames], its inputs, the layer inputs and
// the gradient buffers, on the device.

struct FlashDitWindow {
    int                        prompt = 0, lyric = 0, audio = 0, total = 0, audio_start = 0;
    ggml_tensor *              value = nullptr, *target = nullptr, *source = nullptr;  // F32 [128, audio]
    ggml_tensor *              mask = nullptr, *marks = nullptr, *codes = nullptr;     // I32 [audio]
    ggml_tensor *              prompt_h = nullptr, *lyric_h = nullptr;                 // F32 [text hidden, n]
    ggml_tensor *              time = nullptr;                                         // F32 sinusoid
    ggml_tensor *              pos = nullptr, *rev = nullptr;                          // I32 [total]
    ggml_tensor *              zero_tail = nullptr, *zero_state = nullptr;             // delta conv and state
    std::vector<ggml_tensor *> h;  // layer inputs [hidden, total]; h[L] is the last layer's output
    ggml_tensor *              grad[2]  = { nullptr, nullptr };
    ggml_tensor *              velocity = nullptr;  // F32 [128, audio], written by the loss
    ggml_context *             ctx      = nullptr;
    ggml_backend_buffer_t      buf      = nullptr;
};

static void flash_dit_window_free(FlashDitWindow * w) {
    if (w->buf) {
        ggml_backend_buffer_free(w->buf);
    }
    if (w->ctx) {
        ggml_free(w->ctx);
    }
    *w = {};
}

static bool flash_dit_window_init(FlashDitWindow * w, const FlashDitTrain * m, ggml_backend_t backend, int prompt,
                                  int lyric, int audio) {
    *w             = {};
    w->prompt      = prompt;
    w->lyric       = lyric;
    w->audio       = audio;
    w->audio_start = prompt + lyric + 2;
    w->total       = w->audio_start + audio;
    const int L    = (int) m->t.layers.size();
    const flash::DitTower & t = m->t;
    ggml_init_params ip       = { (size_t) (L + 32) * ggml_tensor_overhead() + 1024, nullptr, true };
    w->ctx                    = ggml_init(ip);
    ggml_context * c          = w->ctx;
    w->value                  = ggml_new_tensor_2d(c, GGML_TYPE_F32, 128, audio);
    w->target                 = ggml_new_tensor_2d(c, GGML_TYPE_F32, 128, audio);
    w->source                 = ggml_new_tensor_2d(c, GGML_TYPE_F32, 128, audio);
    w->velocity               = ggml_new_tensor_2d(c, GGML_TYPE_F32, 128, audio);
    w->mask                   = ggml_new_tensor_1d(c, GGML_TYPE_I32, audio);
    w->marks                  = ggml_new_tensor_1d(c, GGML_TYPE_I32, audio);
    w->codes                  = ggml_new_tensor_1d(c, GGML_TYPE_I32, audio);
    w->prompt_h               = ggml_new_tensor_2d(c, GGML_TYPE_F32, m->text_hidden, prompt);
    w->lyric_h                = ggml_new_tensor_2d(c, GGML_TYPE_F32, m->text_hidden, lyric);
    w->time                   = ggml_new_tensor_2d(c, GGML_TYPE_F32, m->t0_w->ne[0], 1);
    w->pos                    = ggml_new_tensor_1d(c, GGML_TYPE_I32, w->total);
    w->rev                    = ggml_new_tensor_1d(c, GGML_TYPE_I32, w->total);
    w->zero_tail              = ggml_new_tensor_2d(c, GGML_TYPE_F32, m->channels, t.taps - 1);
    w->zero_state             = ggml_new_tensor_4d(c, GGML_TYPE_F32, t.delta_dim, t.delta_dim, t.delta_heads, 1);
    for (int i = 0; i <= L; i++) {
        w->h.push_back(ggml_new_tensor_2d(c, GGML_TYPE_F32, t.hidden, w->total));
    }
    w->grad[0] = ggml_new_tensor_2d(c, GGML_TYPE_F32, t.hidden, w->total);
    w->grad[1] = ggml_new_tensor_2d(c, GGML_TYPE_F32, t.hidden, w->total);
    w->buf     = ggml_backend_alloc_ctx_tensors(c, backend);
    if (!w->buf) {
        fprintf(stderr, "[Flash-DiT-Train] cannot allocate a window of %d rows\n", w->total);
        flash_dit_window_free(w);
        return false;
    }
    ggml_backend_buffer_clear(w->buf, 0);  // zero conv tail and delta state

    std::vector<int32_t> pos(w->total), rev(w->total);
    for (int i = 0; i < w->total; i++) {
        pos[i] = i;
        rev[i] = w->total - 1 - i;
    }
    ggml_backend_tensor_set(w->pos, pos.data(), 0, ggml_nbytes(w->pos));
    ggml_backend_tensor_set(w->rev, rev.data(), 0, ggml_nbytes(w->rev));
    return true;
}

// Time law of the training steps. Upstream's is unknown (Architect): uniform until the ear
// tests say otherwise.
enum class FlashDitTimeLaw { uniform };

static float flash_dit_sample_time(std::mt19937 & rng, FlashDitTimeLaw law) {
    (void) law;
    return std::uniform_real_distribution<float>(0.0f, 1.0f)(rng);
}

// One step's conditions, as inference builds them (dit-generate.h, flash-dit-base-loss): the
// silence table as source, mask 1, a time mark every fifth frame. x0, noise: [audio, 128];
// codes: [audio]; text: [n, text hidden] row-major, from dit_encode_text. Music tokens must
// be rows of the token table: the embedding lookup indexes with them unchecked.
static bool flash_dit_window_set(FlashDitWindow * w, const FlashDitTrain * m, const float * prompt_h,
                                 const float * lyric_h, const int32_t * codes, const float * x0, const float * noise,
                                 float time) {
    const int A = w->audio;
    for (int i = 0; i < A; i++) {
        if (codes[i] < 0 || codes[i] >= m->music_embed->ne[1]) {
            fprintf(stderr, "[Flash-DiT-Train] music token %d of the window is outside the vocabulary\n", i);
            return false;
        }
    }
    std::vector<float>   value((size_t) A * 128), target(value.size()), source(value.size());
    std::vector<int32_t> mask(A, 1), marks(A);
    for (size_t i = 0; i < value.size(); i++) {
        value[i]  = (1.0f - time) * x0[i] + time * noise[i];
        target[i] = noise[i] - x0[i];
    }
    for (int i = 0; i < A; i++) {
        std::copy_n(m->silence.data() + (size_t) (i % m->silence_rows) * 128, 128, source.data() + (size_t) i * 128);
        marks[i] = i % 5 == 0 ? std::min(i / 5 + 1, m->time_marks - 1) : 0;
    }
    // the sinusoid of dit_velocity: cosines, then sines, of time * frequency
    const int          half = (int) w->time->ne[0] / 2;
    std::vector<float> wave(2 * half);
    for (int i = 0; i < half; i++) {
        const float frequency = expf(-logf(10000.0f) * (float) i / (float) half);
        wave[i]               = cosf(time * frequency);
        wave[half + i]        = sinf(time * frequency);
    }
    ggml_backend_tensor_set(w->value, value.data(), 0, ggml_nbytes(w->value));
    ggml_backend_tensor_set(w->target, target.data(), 0, ggml_nbytes(w->target));
    ggml_backend_tensor_set(w->source, source.data(), 0, ggml_nbytes(w->source));
    ggml_backend_tensor_set(w->mask, mask.data(), 0, ggml_nbytes(w->mask));
    ggml_backend_tensor_set(w->marks, marks.data(), 0, ggml_nbytes(w->marks));
    ggml_backend_tensor_set(w->codes, codes, 0, ggml_nbytes(w->codes));
    ggml_backend_tensor_set(w->prompt_h, prompt_h, 0, ggml_nbytes(w->prompt_h));
    ggml_backend_tensor_set(w->lyric_h, lyric_h, 0, ggml_nbytes(w->lyric_h));
    ggml_backend_tensor_set(w->time, wave.data(), 0, ggml_nbytes(w->time));
    return true;
}

// ---------------------------------------------------------------------------------------
// Graph pieces.

// The backbone input, forward only (dit_build): [hidden, total].
static ggml_tensor * flash_dt_input(const FlashDitTrain * m, ggml_context * ctx, const FlashDitWindow * w) {
    using flash::dit_linear;
    ggml_tensor * target = dit_linear(ctx, m->target_w, m->target_b, w->value);
    ggml_tensor * fixed  = dit_linear(ctx, m->src_w, m->src_b, w->source);
    fixed                = ggml_concat(ctx, fixed, ggml_get_rows(ctx, m->mask_embed, w->mask), 0);
    fixed                = ggml_concat(ctx, fixed, ggml_get_rows(ctx, m->time_embed, w->marks), 0);
    ggml_tensor * frames = ggml_add(ctx, ggml_mul_mat(ctx, m->in_target, target), ggml_mul_mat(ctx, m->in_static, fixed));
    frames               = ggml_add(ctx, frames, m->in_b);
    frames = ggml_add(ctx, frames, ggml_mul_mat(ctx, m->music_proj, ggml_get_rows(ctx, m->music_embed, w->codes)));

    ggml_tensor * time = ggml_silu(ctx, dit_linear(ctx, m->t0_w, m->t0_b, w->time));
    time               = dit_linear(ctx, m->t2_w, m->t2_b, time);

    ggml_tensor * seq = dit_linear(ctx, m->prompt_w, m->prompt_b, w->prompt_h);
    seq               = ggml_concat(ctx, seq, dit_linear(ctx, m->lyric_w, m->lyric_b, w->lyric_h), 1);
    seq               = ggml_concat(ctx, seq, ggml_reshape_2d(ctx, m->null_vocal, m->t.hidden, 1), 1);
    seq               = ggml_concat(ctx, seq, time, 1);
    return ggml_concat(ctx, seq, frames, 1);
}

// Gated delta net, causal in the order of x: [hidden, S] -> [hidden, S]. query: the adapted
// post-SiLU query channels [key, S], for the refiner read.
static ggml_tensor * flash_dt_gdn(const FlashDitTrain * m, ggml_context * ctx, const flash::DitLayer & l,
                                  const FlashLoraPair * lora, float scale, ggml_tensor * x, const FlashDitWindow * w,
                                  ggml_tensor ** query) {
    const flash::DitTower & t = m->t;
    const int64_t           S = x->ne[1], D = t.delta_dim, H = t.delta_heads, key = D * H, tail = t.taps - 1;

    ggml_tensor * qkv = flash_lt_linear(ctx, l.qkv, lora[FLASH_DIT_LORA_QKV], scale, x);  // [channels, S]
    const int64_t ch  = qkv->ne[0];
    ggml_tensor * base = ggml_pad(ctx, w->zero_tail, 0, (int) S, 0, 0);  // [channels, tail + S], zeros
    ggml_tensor * xpad = ggml_acc(ctx, base, qkv, base->nb[1], base->nb[2], base->nb[3], tail * base->nb[1]);
    ggml_tensor * mixed = nullptr;
    for (int tap = 0; tap < t.taps; tap++) {
        ggml_tensor * shifted = ggml_view_2d(ctx, xpad, ch, S, xpad->nb[1], tap * xpad->nb[1]);
        ggml_tensor * weight  = ggml_view_1d(ctx, l.conv, ch, tap * l.conv->nb[1]);
        shifted               = ggml_mul(ctx, shifted, weight);
        mixed                 = mixed ? ggml_add(ctx, mixed, shifted) : shifted;
    }
    mixed = ggml_silu(ctx, mixed);  // [channels, S]

    const size_t  es = ggml_element_size(mixed);
    ggml_tensor * q  = ggml_cont(ctx, ggml_view_3d(ctx, mixed, D, H, S, D * es, mixed->nb[1], 0));
    ggml_tensor * k  = ggml_cont(ctx, ggml_view_3d(ctx, mixed, D, H, S, D * es, mixed->nb[1], key * es));
    ggml_tensor * v  = ggml_cont(ctx, ggml_view_3d(ctx, mixed, D, H, S, D * es, mixed->nb[1], 2 * key * es));
    if (query) {
        *query = ggml_reshape_2d(ctx, q, key, S);
    }
    q = ggml_reshape_4d(ctx, flash_lm_l2(ctx, q, 1e-6f), D, H, S, 1);
    k = ggml_reshape_4d(ctx, flash_lm_l2(ctx, k, 1e-6f), D, H, S, 1);
    v = ggml_reshape_4d(ctx, v, D, H, S, 1);

    ggml_tensor * decay = flash_lt_linear(ctx, l.a, lora[FLASH_DIT_LORA_A], scale, x);
    decay = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, decay, l.dt_bias)), l.decay);
    decay = ggml_reshape_4d(ctx, decay, 1, H, S, 1);
    ggml_tensor * beta = ggml_sigmoid(ctx, flash_lt_linear(ctx, l.b, lora[FLASH_DIT_LORA_B], scale, x));
    beta               = ggml_reshape_4d(ctx, beta, 1, H, S, 1);

    ggml_tensor * r   = ggml_gated_delta_net(ctx, q, k, v, decay, beta, w->zero_state, 1);
    ggml_tensor * out = ggml_view_4d(ctx, r, D, H, S, 1, ggml_row_size(r->type, D), ggml_row_size(r->type, D * H),
                                     ggml_row_size(r->type, D * H * S), 0);
    out               = ggml_mul(ctx, ggml_rms_norm(ctx, out, t.eps), l.gdn_norm);
    ggml_tensor * z   = flash_lt_linear(ctx, l.z, lora[FLASH_DIT_LORA_Z], scale, x);
    out               = ggml_mul(ctx, out, ggml_silu(ctx, ggml_reshape_4d(ctx, z, D, H, S, 1)));
    return flash_lt_linear(ctx, l.out, lora[FLASH_DIT_LORA_OUT], scale, ggml_reshape_2d(ctx, out, key, S));
}

// Gated attention, unmasked, exact: [hidden, S] -> [hidden, S]. query: the query after norm
// and RoPE [D * heads, S], for the refiner read.
static ggml_tensor * flash_dt_attention(const FlashDitTrain * m, ggml_context * ctx, const flash::DitLayer & l,
                                        const FlashLoraPair * lora, float scale, ggml_tensor * x,
                                        const FlashDitWindow * w, ggml_tensor ** query) {
    const flash::DitTower & t = m->t;
    const int64_t           S = x->ne[1], D = t.head_dim, H = t.heads, Hkv = t.kv_heads;

    ggml_tensor * qg   = flash_lt_linear(ctx, l.q, lora[FLASH_DIT_LORA_Q], scale, x);  // per head: D query, D gate
    const size_t  es   = ggml_element_size(qg);
    ggml_tensor * q    = ggml_cont(ctx, ggml_view_3d(ctx, qg, D, H, S, es * D * 2, qg->nb[1], 0));
    ggml_tensor * gate = ggml_cont(ctx, ggml_view_3d(ctx, qg, D, H, S, es * D * 2, qg->nb[1], es * D));
    ggml_tensor * k    = ggml_reshape_3d(ctx, flash_lt_linear(ctx, l.k, lora[FLASH_DIT_LORA_K], scale, x), D, Hkv, S);
    ggml_tensor * v    = ggml_reshape_3d(ctx, flash_lt_linear(ctx, l.v, lora[FLASH_DIT_LORA_V], scale, x), D, Hkv, S);
    q                  = flash::dit_norm(ctx, q, l.q_norm, t.eps);
    k                  = flash::dit_norm(ctx, k, l.k_norm, t.eps);
    q = ggml_rope_ext(ctx, q, w->pos, nullptr, t.rope_dims, GGML_ROPE_TYPE_NEOX, 0, t.rope_theta, 1.0f, 0.0f, 1.0f,
                      0.0f, 0.0f);
    k = ggml_rope_ext(ctx, k, w->pos, nullptr, t.rope_dims, GGML_ROPE_TYPE_NEOX, 0, t.rope_theta, 1.0f, 0.0f, 1.0f,
                      0.0f, 0.0f);
    if (query) {
        *query = ggml_reshape_2d(ctx, q, D * H, S);
    }
    q                = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));                            // [D, S, H]
    ggml_tensor * kf = flash_lt_expand_heads(ctx, ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3)), (int) H);
    ggml_tensor * vf = flash_lt_expand_heads(ctx, ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3)), (int) H);
    vf               = ggml_cont(ctx, ggml_transpose(ctx, vf));  // [S, D, H]

    ggml_tensor * s = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, kf, q), nullptr, 1.0f / sqrtf((float) D), 0.0f);
    ggml_tensor * a = ggml_cont(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, vf, s), 0, 2, 1, 3));  // [D, H, S]
    a               = ggml_mul(ctx, a, ggml_sigmoid(ctx, gate));
    return flash_lt_linear(ctx, l.o, lora[FLASH_DIT_LORA_O], scale, ggml_reshape_2d(ctx, a, D * H, S));
}

// The refiner read on the audio rows of `mixed` [width, S]: exact attention of each audio
// row's query (heads of `dim`) over the layer's 16 frozen rows, times the stored scale,
// added in with ACC. The rows before `prefix` (text, vocal, time) pass unchanged.
static ggml_tensor * flash_dt_refiner(ggml_context * ctx, const flash::DitLayer & l, ggml_tensor * query,
                                      ggml_tensor * mixed, int64_t prefix, int64_t dim) {
    const int64_t width = mixed->ne[0], audio = mixed->ne[1] - prefix, heads = width / dim;
    ggml_tensor * q = ggml_view_2d(ctx, query, width, audio, query->nb[1], prefix * query->nb[1]);
    q = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, ggml_cont(ctx, q), dim, heads, audio), 0, 2, 1, 3));
    // stored as 16 rows of heads x dim
    ggml_tensor * k  = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, l.refiner_key, dim, heads, 16), 0, 2, 1, 3));
    ggml_tensor * vT = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, l.refiner_value, dim, heads, 16), 1, 2, 0, 3));
    ggml_tensor * s  = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, k, q), nullptr, 1.0f / sqrtf((float) dim), 0.0f);
    ggml_tensor * o  = ggml_cont(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, vT, s), 0, 2, 1, 3));  // [dim, heads, audio]
    o                = ggml_mul(ctx, ggml_reshape_2d(ctx, o, width, audio), l.refiner_scale);
    return ggml_acc(ctx, mixed, o, mixed->nb[1], mixed->nb[2], mixed->nb[3], prefix * mixed->nb[1]);
}

// Backbone layer i on input x [hidden, total] (Tower.forward / dit_tower).
static ggml_tensor * flash_dt_layer(const FlashDitTrain * m, const FlashDitAdapter * a, ggml_context * ctx, int i,
                                    ggml_tensor * x, const FlashDitWindow * w) {
    const flash::DitTower & t      = m->t;
    const flash::DitLayer & l      = t.layers[i];
    const FlashLoraPair *   lora   = a->w[i];
    ggml_tensor *           normed = flash::dit_norm(ctx, x, l.norm1, t.eps);
    ggml_tensor *           query  = nullptr;
    ggml_tensor **          want   = l.refiner_key ? &query : nullptr;
    ggml_tensor *           update;
    if (l.q) {
        update = flash_dt_attention(m, ctx, l, lora, a->scale, normed, w, want);
    } else if (i % 2) {
        update = ggml_get_rows(ctx, flash_dt_gdn(m, ctx, l, lora, a->scale, ggml_get_rows(ctx, normed, w->rev), w, want),
                               w->rev);
        if (query) {
            query = ggml_get_rows(ctx, query, w->rev);
        }
    } else {
        update = flash_dt_gdn(m, ctx, l, lora, a->scale, normed, w, want);
    }
    if (query) {
        update = flash_dt_refiner(ctx, l, query, update, w->audio_start, l.q ? t.head_dim : t.delta_dim);
    }
    x                   = ggml_add(ctx, x, update);
    normed              = flash::dit_norm(ctx, x, l.norm2, t.eps);
    ggml_tensor * inner = ggml_swiglu_split(ctx, flash_lt_linear(ctx, l.gate, lora[FLASH_DIT_LORA_GATE], a->scale, normed),
                                            flash_lt_linear(ctx, l.up, lora[FLASH_DIT_LORA_UP], a->scale, normed));
    return ggml_add(ctx, x, flash_lt_linear(ctx, l.down, lora[FLASH_DIT_LORA_DOWN], a->scale, inner));
}

// Final norm, the audio rows, proj_out and the flow head: velocity [128, audio].
static ggml_tensor * flash_dt_velocity(const FlashDitTrain * m, ggml_context * ctx, ggml_tensor * h,
                                       const FlashDitWindow * w) {
    ggml_tensor * x = flash::dit_norm(ctx, h, m->t.norm, m->t.eps);
    x = ggml_cont(ctx, ggml_view_2d(ctx, x, m->t.hidden, w->audio, x->nb[1], (size_t) w->audio_start * x->nb[1]));
    return flash::dit_linear(ctx, m->flow_w, m->flow_b, flash::dit_linear(ctx, m->out_w, m->out_b, x));
}

// ---------------------------------------------------------------------------------------
// The walker. Execution (FlashTrainExec, one backend, no scheduler) is the LM trainer's.

// Strict F32 sends every MUL_MAT of a graph, the backward's included, to cuBLAS in F32 with
// its default math mode; the LoRA factor gradients (OUT_PROD) stay TF32 either way. Without
// it CUDA runs F32 weights on TF32 and F16 weights in F16 compute, where the flow loss's small
// gradients (a mean over every latent value) underflow. Gate 3 on CUDA, min factor cosine:
// F32 weights 0.9927 TF32 / 0.9992 strict; native weights 0.838 default / 0.9995 strict, at
// about the same step time. On by default; the gate's --tf32 turns it off.
static bool & flash_dit_strict_f32() {
    static bool on = true;
    return on;
}

static bool flash_dt_compute(FlashTrainExec * x, ggml_cgraph * gf, bool backward, const char * what) {
    for (int i = 0; flash_dit_strict_f32() && i < ggml_graph_n_nodes(gf); i++) {
        if (ggml_graph_node(gf, i)->op == GGML_OP_MUL_MAT) {
            ggml_mul_mat_set_hint(ggml_graph_node(gf, i), GGML_HINT_STRICT_F32);
        }
    }
    return flash_train_compute(x, gf, backward, what);
}

// Backbone input and every layer's output, adapter on.
static bool flash_dit_forward(FlashTrainExec * x, const FlashDitTrain * m, const FlashDitAdapter * a,
                              FlashDitWindow * w) {
    {
        FlashTrainCtx c;
        ggml_cgraph * gf = ggml_new_graph_custom(c.ctx, 1024, false);
        ggml_build_forward_expand(gf, ggml_cpy(c.ctx, flash_dt_input(m, c.ctx, w), w->h[0]));
        if (!flash_dt_compute(x, gf, false, "backbone input")) {
            return false;
        }
    }
    for (int i = 0; i < (int) m->t.layers.size(); i++) {
        FlashTrainCtx c;
        ggml_cgraph * gf = ggml_new_graph_custom(c.ctx, FLASH_TRAIN_NODES, false);
        ggml_build_forward_expand(gf, ggml_cpy(c.ctx, flash_dt_layer(m, a, c.ctx, i, w->h[i], w), w->h[i + 1]));
        if (!flash_dt_compute(x, gf, false, "layer forward")) {
            return false;
        }
    }
    return true;
}

// Backward after flash_dit_forward on the same window. Adds the LoRA gradients into a->grad,
// writes the velocity into w->velocity and the flow loss into *loss.
static bool flash_dit_backward(FlashTrainExec * x, const FlashDitTrain * m, FlashDitAdapter * a, FlashDitWindow * w,
                               float * loss) {
    const int L   = (int) m->t.layers.size();
    int       cur = 0;  // w->grad[cur] holds the gradient on the current layer's output
    {
        FlashTrainCtx   c;
        FlashParamGuard ph(w->h[L]);
        ggml_tensor *   v  = flash_dt_velocity(m, c.ctx, w->h[L], w);
        ggml_tensor *   l  = ggml_scale(c.ctx, ggml_sum(c.ctx, ggml_sqr(c.ctx, ggml_sub(c.ctx, v, w->target))),
                                        1.0f / (float) ggml_nelements(w->target));
        ggml_cgraph *   gf = ggml_new_graph_custom(c.ctx, 1024, true);
        ggml_set_loss(l);
        ggml_set_output(l);
        ggml_build_forward_expand(gf, l);
        ggml_build_backward_expand(c.ctx, gf, nullptr);
        ggml_build_forward_expand(gf, ggml_cpy(c.ctx, v, w->velocity));
        ggml_build_forward_expand(gf, ggml_cpy(c.ctx, ggml_graph_get_grad(gf, w->h[L]), w->grad[cur]));
        if (!flash_dt_compute(x, gf, true, "flow loss backward")) {
            return false;
        }
        if (loss && !x->dry) {
            ggml_backend_tensor_get(l, loss, 0, sizeof(float));
        }
    }
    for (int i = L - 1; i >= 0; i--) {
        FlashTrainCtx   c;
        FlashParamGuard px(i > 0 ? w->h[i] : nullptr);
        ggml_tensor *   out = flash_dt_layer(m, a, c.ctx, i, w->h[i], w);
        ggml_tensor *   l   = ggml_sum(c.ctx, ggml_mul(c.ctx, out, w->grad[cur]));
        ggml_cgraph *   gf  = ggml_new_graph_custom(c.ctx, FLASH_TRAIN_NODES, true);
        ggml_set_loss(l);
        ggml_build_forward_expand(gf, l);
        ggml_build_backward_expand(c.ctx, gf, nullptr);
        auto sink = [&](ggml_tensor * p, ggml_tensor * dst, bool add) {
            ggml_tensor * g = ggml_graph_get_grad(gf, p);
            if (!g) {
                return false;
            }
            ggml_build_forward_expand(gf, ggml_cpy(c.ctx, add ? ggml_add(c.ctx, dst, g) : g, dst));
            return true;
        };
        bool ok = true;
        for (int s = 0; s < FLASH_DIT_LORA_SLOTS; s++) {
            const FlashLoraPair & p = a->w[i][s];
            if (p.a) {
                ok = ok && sink(p.a, a->grad[i][s].a, true) && sink(p.b, a->grad[i][s].b, true);
            }
        }
        if (i > 0) {
            ok = ok && sink(w->h[i], w->grad[cur ^ 1], false);
        }
        if (!ok) {
            x->error = "layer backward: a parameter has no gradient";
            return false;
        }
        if (!flash_dt_compute(x, gf, true, "layer backward")) {
            return false;
        }
        cur ^= 1;
    }
    return true;
}

// Build every graph a step uses on a tiny window and check the backend runs all of it.
// GGML_BACKWARD_MM=1 makes activation gradients of frozen F16/BF16 weights a mul_mat
// (OUT_PROD has no F16 kernel on CUDA); set before the first backward build.
static bool flash_dit_train_probe(const FlashDitTrain * m, FlashDitAdapter * a, ggml_backend_t backend,
                                  std::string * error) {
#ifdef _WIN32
    _putenv_s("GGML_BACKWARD_MM", "1");
#else
    setenv("GGML_BACKWARD_MM", "1", 1);
#endif
    FlashDitWindow win;
    FlashTrainExec x;
    x.backend = backend;
    x.dry     = true;
    // the dry run builds but never computes, so the window needs no data
    bool ok = flash_dit_window_init(&win, m, backend, 2, 2, 8) && flash_dit_forward(&x, m, a, &win) &&
              flash_dit_backward(&x, m, a, &win, nullptr);
    if (!ok && error) {
        *error = x.error.empty() ? "cannot allocate the probe window" : x.error;
    }
    flash_dit_window_free(&win);
    return ok;
}
