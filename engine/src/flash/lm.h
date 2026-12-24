#pragma once
// Flash LM: ACE Music v1 Flash's looped Qwen3.5 language model on GGML.
//
// The graph follows llama.cpp's qwen35.cpp with ACE Music's llama.patch
// (ACE-Music-V1-Flash at dd00bae, Copyright ACE Music, Apache-2.0): a prelude of
// loop_start layers, a core of loop_length layers visited 1 to FLASH_LM_MAX_VISITS times, then a
// coda. The GGUF stores loop_depth (3) visits; visits past that run beyond the trained range.
// Three of every four layers are gated delta nets, every fourth is full attention.
// The first core visit starts from a learned per-position state; the prelude's output
// enters every visit through one projected write vector, with the part of the decayed
// state that lies along it removed (orthogonal injection).
//
// Every executed layer keeps its own cache slot (KV, or conv and delta state), indexed
// by its layer number in the GGUF, so later visits of the core have their own state.
// Visits past loop_depth take slots n_layer and up, after the coda, allocated per depth.
// One sequence per model. The head scores only the rows of the stage's range.

#include <string>  // backend.h uses std::wstring without including it

#include "../backend.h"
#include "../gguf-weights.h"
#include "../graph-arena.h"
#include "../safetensors.h"
#include "flash-adapter-scales.h"
#include "flash-adapter-sites.h"
#include "flash-safetensors.h"
#include "../static-graph.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <vector>

#define FLASH_LM_MAX_LAYERS 96
#define FLASH_LM_MAX_VISITS 8
#define FLASH_LM_NODES      16384

// The attention head that follows the lyric while the music is written (flash-align.h): of the 64 heads in
// the full-attention layers at depth 2, the one with the lowest line error on its worst song. The slot is
// in the coda, so every depth runs it.
#define FLASH_LM_LYRIC_SLOT 35
#define FLASH_LM_LYRIC_HEAD 4

// Adapter (ace-train flash-lm-train): LoRA, DoRA or LoKr on GGUF tensors (flash-adapter-sites.h),
// y = W x + scale * B (A x) for LoRA, A as ggml [in, r] and B as [r, out] (torch (r, in) and
// (out, r)). One site per GGUF tensor, fused tensors included (qkv then z, beta then alpha).
// Core layers share their site across loop visits.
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

static FlashAdapterGroup flash_lora_slot_group(int slot) {
    return slot >= FLASH_LORA_FFN_GATE ? FLASH_GROUP_MLP : slot <= FLASH_LORA_SSM_OUT ? FLASH_GROUP_DELTA : FLASH_GROUP_ATTN;
}

struct FlashLMLayer {
    bool          recurrent;
    ggml_tensor * attn_norm, *post_norm, *ffn_gate, *ffn_up, *ffn_down;
    // gated delta net
    ggml_tensor * qkv_gate, *beta_alpha, *conv1d, *dt_bias, *ssm_a, *ssm_norm, *ssm_out;
    // full attention
    ggml_tensor * wq, *wk, *wv, *wo, *q_norm, *k_norm;
    FlashLoraPair lora[FLASH_LORA_SLOTS];  // inference adapter site, empty unless flash_lm_load_lora
};

// The decode graph, replayed while its shape holds (window, head range).
struct FlashLMDecode {
    bool          built = false;
    int           n_kv_pad = 0, first = 0, count = 0;
    ggml_cgraph * gf = nullptr;
    ggml_tensor * tok = nullptr, *pos = nullptr, *rows = nullptr, *mask = nullptr, *out = nullptr;
    StaticGraph   graph;
};

// What sequences on one copy of the weights have in common (flash_lm_share).
struct FlashLMModel {
    int   n_embd, n_ff, n_head, n_head_kv, head_dim, n_rot, n_layer, n_vocab, n_ctx_train;
    int   rope_sections[4];
    float rope_base, eps;
    int   d_conv, d_state, n_group, dt_rank, d_inner;
    int   loop_start, loop_length, loop_depth;
    float ortho_eps;
    int   max_ctx;

    FlashLMLayer  layers[FLASH_LM_MAX_LAYERS];  // later core visits alias the first visit's weights
    ggml_tensor * tok_embd, *output_norm, *loop_proj, *loop_scale, *loop_decay, *loop_initial;

    float              lora_base;   // the adapter file's alpha / rank
    FlashAdapterScales lora_dials;  // master, group and third dials the pairs' scales were filled from
};

struct FlashLM : FlashLMModel {
    bool shared;  // the weights and adapter are another FlashLM's (flash_lm_share), the backends its own

    WeightCtx            wctx;
    GGUFModel            gf;
    ggml_backend_t       backend, cpu_backend;
    ggml_backend_sched_t sched;

    int                   visits;  // core visits used now, 1..FLASH_LM_MAX_VISITS
    int                   n_past;
    ggml_context *        state_ctx;
    ggml_backend_buffer_t state_buf;
    ggml_tensor *         k_cache[FLASH_LM_MAX_LAYERS], *v_cache[FLASH_LM_MAX_LAYERS];
    ggml_tensor *         conv_state[FLASH_LM_MAX_LAYERS], *ssm_state[FLASH_LM_MAX_LAYERS];
    int                   extra_slots;  // slots from n_layer on, for visits past loop_depth
    ggml_context *        extra_ctx;
    ggml_backend_buffer_t extra_buf;
    ggml_context *        track_ctx;  // the lyric head's queries by position, once flash_lm_track has run
    ggml_backend_buffer_t track_buf;
    ggml_tensor *         track_q;

    GraphArena    arena_prefill, arena_decode;
    FlashLMDecode dec;

    ggml_context *        lora_ctx;
    ggml_backend_buffer_t lora_buf;
};

static int flash_lm_conv_channels(const FlashLM * m) {
    return 2 * m->n_group * m->d_state + m->d_inner;
}

// Every slot a core visit can alias: the GGUF's layers plus room for visits past loop_depth.
static int flash_lm_n_slots(const FlashLM * m) {
    return m->n_layer + m->loop_length * std::max(0, FLASH_LM_MAX_VISITS - m->loop_depth);
}

// The GGUF block whose weights slot il runs.
static int flash_lm_owner(const FlashLM * m, int il) {
    const int stored_end = m->loop_start + m->loop_length * m->loop_depth;
    if (il >= m->n_layer) {
        return m->loop_start + (il - m->n_layer) % m->loop_length;
    }
    return il >= m->loop_start + m->loop_length && il < stored_end ? m->loop_start + (il - m->loop_start) % m->loop_length :
                                                                    il;
}

// Slot il opens a core visit (the injection runs before it).
static bool flash_lm_visit_start(const FlashLM * m, int il) {
    if (il >= m->n_layer) {
        return (il - m->n_layer) % m->loop_length == 0;
    }
    return il >= m->loop_start && il < m->loop_start + m->loop_length * m->loop_depth &&
           (il - m->loop_start) % m->loop_length == 0;
}

// Slot numbers in execution order for the current visit count: prelude and the stored visits at
// their GGUF numbers, visits past loop_depth at n_layer and up, then the coda at its GGUF numbers.
static std::vector<int> flash_lm_schedule(const FlashLM * m) {
    const int        active_end = m->loop_start + m->loop_length * std::min(m->visits, m->loop_depth);
    const int        stored_end = m->loop_start + m->loop_length * m->loop_depth;
    std::vector<int> order;
    for (int il = 0; il < active_end; il++) {
        order.push_back(il);
    }
    for (int il = m->n_layer; il < m->n_layer + m->extra_slots; il++) {
        order.push_back(il);
    }
    for (int il = stored_end; il < m->n_layer; il++) {
        order.push_back(il);
    }
    return order;
}

static void flash_lm_free_extra(FlashLM * m) {
    for (int il = m->n_layer; il < FLASH_LM_MAX_LAYERS; il++) {
        m->k_cache[il] = m->v_cache[il] = m->conv_state[il] = m->ssm_state[il] = nullptr;
    }
    if (m->extra_buf) {
        ggml_backend_buffer_free(m->extra_buf);
    }
    if (m->extra_ctx) {
        ggml_free(m->extra_ctx);
    }
    m->extra_buf   = nullptr;
    m->extra_ctx   = nullptr;
    m->extra_slots = 0;
}

static bool flash_lm_set_visits(FlashLM * m, int visits) {
    if (visits < 1 || visits > FLASH_LM_MAX_VISITS) {
        fprintf(stderr, "[Flash-LM] depth %d outside 1..%d\n", visits, FLASH_LM_MAX_VISITS);
        return false;
    }
    // New visits would have no state for the prefix, and the coda's was built at the old depth.
    if (m->n_past != 0) {
        fprintf(stderr, "[Flash-LM] reset the sequence before changing depth\n");
        return false;
    }
    if (m->dec.graph.galloc || m->dec.graph.sched_allocated) {
        static_graph_release(&m->dec.graph, m->sched);
    }
    m->dec.built = false;
    // Visits past the stored ones get their own cache slots after the coda, sized for this depth.
    const int need = m->loop_length * std::max(0, visits - m->loop_depth);
    if (need != m->extra_slots) {
        flash_lm_free_extra(m);
        if (need > 0) {
            ggml_init_params sp = { (size_t) 4 * need * ggml_tensor_overhead() + 1024, nullptr, true };
            m->extra_ctx        = ggml_init(sp);
            const int conv_ch   = flash_lm_conv_channels(m);
            for (int il = m->n_layer; il < m->n_layer + need; il++) {
                if (m->layers[il].recurrent) {
                    m->conv_state[il] = ggml_new_tensor_2d(m->extra_ctx, GGML_TYPE_F32, m->d_conv - 1, conv_ch);
                    m->ssm_state[il]  = ggml_new_tensor_1d(m->extra_ctx, GGML_TYPE_F32,
                                                           (int64_t) m->d_state * m->d_state * m->dt_rank);
                } else {
                    m->k_cache[il] = ggml_new_tensor_3d(m->extra_ctx, GGML_TYPE_F16, m->head_dim, m->max_ctx, m->n_head_kv);
                    m->v_cache[il] = ggml_new_tensor_3d(m->extra_ctx, GGML_TYPE_F16, m->head_dim, m->max_ctx, m->n_head_kv);
                }
            }
            m->extra_buf = ggml_backend_alloc_ctx_tensors(m->extra_ctx, m->backend);
            if (!m->extra_buf) {
                fprintf(stderr, "[Flash-LM] cannot allocate the cache for depth %d\n", visits);
                flash_lm_free_extra(m);
                return false;
            }
            ggml_backend_buffer_clear(m->extra_buf, 0);  // masked KV columns must still hold finite values
            m->extra_slots = need;
            fprintf(stderr, "[Flash-LM] depth %d is past the %d visits the model was trained for; cache +%.1f MB\n",
                    visits, m->loop_depth, ggml_backend_buffer_get_size(m->extra_buf) / 1048576.0);
        }
    }
    m->visits = visits;
    return true;
}

static void flash_lm_free(FlashLM * m) {
    if (m->dec.graph.galloc || m->dec.graph.sched_allocated) {
        static_graph_release(&m->dec.graph, m->sched);
    }
    graph_arena_free(&m->arena_prefill);
    graph_arena_free(&m->arena_decode);
    flash_lm_free_extra(m);
    if (m->track_buf) {
        ggml_backend_buffer_free(m->track_buf);
    }
    if (m->track_ctx) {
        ggml_free(m->track_ctx);
    }
    if (m->lora_buf) {
        ggml_backend_buffer_free(m->lora_buf);
    }
    if (m->lora_ctx) {
        ggml_free(m->lora_ctx);
    }
    if (m->state_buf) {
        ggml_backend_buffer_free(m->state_buf);
    }
    if (m->state_ctx) {
        ggml_free(m->state_ctx);
    }
    if (m->sched) {
        ggml_backend_sched_free(m->sched);
    }
    wctx_free(&m->wctx);
    gf_close(&m->gf);
    if (m->shared) {
        ggml_backend_free(m->backend);
        ggml_backend_free(m->cpu_backend);
    } else if (m->backend) {
        backend_release(m->backend, m->cpu_backend);
    }
    *m = {};
}

// Clear the sequence: position 0, zero recurrent state. KV past n_past is masked.
static void flash_lm_reset(FlashLM * m) {
    m->n_past = 0;
    for (int il = 0; il < m->n_layer + m->extra_slots; il++) {
        if (m->conv_state[il]) {
            ggml_backend_tensor_memset(m->conv_state[il], 0, 0, ggml_nbytes(m->conv_state[il]));
            ggml_backend_tensor_memset(m->ssm_state[il], 0, 0, ggml_nbytes(m->ssm_state[il]));
        }
    }
}

// The caches, graph arenas and visit count of a model whose weights are in place.
static bool flash_lm_alloc_state(FlashLM * m, int visits) {
    // One cache slot per stored layer number, every visit included.
    ggml_init_params sp = { (size_t) 4 * FLASH_LM_MAX_LAYERS * ggml_tensor_overhead() + 1024, nullptr, true };
    m->state_ctx        = ggml_init(sp);
    const int conv_ch   = flash_lm_conv_channels(m);
    for (int il = 0; il < m->n_layer; il++) {
        if (m->layers[il].recurrent) {
            m->conv_state[il] = ggml_new_tensor_2d(m->state_ctx, GGML_TYPE_F32, m->d_conv - 1, conv_ch);
            m->ssm_state[il]  = ggml_new_tensor_1d(m->state_ctx, GGML_TYPE_F32,
                                                   (int64_t) m->d_state * m->d_state * m->dt_rank);
        } else {
            m->k_cache[il] = ggml_new_tensor_3d(m->state_ctx, GGML_TYPE_F16, m->head_dim, m->max_ctx, m->n_head_kv);
            m->v_cache[il] = ggml_new_tensor_3d(m->state_ctx, GGML_TYPE_F16, m->head_dim, m->max_ctx, m->n_head_kv);
        }
    }
    m->state_buf = ggml_backend_alloc_ctx_tensors(m->state_ctx, m->backend);
    if (!m->state_buf) {
        fprintf(stderr, "[Flash-LM] cannot allocate the %d-token cache\n", m->max_ctx);
        return false;
    }
    // Masked KV columns must still hold finite values.
    ggml_backend_buffer_clear(m->state_buf, 0);
    return graph_arena_init(&m->arena_prefill, FLASH_LM_NODES) && graph_arena_init(&m->arena_decode, FLASH_LM_NODES) &&
           flash_lm_set_visits(m, visits);
}

static bool flash_lm_load(FlashLM * m, const char * path, int max_ctx, int visits) {
    *m = {};
    gguf_init_params gp  = { true, nullptr };
    gguf_context *   hdr = gguf_init_from_file(path, gp);
    const char *     fam = hdr ? flash_gguf_family(hdr) : nullptr;
    const bool       ok  = fam && !strcmp(fam, "Flash LM");
    if (hdr) {
        gguf_free(hdr);
    }
    if (!ok || !gf_load(&m->gf, path)) {
        fprintf(stderr, "[Flash-LM] %s is not a Flash LM GGUF\n", path);
        return false;
    }
    const GGUFModel & g = m->gf;
    m->n_layer          = (int) gf_get_u32(g, "qwen35.block_count") - (int) gf_get_u32(g, "qwen35.nextn_predict_layers");
    m->n_embd           = (int) gf_get_u32(g, "qwen35.embedding_length");
    m->n_ff             = (int) gf_get_u32(g, "qwen35.feed_forward_length");
    m->n_head           = (int) gf_get_u32(g, "qwen35.attention.head_count");
    m->n_head_kv        = (int) gf_get_u32(g, "qwen35.attention.head_count_kv");
    m->head_dim         = (int) gf_get_u32(g, "qwen35.attention.key_length");
    m->n_rot            = (int) gf_get_u32(g, "qwen35.rope.dimension_count");
    m->n_ctx_train      = (int) gf_get_u32(g, "qwen35.context_length");
    m->rope_base        = gf_get_f32(g, "qwen35.rope.freq_base");
    m->eps              = gf_get_f32(g, "qwen35.attention.layer_norm_rms_epsilon");
    m->d_conv           = (int) gf_get_u32(g, "qwen35.ssm.conv_kernel");
    m->d_state          = (int) gf_get_u32(g, "qwen35.ssm.state_size");
    m->n_group          = (int) gf_get_u32(g, "qwen35.ssm.group_count");
    m->dt_rank          = (int) gf_get_u32(g, "qwen35.ssm.time_step_rank");
    m->d_inner          = (int) gf_get_u32(g, "qwen35.ssm.inner_size");
    m->loop_start       = (int) gf_get_u32(g, "qwen35.loop.start");
    m->loop_length      = (int) gf_get_u32(g, "qwen35.loop.length");
    m->loop_depth       = (int) gf_get_u32(g, "qwen35.loop.depth");
    m->ortho_eps        = gf_get_f32(g, "qwen35.loop.ortho_epsilon");
    m->max_ctx          = max_ctx;

    int64_t sec = gguf_find_key(g.gguf, "qwen35.rope.dimension_sections");
    int64_t rec = gguf_find_key(g.gguf, "qwen35.attention.recurrent_layers");
    if (m->loop_depth < 1 || m->loop_length < 1 ||
        m->n_layer + m->loop_length * std::max(0, FLASH_LM_MAX_VISITS - m->loop_depth) > FLASH_LM_MAX_LAYERS || sec < 0 || rec < 0 ||
        gguf_get_arr_n(g.gguf, sec) != 4 || (int) gguf_get_arr_n(g.gguf, rec) < m->n_layer ||
        m->d_inner != m->dt_rank * m->d_state || m->head_dim * m->n_head != m->n_embd || max_ctx > m->n_ctx_train) {
        fprintf(stderr, "[Flash-LM] unsupported loop or layer metadata in %s\n", path);
        gf_close(&m->gf);
        return false;
    }
    memcpy(m->rope_sections, gguf_get_arr_data(g.gguf, sec), sizeof(m->rope_sections));
    const int8_t * recurrent = (const int8_t *) gguf_get_arr_data(g.gguf, rec);

    BackendPair bp = backend_init("Flash-LM");
    m->backend     = bp.backend;
    m->cpu_backend = bp.cpu_backend;
    m->sched       = backend_sched_new(bp, FLASH_LM_NODES);
    if (flash_eval_callback) {
        ggml_backend_sched_set_eval_callback(m->sched, flash_eval_callback, flash_eval_data);
    }

    wctx_init(&m->wctx, (int) gguf_get_n_tensors(g.gguf));
    // The shared loaders exit on a missing tensor; check first so the caller gets an error.
    int  missing = 0;
    auto load    = [&](const std::string & name, bool f32) -> ggml_tensor * {
        if (gguf_find_tensor(g.gguf, name.c_str()) < 0) {
            fprintf(stderr, "[Flash-LM] %s: tensor %s missing\n", path, name.c_str());
            missing++;
            return nullptr;
        }
        return f32 ? gf_load_tensor_f32(&m->wctx, g, name) : gf_load_tensor(&m->wctx, g, name);
    };
    m->tok_embd     = load("token_embd.weight", false);
    m->output_norm  = load("output_norm.weight", true);
    m->loop_proj    = load("loop.projection", false);
    m->loop_scale   = load("loop.scale", true);
    m->loop_decay   = load("loop.decay", true);
    m->loop_initial = load("loop.initial_state", true);

    const int stored_end = m->loop_start + m->loop_length * m->loop_depth;
    for (int il = 0; il < m->n_layer; il++) {
        FlashLMLayer & L = m->layers[il];
        if (il >= m->loop_start + m->loop_length && il < stored_end) {
            L = m->layers[m->loop_start + (il - m->loop_start) % m->loop_length];
            continue;
        }
        auto name = [&](const char * suffix) { return "blk." + std::to_string(il) + "." + suffix; };
        L           = {};
        L.recurrent = recurrent[il] != 0;
        L.attn_norm = load(name("attn_norm.weight"), true);
        L.post_norm = load(name("post_attention_norm.weight"), true);
        L.ffn_gate  = load(name("ffn_gate.weight"), false);
        L.ffn_up    = load(name("ffn_up.weight"), false);
        L.ffn_down  = load(name("ffn_down.weight"), false);
        if (L.recurrent) {
            L.qkv_gate   = load(name("attn_qkv_gate.weight"), false);
            L.beta_alpha = load(name("ssm_beta_alpha.weight"), false);
            L.conv1d     = load(name("ssm_conv1d.weight"), true);
            L.dt_bias    = load(name("ssm_dt.bias"), true);
            L.ssm_a      = load(name("ssm_a"), true);
            L.ssm_norm   = load(name("ssm_norm.weight"), true);
            L.ssm_out    = load(name("ssm_out.weight"), false);
        } else {
            L.wq     = load(name("attn_q.weight"), false);
            L.wk     = load(name("attn_k.weight"), false);
            L.wv     = load(name("attn_v.weight"), false);
            L.wo     = load(name("attn_output.weight"), false);
            L.q_norm = load(name("attn_q_norm.weight"), true);
            L.k_norm = load(name("attn_k_norm.weight"), true);
        }
    }
    if (missing) {
        flash_lm_free(m);
        return false;
    }
    for (int il = m->n_layer; il < flash_lm_n_slots(m); il++) {
        m->layers[il] = m->layers[flash_lm_owner(m, il)];  // visits past loop_depth alias the core too
    }
    m->n_vocab = (int) m->tok_embd->ne[1];
    if (!wctx_alloc(&m->wctx, m->backend)) {
        flash_lm_free(m);
        return false;
    }
    gf_close(&m->gf);

    if (!flash_lm_alloc_state(m, visits)) {
        flash_lm_free(m);
        return false;
    }
    fprintf(stderr, "[Flash-LM] %d layers, core %d..%d x%d stored, cache %.1f MB for %d tokens\n", m->n_layer,
            m->loop_start, m->loop_start + m->loop_length - 1, m->loop_depth,
            ggml_backend_buffer_get_size(m->state_buf) / 1048576.0, max_ctx);
    return true;
}

// A second sequence on base's weights and adapter, with its own caches, graphs and backend instance, so
// another thread can decode beside base's. Free it before base, and leave both adapters alone until then.
// False off CUDA (no other backend was tried with two threads) or without room for the caches.
static bool flash_lm_share(FlashLM * m, const FlashLM * base) {
    *m = {};
    ggml_backend_dev_t dev = ggml_backend_get_device(base->backend);
    if (!dev || strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA") != 0) {
        return false;
    }
    // Naming a graph's unnamed leaves writes to them, and these tensors are now several threads' leaves.
    for (ggml_tensor * t = base->lora_ctx ? ggml_get_first_tensor(base->lora_ctx) : nullptr; t;
         t = ggml_get_next_tensor(base->lora_ctx, t)) {
        ggml_set_name(t, "lora");
    }
    static_cast<FlashLMModel &>(*m) = *base;
    m->shared      = true;
    m->backend     = backend_init_extra("Flash-LM");
    m->cpu_backend = cpu_backend_new(4);
    if (!m->backend || !m->cpu_backend) {
        flash_lm_free(m);
        return false;
    }
    m->sched = backend_sched_new({ m->backend, m->cpu_backend, true }, FLASH_LM_NODES);
    if (!flash_lm_alloc_state(m, base->visits)) {
        flash_lm_free(m);
        return false;
    }
    return true;
}

static ggml_tensor * flash_lm_lora_base(const FlashLMLayer & L, int slot) {
    ggml_tensor * const w[FLASH_LORA_SLOTS] = { L.qkv_gate, L.beta_alpha, L.ssm_out, L.wq,     L.wk,
                                                L.wv,       L.wo,         L.ffn_gate, L.ffn_up, L.ffn_down };
    return w[slot];
}

// Fill every pair's strength from the dials: master x group x third, where the third is the owning
// block's ordinal among the blocks that own pairs (the later core visits alias their first visit).
static void flash_lm_fill_lora_scales(FlashLM * m) {
    const int n_owners = m->n_layer - m->loop_length * (m->loop_depth - 1);
    for (int il = 0; il < flash_lm_n_slots(m); il++) {
        const int  owner = flash_lm_owner(m, il);
        const int  ord   = owner < m->loop_start + m->loop_length ? owner : owner - m->loop_length * (m->loop_depth - 1);
        for (int s = 0; s < FLASH_LORA_SLOTS; s++) {
            FlashLoraPair & p = m->layers[il].lora[s];
            if (flash_pair_on(p)) {
                p.scale = flash_adapter_effective(m->lora_base, m->lora_dials, flash_lora_slot_group(s), ord, n_owners);
            }
        }
    }
}

// Change the dials of a loaded adapter without reloading it. The decode graph holds the strengths as
// constants, so it is dropped when they change; prefill graphs are built per call.
static void flash_lm_set_lora_scales(FlashLM * m, const FlashAdapterScales & dials) {
    if (!m->lora_buf || dials == m->lora_dials) {
        return;
    }
    m->lora_dials = dials;
    flash_lm_fill_lora_scales(m);
    if (m->dec.graph.galloc || m->dec.graph.sched_allocated) {
        static_graph_release(&m->dec.graph, m->sched);
    }
    m->dec.built = false;
}

// Drop the loaded adapter, if any: every site off, its tensors freed, the decode graph rebuilt.
static void flash_lm_unload_lora(FlashLM * m) {
    for (int il = 0; il < flash_lm_n_slots(m); il++) {
        std::fill(std::begin(m->layers[il].lora), std::end(m->layers[il].lora), FlashLoraPair{});
    }
    if (m->lora_buf) {
        ggml_backend_buffer_free(m->lora_buf);
    }
    if (m->lora_ctx) {
        ggml_free(m->lora_ctx);
    }
    m->lora_buf   = nullptr;
    m->lora_ctx   = nullptr;
    m->lora_base  = 0.0f;
    m->lora_dials = {};
    if (m->dec.graph.galloc || m->dec.graph.sched_allocated) {
        static_graph_release(&m->dec.graph, m->sched);
    }
    m->dec.built = false;
}

// Load an adapter written by ace-train flash-lm-train (LoRA, DoRA or LoKr) and run it beside
// the weights, scaled by its lora.scale (alpha / rank) times `multiplier`. Sites the file lacks
// stay off. Runs in the graph rather than merging: W in bf16 would round away most of a delta.
// Replaces any adapter already loaded; on failure none is left loaded.
static bool flash_lm_load_lora(FlashLM * m, const char * path, float multiplier) {
    flash_lm_unload_lora(m);
    STFile st = {};
    if (!st_open(&st, path)) {
        fprintf(stderr, "[Flash-LM] cannot open adapter %s\n", path);
        return false;
    }
    const float * scale = flash_st_f32(st, "lora.scale", { 1 });
    struct Want {
        int           il, slot;
        FlashSiteData d;
    };
    std::vector<Want> want;
    int               bad = 0, kinds[3] = { 0, 0, 0 };
    const int         core_end = m->loop_start + m->loop_length * m->loop_depth;
    for (int il = 0; il < m->n_layer && scale && std::isfinite(*scale); il++) {
        if (il >= m->loop_start + m->loop_length && il < core_end) {
            continue;  // later core visits share their block's site
        }
        for (int s = 0; s < FLASH_LORA_SLOTS; s++) {
            if (!flash_lora_slot_on(m->layers[il].recurrent, s)) {
                continue;
            }
            const std::string   base = "blk." + std::to_string(il) + "." + flash_lora_slot_names[s];
            const ggml_tensor * w    = flash_lm_lora_base(m->layers[il], s);
            Want                one  = { il, s, {} };
            const int           got  = flash_site_read(st, base, w->ne[0], w->ne[1], &one.d);
            if (got < 0) {
                fprintf(stderr, "[Flash-LM] adapter %s: %s does not fit the model\n", path, base.c_str());
                bad++;
            } else if (got > 0) {
                kinds[one.d.kind]++;
                want.push_back(one);
            }
        }
    }
    if (!scale || !std::isfinite(*scale) || bad || want.empty() || (kinds[0] + kinds[1] + kinds[2] != kinds[want[0].d.kind]) ||
        (kinds[FLASH_ADAPTER_DORA] && !(*scale > 0.0f))) {
        fprintf(stderr, "[Flash-LM] adapter %s: %s\n", path,
                !scale || !std::isfinite(*scale) ? "no usable lora.scale" : bad ? "rejected" : want.empty() ? "no pairs" :
                kinds[0] + kinds[1] + kinds[2] != kinds[want[0].d.kind] ? "mixes LoRA, DoRA and LoKr sites" :
                                                                           "DoRA needs a lora.scale above 0");
        st_close(&st);
        return false;
    }
    ggml_init_params ip = { (4 * want.size() + 1) * ggml_tensor_overhead(), nullptr, true };
    m->lora_ctx         = ggml_init(ip);
    for (const Want & w : want) {
        const ggml_tensor * base = flash_lm_lora_base(m->layers[w.il], w.slot);
        flash_site_alloc(m->lora_ctx, w.d, base->ne[0], base->ne[1], &m->layers[w.il].lora[w.slot]);
    }
    m->lora_buf = ggml_backend_alloc_ctx_tensors(m->lora_ctx, m->backend);
    if (!m->lora_buf) {
        fprintf(stderr, "[Flash-LM] cannot allocate adapter %s\n", path);
        st_close(&st);
        flash_lm_unload_lora(m);
        return false;
    }
    std::vector<FlashDoraJob> dora;
    for (const Want & w : want) {
        FlashLoraPair & p = m->layers[w.il].lora[w.slot];
        flash_site_upload(w.d, p);
        if (p.g) {
            dora.push_back({ flash_lm_lora_base(m->layers[w.il], w.slot), &p, w.d.m });
        }
    }
    m->lora_base         = *scale;  // before st_close unmaps it
    m->lora_dials        = {};
    m->lora_dials.master = multiplier;
    // the DoRA pass reads m from the mapping, so it runs before st_close
    const bool dora_ok = flash_dora_factors(dora, m->lora_base, "Flash-LM-DoRA");
    st_close(&st);
    if (!dora_ok) {
        flash_lm_unload_lora(m);
        return false;
    }
    for (int il = m->loop_start + m->loop_length; il < flash_lm_n_slots(m); il++) {
        const int owner = flash_lm_owner(m, il);
        if (owner != il) {
            memcpy(m->layers[il].lora, m->layers[owner].lora, sizeof(m->layers[il].lora));
        }
    }
    flash_lm_fill_lora_scales(m);
    if (m->dec.graph.galloc || m->dec.graph.sched_allocated) {
        static_graph_release(&m->dec.graph, m->sched);
    }
    m->dec.built = false;
    const FlashSiteData & d0 = want[0].d;
    fprintf(stderr, "[Flash-LM] adapter %s: %s, %zu sites, %s %lld, scale %g\n", path, flash_adapter_kind_name(d0.kind),
            want.size(), d0.kind == FLASH_ADAPTER_LOKR ? "dim" : "rank",
            (long long) (d0.kind == FLASH_ADAPTER_LOKR ? d0.k.dim : d0.r), m->lora_base * multiplier);
    return true;
}

// W x, plus the adapter's site for this slot when one is loaded.
static ggml_tensor * flash_lm_mm(ggml_context * ctx, const FlashLM * m, const FlashLMLayer & L, int slot,
                                 ggml_tensor * w, ggml_tensor * x) {
    return flash_adapter_apply(ctx, L.lora[slot], m->lora_base, ggml_mul_mat(ctx, w, x), x);
}

static ggml_tensor * flash_lm_rms(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, float eps) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), w);
}

// x / ||x|| per row, as llama.cpp builds it for the delta net.
static ggml_tensor * flash_lm_l2(ggml_context * ctx, ggml_tensor * x, float eps) {
    const float n = (float) x->ne[0];
    return ggml_scale(ctx, ggml_rms_norm(ctx, x, eps / n), 1.0f / sqrtf(n));
}

static ggml_tensor * flash_lm_delta_net(FlashLM * m, ggml_context * ctx, ggml_cgraph * gf, int il, ggml_tensor * x,
                                        int n) {
    const FlashLMLayer & L       = m->layers[il];
    const int64_t        hk      = m->d_state, nk = m->n_group, nv = m->dt_rank, hv = m->d_inner / nv;
    const int64_t        key_dim = hk * nk;
    const int64_t        conv_ch = flash_lm_conv_channels(m);

    ggml_tensor * qkvz = flash_lm_mm(ctx, m, L, FLASH_LORA_QKV_GATE, L.qkv_gate, x);  // [conv_ch + d_inner, n]
    ggml_tensor * qkv  = ggml_view_3d(ctx, qkvz, conv_ch, n, 1, qkvz->nb[1], qkvz->nb[1] * n, 0);
    ggml_tensor * z    = ggml_view_4d(ctx, qkvz, hv, nv, n, 1, ggml_row_size(qkvz->type, hv), qkvz->nb[1],
                                      qkvz->nb[1] * n, ggml_row_size(qkvz->type, conv_ch));

    ggml_tensor * ba    = flash_lm_mm(ctx, m, L, FLASH_LORA_BETA_ALPHA, L.beta_alpha, x);  // [2 nv, n]: beta then alpha
    ggml_tensor * beta  = ggml_sigmoid(ctx, ggml_view_4d(ctx, ba, 1, nv, n, 1, ggml_element_size(ba), ba->nb[1],
                                                         ba->nb[1] * n, 0));
    ggml_tensor * alpha = ggml_view_3d(ctx, ba, nv, n, 1, ba->nb[1], ba->nb[1] * n, ggml_row_size(ba->type, nv));
    ggml_tensor * gate  = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, L.dt_bias)), L.ssm_a);
    gate                = ggml_reshape_4d(ctx, gate, 1, nv, n, 1);

    // causal conv over the last d_conv - 1 inputs plus this batch; keep the new tail
    ggml_tensor * conv_in = ggml_concat(ctx, ggml_reshape_3d(ctx, m->conv_state[il], m->d_conv - 1, conv_ch, 1),
                                        ggml_cont(ctx, ggml_transpose(ctx, qkv)), 0);
    ggml_tensor * tail    = ggml_view_3d(ctx, conv_in, m->d_conv - 1, conv_ch, 1, conv_in->nb[1], conv_in->nb[2],
                                         ggml_row_size(conv_in->type, n));
    ggml_build_forward_expand(gf, ggml_cpy(ctx, tail, m->conv_state[il]));
    ggml_tensor * conv = ggml_silu(ctx, ggml_ssm_conv(ctx, conv_in, L.conv1d));  // [conv_ch, n, 1]

    const size_t  es = ggml_element_size(conv);
    ggml_tensor * q  = ggml_view_4d(ctx, conv, hk, nk, n, 1, hk * es, conv->nb[1], conv->nb[1] * n, 0);
    ggml_tensor * k  = ggml_view_4d(ctx, conv, hk, nk, n, 1, hk * es, conv->nb[1], conv->nb[1] * n, key_dim * es);
    ggml_tensor * v  = ggml_view_4d(ctx, conv, hv, nv, n, 1, hv * es, conv->nb[1], conv->nb[1] * n, 2 * key_dim * es);
    q                = flash_lm_l2(ctx, q, m->eps);
    k                = flash_lm_l2(ctx, k, m->eps);

    ggml_tensor * state = ggml_reshape_4d(ctx, m->ssm_state[il], hv, hv, nv, 1);
    ggml_tensor * r     = ggml_gated_delta_net(ctx, q, k, v, gate, beta, state, 1);
    ggml_tensor * out   = ggml_view_4d(ctx, r, hv, nv, n, 1, ggml_row_size(r->type, hv), ggml_row_size(r->type, hv * nv),
                                       ggml_row_size(r->type, hv * nv * n), 0);
    ggml_tensor * s_new = ggml_view_1d(ctx, r, hv * hv * nv, ggml_row_size(r->type, hv * nv * n));
    ggml_build_forward_expand(gf, ggml_cpy(ctx, s_new, m->ssm_state[il]));

    if (n > 1) {
        z = ggml_cont(ctx, z);  // a strided unary op falls back to the CPU on CUDA
    }
    out = ggml_mul(ctx, flash_lm_rms(ctx, out, L.ssm_norm, m->eps), ggml_silu(ctx, z));
    return flash_lm_mm(ctx, m, L, FLASH_LORA_SSM_OUT, L.ssm_out, ggml_reshape_2d(ctx, out, m->d_inner, n));
}

static ggml_tensor * flash_lm_attention(FlashLM * m, ggml_context * ctx, ggml_cgraph * gf, int il, ggml_tensor * x,
                                        ggml_tensor * pos, ggml_tensor * mask, ggml_tensor * rows, int n, int n_kv_pad) {
    const FlashLMLayer & L = m->layers[il];
    const int            D = m->head_dim, H = m->n_head, Hkv = m->n_head_kv;

    // the query projection holds query then gate per head
    ggml_tensor * qg   = flash_lm_mm(ctx, m, L, FLASH_LORA_Q, L.wq, x);  // [2 D H, n]
    const size_t  es   = ggml_element_size(qg);
    ggml_tensor * q    = ggml_view_3d(ctx, qg, D, H, n, es * D * 2, es * D * 2 * H, 0);
    ggml_tensor * gate = ggml_cont_2d(ctx, ggml_view_3d(ctx, qg, D, H, n, es * D * 2, es * D * 2 * H, es * D), D * H, n);
    ggml_tensor * k    = ggml_reshape_3d(ctx, flash_lm_mm(ctx, m, L, FLASH_LORA_K, L.wk, x), D, Hkv, n);
    ggml_tensor * v    = ggml_reshape_3d(ctx, flash_lm_mm(ctx, m, L, FLASH_LORA_V, L.wv, x), D, Hkv, n);
    q                  = flash_lm_rms(ctx, q, L.q_norm, m->eps);
    k                  = flash_lm_rms(ctx, k, L.k_norm, m->eps);

    // text positions [p, p, p, 0] through the same interleaved M-RoPE as llama.cpp
    q = ggml_rope_multi(ctx, q, pos, nullptr, m->n_rot, m->rope_sections, GGML_ROPE_TYPE_IMROPE, m->n_ctx_train,
                        m->rope_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    k = ggml_rope_multi(ctx, k, pos, nullptr, m->n_rot, m->rope_sections, GGML_ROPE_TYPE_IMROPE, m->n_ctx_train,
                        m->rope_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);

    if (m->track_q && il == FLASH_LM_LYRIC_SLOT) {
        ggml_tensor * one = ggml_cont(ctx, ggml_view_2d(ctx, q, D, n, q->nb[2], FLASH_LM_LYRIC_HEAD * q->nb[1]));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, m->track_q, one, rows));
    }
    q = ggml_permute(ctx, q, 0, 2, 1, 3);                   // [D, n, H]
    k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));  // [D, n, Hkv]
    v = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, m->k_cache[il], k, rows));
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, m->v_cache[il], v, rows));

    ggml_tensor * kc = m->k_cache[il], *vc = m->v_cache[il];
    ggml_tensor * kw = ggml_view_3d(ctx, kc, D, n_kv_pad, Hkv, kc->nb[1], kc->nb[2], 0);
    ggml_tensor * vw = ggml_view_3d(ctx, vc, D, n_kv_pad, Hkv, vc->nb[1], vc->nb[2], 0);
    ggml_tensor * a  = ggml_flash_attn_ext(ctx, q, kw, vw, mask, 1.0f / sqrtf((float) D), 0.0f, 0.0f);
    ggml_prec_set_acc(a, GGML_PREC_F32);
    a = ggml_mul(ctx, ggml_reshape_2d(ctx, a, D * H, n), ggml_sigmoid(ctx, gate));
    return flash_lm_mm(ctx, m, L, FLASH_LORA_O, L.wo, a);
}

struct FlashLMInputs {
    ggml_tensor *tok, *pos, *rows, *mask;
};

// n tokens at positions n_past.. -> logits of the last one over head rows [first, first + count).
static ggml_tensor * flash_lm_build(FlashLM * m, ggml_context * ctx, ggml_cgraph * gf, int n, int n_kv_pad, int first,
                                    int count, FlashLMInputs * in) {
    in->tok  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
    in->pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * n);
    in->rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n);
    in->mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv_pad, n);
    ggml_set_input(in->tok);
    ggml_set_input(in->pos);
    ggml_set_input(in->rows);
    ggml_set_input(in->mask);

    ggml_tensor * h     = ggml_get_rows(ctx, m->tok_embd, in->tok);
    ggml_tensor * write = nullptr;
    for (int il : flash_lm_schedule(m)) {
        if (flash_lm_visit_start(m, il)) {
            if (il == m->loop_start) {
                write = ggml_mul(ctx, ggml_mul_mat(ctx, m->loop_proj, h), m->loop_scale);
                h     = ggml_get_rows(ctx, m->loop_initial, ggml_view_1d(ctx, in->pos, n, 0));
            }
            ggml_tensor * kept = ggml_mul(ctx, h, m->loop_decay);
            if (m->ortho_eps > 0.0f) {
                ggml_tensor * dot  = ggml_sum_rows(ctx, ggml_mul(ctx, kept, write));
                ggml_tensor * norm = ggml_scale_bias(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, write)), 1.0f, m->ortho_eps);
                kept               = ggml_sub(ctx, kept, ggml_mul(ctx, write, ggml_div(ctx, dot, norm)));
            }
            h = ggml_add(ctx, kept, write);
        }
        const FlashLMLayer & L   = m->layers[il];
        ggml_tensor *        cur = flash_lm_rms(ctx, h, L.attn_norm, m->eps);
        cur = L.recurrent ? flash_lm_delta_net(m, ctx, gf, il, cur, n) :
                            flash_lm_attention(m, ctx, gf, il, cur, in->pos, in->mask, in->rows, n, n_kv_pad);
        h   = ggml_add(ctx, cur, h);
        cur = flash_lm_rms(ctx, h, L.post_norm, m->eps);
        cur = ggml_swiglu_split(ctx, flash_lm_mm(ctx, m, L, FLASH_LORA_FFN_GATE, L.ffn_gate, cur),
                                flash_lm_mm(ctx, m, L, FLASH_LORA_FFN_UP, L.ffn_up, cur));
        h   = ggml_add(ctx, flash_lm_mm(ctx, m, L, FLASH_LORA_FFN_DOWN, L.ffn_down, cur), h);
    }
    if (n > 1) {
        h = ggml_view_1d(ctx, h, m->n_embd, (size_t) (n - 1) * h->nb[1]);
    }
    h                  = flash_lm_rms(ctx, h, m->output_norm, m->eps);
    ggml_tensor * head = ggml_view_2d(ctx, m->tok_embd, m->n_embd, count, m->tok_embd->nb[1],
                                      (size_t) first * m->tok_embd->nb[1]);
    ggml_tensor * out  = ggml_mul_mat(ctx, head, h);
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);
    return out;
}

static void flash_lm_set_inputs(const FlashLM * m, const FlashLMInputs & in, const int * ids, int n, int n_kv_pad) {
    std::vector<int32_t>  pos((size_t) 4 * n, 0);
    std::vector<int64_t>  rows(n);
    std::vector<uint16_t> mask((size_t) n_kv_pad * n);
    const uint16_t        zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
    for (int i = 0; i < n; i++) {
        const int p = m->n_past + i;
        pos[i] = pos[n + i] = pos[2 * n + i] = p;
        rows[i]                              = p;
        for (int j = 0; j < n_kv_pad; j++) {
            mask[(size_t) i * n_kv_pad + j] = j <= p ? zero : ninf;
        }
    }
    ggml_backend_tensor_set(in.tok, ids, 0, (size_t) n * sizeof(int));
    ggml_backend_tensor_set(in.pos, pos.data(), 0, pos.size() * sizeof(int32_t));
    ggml_backend_tensor_set(in.rows, rows.data(), 0, rows.size() * sizeof(int64_t));
    ggml_backend_tensor_set(in.mask, mask.data(), 0, mask.size() * sizeof(uint16_t));
}

// Feed ids at the current position; logits (count floats) of the last one, for head rows
// [first, first + count). Prompts go through in batches of 512, as upstream does.
static bool flash_lm_decode(FlashLM * m, const int * ids, int n, int first, int count, float * logits) {
    if (m->n_past + n > m->max_ctx || first < 0 || count <= 0 || first + count > m->n_vocab) {
        fprintf(stderr, "[Flash-LM] decode of %d tokens at %d outside the %d-token cache or head\n", n, m->n_past,
                m->max_ctx);
        return false;
    }
    while (n > 0) {
        const int batch    = n > 512 ? 512 : n;
        const int kv_pad   = (int) GGML_PAD(m->n_past + batch, 256);
        const int n_kv_pad = kv_pad < m->max_ctx ? kv_pad : m->max_ctx;
        const int out_n    = batch == n ? count : 1;
        ggml_tensor * out;
        if (batch == 1 && !flash_eval_callback) {  // a replayed graph may skip the scheduler's callback
            FlashLMDecode & d = m->dec;
            if (!d.built || d.n_kv_pad != n_kv_pad || d.first != first || d.count != out_n) {
                d.built = false;  // a failed rebuild must not leave the old key on freed inputs
                if (d.graph.galloc || d.graph.sched_allocated) {
                    static_graph_release(&d.graph, m->sched);
                }
                ggml_context * ctx = graph_arena_begin(&m->arena_decode);
                d.gf               = ggml_new_graph_custom(ctx, FLASH_LM_NODES, false);
                FlashLMInputs in;
                d.out = flash_lm_build(m, ctx, d.gf, 1, n_kv_pad, first, out_n, &in);
                d.tok = in.tok, d.pos = in.pos, d.rows = in.rows, d.mask = in.mask;
                if (!static_graph_alloc(&d.graph, m->backend, m->sched, d.gf)) {
                    fprintf(stderr, "[Flash-LM] cannot allocate the decode graph\n");
                    return false;
                }
                d.built = true, d.n_kv_pad = n_kv_pad, d.first = first, d.count = out_n;
            }
            flash_lm_set_inputs(m, { d.tok, d.pos, d.rows, d.mask }, ids, 1, n_kv_pad);
            if (!backend_compute_ok(static_graph_compute(&d.graph, m->backend, m->sched, d.gf))) {
                return false;
            }
            out = d.out;
        } else {
            // a prefill reuses the scheduler's allocation, which a scheduled decode graph also holds
            if (m->dec.graph.sched_allocated) {
                static_graph_release(&m->dec.graph, m->sched);
                m->dec.built = false;
            }
            ggml_context * ctx = graph_arena_begin(&m->arena_prefill);
            ggml_cgraph *  gf  = ggml_new_graph_custom(ctx, FLASH_LM_NODES, false);
            FlashLMInputs  in;
            out = flash_lm_build(m, ctx, gf, batch, n_kv_pad, batch == n ? first : 0, out_n, &in);
            ggml_backend_sched_reset(m->sched);
            if (!ggml_backend_sched_alloc_graph(m->sched, gf)) {
                fprintf(stderr, "[Flash-LM] cannot allocate the %d-token prefill graph\n", batch);
                return false;
            }
            flash_lm_set_inputs(m, in, ids, batch, n_kv_pad);
            if (!backend_compute_ok(ggml_backend_sched_graph_compute(m->sched, gf))) {
                return false;
            }
        }
        m->n_past += batch;
        ids += batch;
        n -= batch;
        if (n == 0) {
            ggml_backend_tensor_get(out, logits, 0, (size_t) count * sizeof(float));
        }
    }
    return true;
}

// From the next reset on, keep the lyric head's queries beside its cached keys: 1 kB a token, and the
// logits do not change. False when the model has no such head or the GPU no room.
static bool flash_lm_track(FlashLM * m) {
    if (m->n_layer <= FLASH_LM_LYRIC_SLOT || m->layers[FLASH_LM_LYRIC_SLOT].recurrent || m->n_head <= FLASH_LM_LYRIC_HEAD) {
        return false;
    }
    if (!m->track_buf) {
        ggml_init_params ip = { 2 * ggml_tensor_overhead(), nullptr, true };
        m->track_ctx        = ggml_init(ip);
        ggml_tensor * q     = ggml_new_tensor_2d(m->track_ctx, GGML_TYPE_F32, m->head_dim, m->max_ctx);
        m->track_buf        = ggml_backend_alloc_ctx_tensors(m->track_ctx, m->backend);
        if (!m->track_buf) {
            ggml_free(m->track_ctx);
            m->track_ctx = nullptr;
            return false;
        }
        m->track_q = q;
        if (m->dec.graph.galloc || m->dec.graph.sched_allocated) {
            static_graph_release(&m->dec.graph, m->sched);
        }
        m->dec.built = false;
    }
    return true;
}

// The tracked head's attention from positions [from, from + n) to positions [key, key + n_key), as
// [n][n_key]: its softmax over every position up to its own, as in the model.
static bool flash_lm_tracked_attention(FlashLM * m, int from, int n, int key, int n_key, std::vector<float> & out) {
    if (!m->track_q || n < 1 || n_key < 1 || key < 0 || key + n_key > from || from + n > m->n_past) {
        return false;
    }
    if (m->dec.graph.sched_allocated) {  // as in flash_lm_decode's prefill
        static_graph_release(&m->dec.graph, m->sched);
        m->dec.built = false;
    }
    out.resize((size_t) n * n_key);
    const ggml_tensor * keys = m->k_cache[FLASH_LM_LYRIC_SLOT];
    const int           D    = m->head_dim;
    for (int at = 0, rows; at < n; at += rows) {  // in batches: all of a ten-minute song at once is over a gigabyte
        rows                = std::min(512, n - at);
        const int      past = from + at;
        ggml_context * ctx  = graph_arena_begin(&m->arena_prefill);
        ggml_cgraph *  gf   = ggml_new_graph_custom(ctx, 64, false);
        ggml_tensor *  q    = ggml_view_2d(ctx, m->track_q, D, rows, m->track_q->nb[1], past * m->track_q->nb[1]);
        ggml_tensor *  k    = ggml_view_2d(ctx, m->k_cache[FLASH_LM_LYRIC_SLOT], D, past + rows, keys->nb[1],
                                           FLASH_LM_LYRIC_HEAD * m->n_head_kv / m->n_head * keys->nb[2]);
        ggml_tensor *  a    = ggml_scale(ctx, ggml_mul_mat(ctx, k, q), 1.0f / sqrtf((float) D));
        a                   = ggml_soft_max(ctx, ggml_diag_mask_inf(ctx, a, past));
        a                   = ggml_cont(ctx, ggml_view_2d(ctx, a, n_key, rows, a->nb[1], key * a->nb[0]));
        ggml_set_output(a);
        ggml_build_forward_expand(gf, a);
        ggml_backend_sched_reset(m->sched);
        if (!ggml_backend_sched_alloc_graph(m->sched, gf) ||
            !backend_compute_ok(ggml_backend_sched_graph_compute(m->sched, gf))) {
            return false;
        }
        ggml_backend_tensor_get(a, out.data() + (size_t) at * n_key, 0, ggml_nbytes(a));
    }
    return true;
}
