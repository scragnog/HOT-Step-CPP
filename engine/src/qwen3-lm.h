// qwen3-lm.h : Qwen3 causal LM with KV cache (GGML)
// Autoregressive text + audio code generation for ACE-Step
// Loads from GGUF or safetensors, supports prefill + decode, tied lm_head
#pragma once

#include "concept-steer.h"
#include "config-json.h"
#include "graph-arena.h"
#include "artist-token-runtime.h"
#include "qwen3-enc.h"  // Qwen3Layer, Qwen3Config, layer build helpers
#include "static-graph.h"
#include "weight-source.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// Why the last LM load or generate on this thread failed, in words for the user.
// Empty when only the log knows.
inline thread_local std::string lm_last_error;

static void lm_set_error(const std::string & message) {
    fprintf(stderr, "[LM] ERROR: %s\n", message.c_str());
    lm_last_error = message;
}

// The DiT's code input and the song budget are built for 5 codes a second. An LM
// at another rate would load and write codes that play at the wrong speed.
static bool lm_check_code_rate(int audio_code_hz) {
    if (audio_code_hz == 5) {
        return true;
    }
    lm_set_error("this LM writes " + std::to_string(audio_code_hz) +
                 " audio codes per second, and only 5 Hz ACE-Step LMs are supported. Pick another LM.");
    return false;
}

// LM config (superset of encoder config)
// Qwen3LMConfig is defined in config-json.h

// KV cache set (one per CFG path: conditional + unconditional)
#define QW3LM_MAX_KV_SETS 32  // batch N * 2 (cond + uncond CFG)
#define QW3LM_MAX_LAYERS  64
#define QW3LM_GRAPH_NODES 16384

// Static batched decode graph. Built once per shape class and replayed with a
// fresh input upload per step: n_kv_pad advances every 256 steps, N, the batch
// base set, and the partial head window hold within a generation. A prefill
// forward clobbers the shared sched allocation, so it invalidates this cache.
struct Qw3lmGraphCache {
    bool                  built         = false;
    int                   key_n_kv_pad  = 0;
    int                   key_N         = 0;
    int                   key_s0        = 0;
    int                   key_lm_offset = 0;
    int                   key_lm_count  = 0;
    int                   out_V         = 0;
    struct ggml_cgraph *  gf            = nullptr;
    struct ggml_tensor *  token_ids_t   = nullptr;
    struct ggml_tensor *  positions     = nullptr;
    struct ggml_tensor *  kv_rows       = nullptr;
    struct ggml_tensor *  attn_mask     = nullptr;
    struct ggml_tensor *  lgt           = nullptr;
    StaticGraph           graph;
    std::vector<int>      pos_data;
    std::vector<int64_t>  rows_data;
    std::vector<uint16_t> mask_data;
};

struct LMLora;  // runtime planner-LM LoRA (lm-adapter.h); owned via model-store

struct Qwen3LM {
    Qwen3LMConfig cfg;

    // Runtime LoRA attached after load (local HOT-Step feature). Layer slot
    // pointers in layers[].lora point into this. Freed by the store's del_lm.
    LMLora * lora;

    // Weights (on backend)
    struct ggml_tensor * embed_tokens;  // [H, V] on GPU (used by mul_mat lm_head)
    struct ggml_tensor * final_norm;    // [H]
    // lm_head = embed_tokens when tie_embeddings
    Qwen3Layer           layers[QW3LM_MAX_LAYERS];

    // Partial LM head: contiguous copy of embed_tokens rows [lm_offset..V).
    // Avoids ggml_view_2d on quantized weights in mul_mat (broken on ROCm/HIP).
    struct ggml_tensor *  lm_head_phase2;  // [H, V-lm_offset] same type as embed_tokens, or NULL
    struct ggml_context * lm_head_ctx;
    ggml_backend_buffer_t lm_head_buf;

    // ─── Concept activation steering (CAA / TADA arXiv 2602.11910) ───
    // Applied to each decoder layer's output: h'_l = h_l + alpha * v_c[l].
    //
    // Unlike the DiT, LM steering vectors are CONSTANT across the decode loop —
    // there is no diffusion timestep to index — so they live in their own
    // backend buffer (like lm_head_phase2) and are uploaded ONCE per generation
    // rather than per token. That keeps them out of the graph allocator's reuse
    // pool entirely, so the decode-loop CUDA graph replay stays hot and there is
    // no per-token upload to clobber.
    ConceptSteerRuntime               steer;
    struct ggml_context *             steer_ctx;
    ggml_backend_buffer_t             steer_buf;
    std::vector<struct ggml_tensor *> steer_vecs;  // [H] per layer, or empty

    WeightCtx            wctx;
    ggml_backend_t       backend;
    ggml_backend_t       cpu_backend;
    ggml_backend_sched_t sched;
    bool                 use_flash_attn;
    bool                 clamp_fp16;  // clamp hidden state on sub-Ampere CUDA (FP16 accumulation overflow)
    float                ffn_down_scale;  // qwen3_build_mlp down_scale: 1/16 on Metal and Vulkan, else 1
    bool                 vk_f32_acc;      // Vulkan: quantized matmuls accumulate in F32 (qw3lm_vk_f32_acc)

    // KV cache: per-set, per-layer [D, max_seq, Nkv] f16
    struct ggml_context * kv_ctx;
    ggml_backend_buffer_t kv_buf;
    // 4D batched: per-layer [D, max_seq, Nkv, n_sets] for batched flash_attn
    struct ggml_tensor *  kv_k4[QW3LM_MAX_LAYERS];
    struct ggml_tensor *  kv_v4[QW3LM_MAX_LAYERS];
    // 3D views: per-set, per-layer [D, max_seq, Nkv] for prefill/copy_kv
    struct ggml_tensor *  kv_k[QW3LM_MAX_KV_SETS][QW3LM_MAX_LAYERS];
    struct ggml_tensor *  kv_v[QW3LM_MAX_KV_SETS][QW3LM_MAX_LAYERS];
    int                   kv_pos[QW3LM_MAX_KV_SETS];
    // Prefix tuning (lm-prefix-runtime.h): columns [0, kv_base) of a set hold a
    // trained K/V prefix that carries NO RoPE position. Real tokens start at
    // kv_pos = kv_base but are roped from 0, so positions are computed as
    // (kv_pos - kv_base) + i while kv_rows and the mask stay absolute. 0 on
    // every set that was not seeded, which keeps the shipped arithmetic exact.
    int                   kv_base[QW3LM_MAX_KV_SETS];
    int                   n_kv_sets;

    // Persistent graph arenas, one per graph shape class: stable node
    // addresses across rebuilds keep the backend CUDA graph cache hot,
    // so decode steps replay a captured executable instead of paying
    // one kernel launch per node.
    GraphArena arena_prefill;
    GraphArena arena_decode;
    GraphArena arena_batch;

    // Static batched decode graph, replayed across the token loop.
    Qw3lmGraphCache batch_graph;
};

// Parse config.json integers, floats, bools
static int qw3lm_json_int(const char * json, const char * key, int fb) {
    char needle[128];
    snprintf(needle, sizeof(needle), "\"%s\"", key);
    const char * p = strstr(json, needle);
    if (!p) {
        return fb;
    }
    p = strchr(p + strlen(needle), ':');
    if (!p) {
        return fb;
    }
    p++;
    while (*p == ' ' || *p == '\t') {
        p++;
    }
    return atoi(p);
}

static float qw3lm_json_float(const char * json, const char * key, float fb) {
    char needle[128];
    snprintf(needle, sizeof(needle), "\"%s\"", key);
    const char * p = strstr(json, needle);
    if (!p) {
        return fb;
    }
    p = strchr(p + strlen(needle), ':');
    if (!p) {
        return fb;
    }
    p++;
    while (*p == ' ' || *p == '\t') {
        p++;
    }
    return (float) atof(p);
}

static bool qw3lm_json_bool(const char * json, const char * key, bool fb) {
    char needle[128];
    snprintf(needle, sizeof(needle), "\"%s\"", key);
    const char * p = strstr(json, needle);
    if (!p) {
        return fb;
    }
    p = strchr(p + strlen(needle), ':');
    if (!p) {
        return fb;
    }
    p++;
    while (*p == ' ' || *p == '\t') {
        p++;
    }
    return (strncmp(p, "true", 4) == 0);
}

// Load config from GGUF KV metadata (acestep.config_json) or config.json sidecar
static Qwen3LMConfig qw3lm_load_config(const char * path, bool is_st) {
    // 0.6B defaults
    Qwen3LMConfig c = {
        /*vocab_size*/ 217204,
        /*hidden_size*/ 1024,
        /*intermediate_size*/ 3072,
        /*n_heads*/ 16,
        /*n_kv_heads*/ 8,
        /*head_dim*/ 128,
        /*n_layers*/ 28,
        /*rope_theta*/ 1000000.0f,
        /*rms_norm_eps*/ 1e-6f,
        /*tie_embeddings*/ true,
        /*max_seq_len*/ 8192,
        /*audio_code_hz*/ 5,
    };

    if (is_st) {
        // Safetensors: read from config.json sidecar
        std::string cfg_path = std::string(path) + WS_SEP + "config.json";
        if (!config_json_load_lm(&c, cfg_path.c_str())) {
            fprintf(stderr, "[LM-Config] Cannot read %s, using 0.6B defaults\n", cfg_path.c_str());
        }
    } else {
        // GGUF: read from KV metadata
        GGUFModel gf_tmp;
        if (!gf_load(&gf_tmp, path)) {
            fprintf(stderr, "[LM-Config] Cannot load %s for config, using 0.6B defaults\n", path);
            return c;
        }
        const char * j = gf_get_str(gf_tmp, "acestep.config_json");
        if (!j || !j[0]) {
            fprintf(stderr, "[LM-Config] No acestep.config_json, using 0.6B defaults\n");
            gf_close(&gf_tmp);
            return c;
        }

        c.vocab_size        = qw3lm_json_int(j, "vocab_size", c.vocab_size);
        c.hidden_size       = qw3lm_json_int(j, "hidden_size", c.hidden_size);
        c.intermediate_size = qw3lm_json_int(j, "intermediate_size", c.intermediate_size);
        c.n_heads           = qw3lm_json_int(j, "num_attention_heads", c.n_heads);
        c.n_kv_heads        = qw3lm_json_int(j, "num_key_value_heads", c.n_kv_heads);
        c.head_dim          = qw3lm_json_int(j, "head_dim", c.head_dim);
        c.n_layers          = qw3lm_json_int(j, "num_hidden_layers", c.n_layers);
        c.rope_theta        = qw3lm_json_float(j, "rope_theta", c.rope_theta);
        c.rms_norm_eps      = qw3lm_json_float(j, "rms_norm_eps", c.rms_norm_eps);
        c.tie_embeddings    = qw3lm_json_bool(j, "tie_word_embeddings", c.tie_embeddings);
        const int hz        = qw3lm_json_int(j, "audio_code_hz", 0);
        lm_apply_code_rate(&c, hz > 0 ? hz : qw3lm_json_int(j, "lm_code_hz", 0), qw3lm_json_int(j, "max_seq_len", 0),
                           qw3lm_json_int(j, "max_position_embeddings", 0));
        gf_close(&gf_tmp);
    }

    fprintf(stderr, "[LM-Config] %dL, H=%d, V=%d, Nh=%d, Nkv=%d, D=%d, tied=%d%s\n", c.n_layers, c.hidden_size,
            c.vocab_size, c.n_heads, c.n_kv_heads, c.head_dim, c.tie_embeddings,
            is_st ? " (safetensors)" : " (GGUF)");
    return c;
}

// Init backend (same pattern as qwen3.h)
static void qw3lm_init_backend(Qwen3LM * m) {
    BackendPair bp    = backend_init("LM");
    m->backend        = bp.backend;
    m->cpu_backend    = bp.cpu_backend;
    m->sched          = backend_sched_new(bp, 8192);
    m->use_flash_attn = bp.has_gpu;
    m->clamp_fp16     = false;
    // Power of two, so the scaling itself is exact in f32. 1/16 leaves about
    // 13x headroom over the largest SwiGLU value measured.
    // Vulkan too: its coopmat kernels stage F32 activations as F16 before a
    // quantized matmul, so the 1.7B's SwiGLU outliers garble or go non-finite (#350).
    m->ffn_down_scale = strncmp(ggml_backend_name(m->backend), "MTL", 3) == 0 ||
                                strncmp(ggml_backend_name(m->backend), "Vulkan", 6) == 0
                            ? 1.0f / 16.0f
                            : 1.0f;
    m->vk_f32_acc = strncmp(ggml_backend_name(m->backend), "Vulkan", 6) == 0;
}

// ggml-vulkan's coopmat kernels accumulate quantized matmuls in F16 unless the
// node asks for F32, and the LM's Vulkan output then drifts from CUDA's (#350).
// Vulkan only: on CUDA the same hint sends cuBLAS-fallback prefills through F32
// staging and doubles their scratch. Call after the graph is built, before alloc.
static void qw3lm_vk_f32_acc(const Qwen3LM * m, struct ggml_cgraph * gf) {
    if (!m->vk_f32_acc) {
        return;
    }
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
        struct ggml_tensor * t = ggml_graph_node(gf, i);
        if (t->op == GGML_OP_MUL_MAT && ggml_is_quantized(t->src[0]->type)) {
            ggml_prec_set_acc(t, GGML_PREC_F32);
        }
    }
}

// Allocate KV cache
static void qw3lm_alloc_kv_cache(Qwen3LM * m, int n_sets) {
    const Qwen3LMConfig & c   = m->cfg;
    int                   D   = c.head_dim;
    int                   Nkv = c.n_kv_heads;
    int                   L   = c.n_layers;
    int                   S   = c.max_seq_len;

    m->n_kv_sets = n_sets;

    // 4D tensors [D, S, Nkv, n_sets] + 3D views [D, S, Nkv] per set
    int                     n_tensors = L * 2 + n_sets * L * 2;  // 4D + views
    size_t                  ctx_size  = (size_t) n_tensors * ggml_tensor_overhead() + 1024;
    struct ggml_init_params gp        = { ctx_size, NULL, true };
    m->kv_ctx                         = ggml_init(gp);

    for (int l = 0; l < L; l++) {
        // 4D batched tensors (allocated by backend)
        m->kv_k4[l] = ggml_new_tensor_4d(m->kv_ctx, GGML_TYPE_F16, D, S, Nkv, n_sets);
        m->kv_v4[l] = ggml_new_tensor_4d(m->kv_ctx, GGML_TYPE_F16, D, S, Nkv, n_sets);
        char name[64];
        snprintf(name, sizeof(name), "kv_k4_%d", l);
        ggml_set_name(m->kv_k4[l], name);
        snprintf(name, sizeof(name), "kv_v4_%d", l);
        ggml_set_name(m->kv_v4[l], name);

        // 3D views per set (backward compat for prefill/copy_kv)
        for (int s = 0; s < n_sets; s++) {
            size_t off = (size_t) s * D * S * Nkv * ggml_type_size(GGML_TYPE_F16);
            m->kv_k[s][l] =
                ggml_view_3d(m->kv_ctx, m->kv_k4[l], D, S, Nkv, m->kv_k4[l]->nb[1], m->kv_k4[l]->nb[2], off);
            m->kv_v[s][l] =
                ggml_view_3d(m->kv_ctx, m->kv_v4[l], D, S, Nkv, m->kv_v4[l]->nb[1], m->kv_v4[l]->nb[2], off);
        }
    }
    for (int s = 0; s < n_sets; s++) {
        m->kv_pos[s]  = 0;
        m->kv_base[s] = 0;
    }

    m->kv_buf = ggml_backend_alloc_ctx_tensors(m->kv_ctx, m->backend);
    if (!m->kv_buf) {
        fprintf(stderr, "[LM-KV] FATAL: failed to allocate KV cache\n");
        exit(1);
    }

    // Zero the buffer once: the attention window is padded past kv_pos
    // and the masked tail must read finite values, never uninitialized
    // F16 bit patterns that can decode to NaN.
    ggml_backend_buffer_clear(m->kv_buf, 0);

    size_t kv_bytes = (size_t) n_sets * L * 2 * D * S * Nkv * ggml_type_size(GGML_TYPE_F16);
    fprintf(stderr, "[LM-KV] Allocated %d sets x %d layers (4D batched), %.1f MB\n", n_sets, L,
            (float) kv_bytes / (1024 * 1024));
}

// Clear KV cache for a given set
static void qw3lm_reset_kv(Qwen3LM * m, int kv_set) {
    m->kv_pos[kv_set]  = 0;
    m->kv_base[kv_set] = 0;
    // No rezero needed: stale values past kv_pos are finite (zeroed at
    // alloc, then overwritten by real K/V) and the mask carries neg inf
    // over the padded attention tail.
}

// Copy KV cache from one set to another (for batched prefill sharing)
static void qw3lm_copy_kv(Qwen3LM * m, int src, int dst) {
    for (int l = 0; l < m->cfg.n_layers; l++) {
        ggml_backend_tensor_copy(m->kv_k[src][l], m->kv_k[dst][l]);
        ggml_backend_tensor_copy(m->kv_v[src][l], m->kv_v[dst][l]);
    }
    m->kv_pos[dst]  = m->kv_pos[src];
    m->kv_base[dst] = m->kv_base[src];
}

// Load model weights from GGUF or safetensors
static bool qw3lm_load(Qwen3LM * m, const char * path, int max_seq_len, int n_kv_sets) {
    *m = {};

    // Detect format: .gguf → GGUF path, directory → safetensors path
    bool is_st = !ends_with_gguf(path);

    m->cfg = qw3lm_load_config(path, is_st);
    if (!lm_check_code_rate(m->cfg.audio_code_hz)) {
        return false;  // before the backend: nothing to release
    }
    m->cfg.max_seq_len = lm_effective_max_seq(max_seq_len, m->cfg.max_seq_len, m->cfg.audio_code_hz);

    qw3lm_init_backend(m);
    const Qwen3LMConfig & c = m->cfg;

    if (c.n_layers <= 0 || c.n_layers > QW3LM_MAX_LAYERS) {
        fprintf(stderr, "[LM-Load] FATAL: invalid n_layers=%d (max %d)\n", c.n_layers, QW3LM_MAX_LAYERS);
        return false;
    }

    GGUFModel gf = {};
    STMulti   sm = {};
    WeightSource ws;

    if (is_st) {
        if (!st_multi_open(&sm, path)) {
            fprintf(stderr, "[LM-Load] FATAL: cannot open safetensors in %s\n", path);
            return false;
        }
        ws.is_st = true;
        ws.sm    = &sm;
        // LM uses model. prefix in both GGUF and HF safetensors — names match, no prefix needed
    } else {
        if (!gf_load(&gf, path)) {
            fprintf(stderr, "[LM-Load] FATAL: cannot load %s\n", path);
            return false;
        }
        ws.gf = &gf;
    }

    // embed(1) + layers * 11 + final_norm(1) = 2 + n_layers * 11
    int n_tensors = 2 + c.n_layers * 11;
    wctx_init(&m->wctx, n_tensors);

    m->embed_tokens = ws_load_tensor(&m->wctx, ws, "model.embed_tokens.weight");
    m->final_norm   = ws_load_tensor_f32(&m->wctx, ws, "model.norm.weight");

    // HOTSTEP_ARTIST_TOKEN=<dir>, checked once. Unset on every ordinary run, so
    // this is a getenv and nothing else. The hidden size is passed so a token
    // trained against a different LM size fails loudly instead of adding a
    // meaningless vector.
    artist_token_load_env("as15_lm", c.hidden_size);

    for (int i = 0; i < c.n_layers; i++) {
        char prefix[64];
        snprintf(prefix, sizeof(prefix), "model.layers.%d", i);
        qwen3_load_layer(&m->wctx, ws, &m->layers[i], prefix, i);
    }

    wctx_alloc(&m->wctx, m->backend);
    if (is_st) { st_multi_close(&sm); } else { gf_close(&gf); }

    // KV cache
    qw3lm_alloc_kv_cache(m, n_kv_sets > 0 ? n_kv_sets : 1);

    // Persistent graph arenas
    if (!graph_arena_init(&m->arena_prefill, QW3LM_GRAPH_NODES) ||
        !graph_arena_init(&m->arena_decode, QW3LM_GRAPH_NODES) ||
        !graph_arena_init(&m->arena_batch, QW3LM_GRAPH_NODES)) {
        return false;
    }

    fprintf(stderr, "[LM-Load] %d layers loaded%s\n", c.n_layers, is_st ? " (safetensors)" : " (GGUF)");
    return true;
}

// Pre-extract partial LM head rows [lm_offset..V) into a contiguous GPU tensor.
// Avoids ggml_view_2d on quantized weights at inference time (broken on ROCm/HIP).
// Call after qw3lm_load. Cost: one GPU alloc + CPU-mediated copy (~170 MB for Q8_0 4B).
static bool qw3lm_build_partial_head(Qwen3LM * m, int lm_offset) {
    int H        = m->cfg.hidden_size;
    int V        = m->cfg.vocab_size;
    int lm_count = V - lm_offset;
    if (lm_count <= 0 || lm_count >= V) {
        return false;
    }

    struct ggml_init_params ctx_params = { ggml_tensor_overhead() + 16, NULL, true };
    m->lm_head_ctx                     = ggml_init(ctx_params);
    m->lm_head_phase2                  = ggml_new_tensor_2d(m->lm_head_ctx, m->embed_tokens->type, H, lm_count);
    ggml_set_name(m->lm_head_phase2, "lm_head_phase2");

    m->lm_head_buf = ggml_backend_alloc_ctx_tensors(m->lm_head_ctx, m->backend);
    if (!m->lm_head_buf) {
        fprintf(stderr, "[LM] WARNING: failed to allocate partial head buffer, using full vocab\n");
        ggml_free(m->lm_head_ctx);
        m->lm_head_ctx    = NULL;
        m->lm_head_phase2 = NULL;
        return false;
    }
    ggml_backend_buffer_set_usage(m->lm_head_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    // Copy rows [lm_offset..V) from embed_tokens (GPU -> CPU -> GPU)
    size_t               row_bytes = ggml_row_size(m->embed_tokens->type, H);
    size_t               nbytes    = (size_t) lm_count * row_bytes;
    std::vector<uint8_t> tmp(nbytes);
    ggml_backend_tensor_get(m->embed_tokens, tmp.data(), (size_t) lm_offset * row_bytes, nbytes);
    ggml_backend_tensor_set(m->lm_head_phase2, tmp.data(), 0, nbytes);

    fprintf(stderr, "[LM] Partial head: %d rows (%d..%d), %.1f MB\n", lm_count, lm_offset, V,
            (float) nbytes / (1024 * 1024));
    return true;
}

// Build self-attention with KV cache write + read. The T fresh K/V rows write
// at the positions carried by kv_rows via set_rows: destinations travel as
// data, so the graph topology stays identical across decode steps and the
// captured CUDA graph replays without an update.
// x: [H, n_tokens], positions: [n_tokens], mask: [kv_len, n_tokens] or NULL,
// kv_rows: [n_tokens] i64
static struct ggml_tensor * qw3lm_build_attn(struct ggml_context * ctx,
                                             struct ggml_cgraph *  gf,
                                             const Qwen3LMConfig & c,
                                             Qwen3Layer *          ly,
                                             struct ggml_tensor *  x,
                                             struct ggml_tensor *  positions,
                                             struct ggml_tensor *  mask,
                                             struct ggml_tensor *  kv_rows,
                                             struct ggml_tensor *  cache_k,  // [D, max_seq, Nkv] f16
                                             struct ggml_tensor *  cache_v,  // [D, max_seq, Nkv] f16
                                             int                   n_kv_pad,
                                             int                   n_tokens,
                                             bool                  use_flash_attn = true,
                                             bool                  clamp_fp16     = false) {
    int D   = c.head_dim;
    int Nh  = c.n_heads;
    int Nkv = c.n_kv_heads;
    int S   = n_tokens;

    // QKV projections (fused, partial, or separate)
    struct ggml_tensor *q, *k, *v;
    int                 q_dim  = Nh * D;
    int                 kv_dim = Nkv * D;
    if (ly->qkv) {
        struct ggml_tensor * qkv = qwen3_linear(ctx, ly->qkv, x);
        q                        = ggml_cont(ctx, ggml_view_2d(ctx, qkv, q_dim, S, qkv->nb[1], 0));
        k = ggml_cont(ctx, ggml_view_2d(ctx, qkv, kv_dim, S, qkv->nb[1], (size_t) q_dim * qkv->nb[0]));
        v = ggml_cont(ctx, ggml_view_2d(ctx, qkv, kv_dim, S, qkv->nb[1], (size_t) (q_dim + kv_dim) * qkv->nb[0]));
    } else if (ly->qk) {
        struct ggml_tensor * qk = qwen3_linear(ctx, ly->qk, x);
        q                       = ggml_cont(ctx, ggml_view_2d(ctx, qk, q_dim, S, qk->nb[1], 0));
        k = ggml_cont(ctx, ggml_view_2d(ctx, qk, kv_dim, S, qk->nb[1], (size_t) q_dim * qk->nb[0]));
        v = qwen3_linear(ctx, ly->v_proj, x);
    } else {
        q = qwen3_linear_lora(ctx, ly->q_proj, qwen3_lora_slot(ly->lora, QW_LORA_Q), x);
        k = qwen3_linear_lora(ctx, ly->k_proj, qwen3_lora_slot(ly->lora, QW_LORA_K), x);
        v = qwen3_linear_lora(ctx, ly->v_proj, qwen3_lora_slot(ly->lora, QW_LORA_V), x);
    }

    // Reshape to heads: [X*D, S] -> [D, X, S]
    q = ggml_reshape_3d(ctx, q, D, Nh, S);
    k = ggml_reshape_3d(ctx, k, D, Nkv, S);
    v = ggml_reshape_3d(ctx, v, D, Nkv, S);

    // QK-Norm
    q = ggml_rms_norm(ctx, q, c.rms_norm_eps);
    q = ggml_mul(ctx, q, qwen3_f32(ctx, ly->q_norm));
    k = ggml_rms_norm(ctx, k, c.rms_norm_eps);
    k = ggml_mul(ctx, k, qwen3_f32(ctx, ly->k_norm));

    // RoPE (NEOX mode=2)
    q = ggml_rope_ext(ctx, q, positions, NULL, D, 2, 0, c.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    k = ggml_rope_ext(ctx, k, positions, NULL, D, 2, 0, c.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

    // Permute for flash_attn: [D, X, S] -> [D, S, X]
    q = ggml_permute(ctx, q, 0, 2, 1, 3);  // [D, S, Nh]
    k = ggml_permute(ctx, k, 0, 2, 1, 3);  // [D, S, Nkv]
    v = ggml_permute(ctx, v, 0, 2, 1, 3);  // [D, S, Nkv]

    // Make contiguous for the f16 cache write
    k = ggml_cont(ctx, k);
    v = ggml_cont(ctx, v);

    // Clamp V before F16 cast: sub-Ampere tensor cores accumulate in FP16,
    // V projection can overflow to inf which corrupts all subsequent attention
    if (clamp_fp16) {
        v = ggml_clamp(ctx, v, -65504.0f, 65504.0f);
    }

    // Write K,V to cache via set_rows: [D, S, Nkv] f32 rows convert into the
    // [D, max_seq, Nkv] f16 cache, row ids broadcast across the Nkv head dim
    size_t nb1 = (size_t) D * ggml_type_size(GGML_TYPE_F16);
    size_t nb2 = (size_t) D * c.max_seq_len * ggml_type_size(GGML_TYPE_F16);

    ggml_build_forward_expand(gf, ggml_set_rows(ctx, cache_k, k, kv_rows));
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, cache_v, v, kv_rows));

    // Read the padded [0, n_kv_pad) window from cache. The width stays
    // constant across consecutive decode steps so the CUDA graph
    // executable updates in place; the mask carries neg inf past the
    // causal context so the padded tail contributes nothing.
    struct ggml_tensor * k_full = ggml_view_3d(ctx, cache_k, D, n_kv_pad, Nkv, nb1, nb2, 0);
    struct ggml_tensor * v_full = ggml_view_3d(ctx, cache_v, D, n_kv_pad, Nkv, nb1, nb2, 0);

    // Attention (flash or F32 manual fallback)
    float                scale = 1.0f / sqrtf((float) D);
    struct ggml_tensor * attn  = use_flash_attn ? ggml_flash_attn_ext(ctx, q, k_full, v_full, mask, scale, 0.0f, 0.0f) :
                                                  qwen3_attn_f32(ctx, q, k_full, v_full, mask, scale);
    if (use_flash_attn) {
        ggml_prec_set_acc(attn, GGML_PREC_F32);
    }

    // Reshape: [D, Nh, S] -> [Nh*D, S]
    attn = ggml_reshape_2d(ctx, attn, Nh * D, S);

    // O projection
    return qwen3_linear_lora(ctx, ly->o_proj, qwen3_lora_slot(ly->lora, QW_LORA_O), attn);
}

// Forward pass: token_ids[n_tokens] -> logits[vocab_size] (last token only)
// kv_set: which KV cache set to use (0=conditional, 1=unconditional for CFG)
// ─── Concept activation steering: per-generation setup ──────────────────────
// Release any previously staged steering vectors.
static void qw3lm_steer_free(Qwen3LM * m) {
    if (m->steer_buf) {
        ggml_backend_buffer_free(m->steer_buf);
        m->steer_buf = nullptr;
    }
    if (m->steer_ctx) {
        ggml_free(m->steer_ctx);
        m->steer_ctx = nullptr;
    }
    m->steer_vecs.clear();
    m->steer.reset();
}

// Resolve this request's "lm"-target concepts and stage them on the backend.
// Call once per generation, BEFORE the first forward — the graph builders read
// m->steer_vecs to decide whether to emit the add nodes.
//
// Safe to call on every generation: it fully tears down the previous staging, so
// a request with no concepts leaves steering off rather than inheriting the last
// request's vectors (the adapter cache-key class of bug, applied to activations).
static void qw3lm_steer_prepare(Qwen3LM * m) {
    qw3lm_steer_free(m);

    concept_steer_prepare(&m->steer, "lm", m->cfg.n_layers, m->cfg.hidden_size);
    if (!m->steer.active()) {
        return;
    }

    // LM vectors carry no timestep axis; resolve once at t=0.
    m->steer.resolve(0.0f);

    const int H = m->cfg.hidden_size;
    const int L = m->cfg.n_layers;

    struct ggml_init_params ip = {
        /*.mem_size   =*/ggml_tensor_overhead() * (size_t) (L + 2),
        /*.mem_buffer =*/nullptr,
        /*.no_alloc   =*/true,
    };
    m->steer_ctx = ggml_init(ip);
    if (!m->steer_ctx) {
        fprintf(stderr, "[Concept] ERROR: LM steering ctx alloc failed — steering disabled\n");
        m->steer.reset();
        return;
    }

    m->steer_vecs.resize(L, nullptr);
    for (int l = 0; l < L; l++) {
        struct ggml_tensor * sv = ggml_new_tensor_1d(m->steer_ctx, GGML_TYPE_F32, H);
        char                 nm[32];
        snprintf(nm, sizeof(nm), "lm_steer_L%02d", l);
        ggml_set_name(sv, nm);
        m->steer_vecs[l] = sv;
    }

    m->steer_buf = ggml_backend_alloc_ctx_tensors(m->steer_ctx, m->backend);
    if (!m->steer_buf) {
        fprintf(stderr, "[Concept] ERROR: LM steering buffer alloc failed — steering disabled\n");
        qw3lm_steer_free(m);
        return;
    }

    for (int l = 0; l < L; l++) {
        ggml_backend_tensor_set(m->steer_vecs[l], m->steer.layer_ptr(l), 0, (size_t) H * sizeof(float));
    }

    // Report the strongest layer so "is LM steering on?" is answerable from the log.
    double best = 0.0;
    int    bl   = 0;
    for (int l = 0; l < L; l++) {
        const float * p = m->steer.layer_ptr(l);
        double        s = 0.0;
        for (int h = 0; h < H; h++) s += (double) p[h] * p[h];
        if (s > best) { best = s; bl = l; }
    }
    fprintf(stderr, "[Concept] LM steering staged: %d layers, |v|max=%.3f@L%d\n", L, std::sqrt(best), bl);
}

static void qw3lm_forward(Qwen3LM * m, const int * token_ids, int n_tokens, int kv_set, float * logits) {
    if (m->batch_graph.graph.sched_allocated) {
        static_graph_release(&m->batch_graph.graph, m->sched);
        m->batch_graph.built = false;
    }

    const Qwen3LMConfig & c      = m->cfg;
    int                   H      = c.hidden_size;
    int                   kv_pos = m->kv_pos[kv_set];
    int                   kv_len = kv_pos + n_tokens;

    if (kv_len > c.max_seq_len) {
        fprintf(stderr, "[LM-Forward] FATAL: kv_len %d > max_seq %d\n", kv_len, c.max_seq_len);
        return;
    }

    // Attention window rounded up to 256 and clamped to the cache size:
    // fixed shapes over spans of 256 decode steps keep the CUDA graph
    // executable updatable in place.
    const int kv_pad_raw = (int) GGML_PAD(kv_len, 256);
    const int n_kv_pad   = kv_pad_raw < c.max_seq_len ? kv_pad_raw : c.max_seq_len;

    // Persistent arena per shape class: prefill (n_tokens > 1) and
    // decode (n_tokens == 1) keep separate stable first node addresses.
    GraphArena *          arena = (n_tokens > 1) ? &m->arena_prefill : &m->arena_decode;
    struct ggml_context * ctx   = graph_arena_begin(arena);
    struct ggml_cgraph *  gf    = ggml_new_graph_custom(ctx, QW3LM_GRAPH_NODES, false);

    // Inputs
    struct ggml_tensor * positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(positions, "positions");
    ggml_set_input(positions);

    // Causal mask over the padded window: kills the tail past the causal
    // context on every path, prefill and decode alike.
    struct ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv_pad, n_tokens);
    ggml_set_name(mask, "causal_mask");
    ggml_set_input(mask);

    // Embedding via ggml_get_rows (scheduler handles backend fallback)
    struct ggml_tensor * token_ids_t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(token_ids_t, "token_ids");
    ggml_set_input(token_ids_t);

    struct ggml_tensor * hidden = ggml_get_rows(ctx, m->embed_tokens, token_ids_t);
    // Artist token (textual inversion). The prompt builder spliced k copies of a
    // placeholder id into the caption; those positions get the learned vectors
    // added to the placeholder's embedding. The CFG uncond prompt is built
    // WITHOUT the splice, so it contains no such run and is untouched here —
    // the token conditions the positive branch only, by construction.
    {
        const int     art_off = artist_token_find(token_ids, n_tokens);
        ggml_tensor * art     = art_off >= 0 ? artist_token_tensor(m->backend) : nullptr;
        if (art) {
            hidden = ggml_acc(ctx, hidden, art, hidden->nb[1], hidden->nb[2], hidden->nb[3],
                              (size_t) art_off * hidden->nb[1]);
        }
    }

    // KV write positions as data: identical topology at every step, pure
    // CUDA graph replay across the decode loop.
    struct ggml_tensor * kv_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    ggml_set_name(kv_rows, "kv_rows");
    ggml_set_input(kv_rows);

    // Transformer layers
    for (int l = 0; l < c.n_layers; l++) {
        Qwen3Layer * ly = &m->layers[l];

        // Pre-attention norm
        struct ggml_tensor * norm = qwen3_rms_norm(ctx, hidden, ly->input_layernorm, c.rms_norm_eps);

        // Self-attention with KV cache
        struct ggml_tensor * attn =
            qw3lm_build_attn(ctx, gf, c, ly, norm, positions, mask, kv_rows, m->kv_k[kv_set][l], m->kv_v[kv_set][l],
                             n_kv_pad, n_tokens, m->use_flash_attn, m->clamp_fp16);

        // Residual
        hidden = ggml_add(ctx, hidden, attn);
        if (m->clamp_fp16) {
            hidden = ggml_clamp(ctx, hidden, -65504.0f, 65504.0f);
        }

        // Post-attention norm + MLP
        norm                     = qwen3_rms_norm(ctx, hidden, ly->post_attn_layernorm, c.rms_norm_eps);
        struct ggml_tensor * mlp = qwen3_build_mlp(ctx, ly, norm, n_tokens, m->ffn_down_scale);
        hidden                   = ggml_add(ctx, hidden, mlp);
        // Concept steering on the layer output. Applied before the fp16 clamp so
        // the clamp bounds the steered value too. [H] broadcasts over tokens.
        if (!m->steer_vecs.empty() && m->steer_vecs[l]) {
            hidden = ggml_add(ctx, hidden, m->steer_vecs[l]);
        }
        if (m->clamp_fp16) {
            hidden = ggml_clamp(ctx, hidden, -65504.0f, 65504.0f);
        }
    }

    // Final norm
    hidden = qwen3_rms_norm(ctx, hidden, m->final_norm, c.rms_norm_eps);

    // Extract last token hidden state: [H, n_tokens] -> [H, 1]
    if (n_tokens > 1) {
        hidden = ggml_view_1d(ctx, hidden, H, (int64_t) (n_tokens - 1) * H * sizeof(float));
    }

    // LM head: logits = embed_tokens^T @ hidden -> [V, 1]
    struct ggml_tensor * lgt = ggml_mul_mat(ctx, m->embed_tokens, hidden);
    ggml_set_name(lgt, "logits");
    ggml_set_output(lgt);
    ggml_build_forward_expand(gf, lgt);
    qw3lm_vk_f32_acc(m, gf);

    // Schedule + allocate
    ggml_backend_sched_reset(m->sched);
    if (!ggml_backend_sched_alloc_graph(m->sched, gf)) {
        fprintf(stderr, "[LM] FATAL: failed to allocate graph (prefill, %d tokens)\n", n_tokens);
        exit(1);
    }

    // Set token IDs
    ggml_backend_tensor_set(token_ids_t, token_ids, 0, n_tokens * sizeof(int));

    {
        std::vector<int> pos_data(n_tokens);
        for (int i = 0; i < n_tokens; i++) {
            pos_data[i] = (kv_pos - m->kv_base[kv_set]) + i;  // prefix columns carry no position
        }
        ggml_backend_tensor_set(positions, pos_data.data(), 0, n_tokens * sizeof(int));

        std::vector<int64_t> rows_data(n_tokens);
        for (int i = 0; i < n_tokens; i++) {
            rows_data[i] = (int64_t) (kv_pos + i);
        }
        ggml_backend_tensor_set(kv_rows, rows_data.data(), 0, n_tokens * sizeof(int64_t));
    }

    {
        // Causal mask: [n_kv_pad, n_tokens]
        // Row i (query at position kv_pos+i) attends columns [0..kv_pos+i],
        // everything past that carries neg inf, padded tail included.
        std::vector<uint16_t> mask_data((size_t) n_kv_pad * n_tokens);
        for (int i = 0; i < n_tokens; i++) {
            int query_abs_pos = kv_pos + i;
            for (int j = 0; j < n_kv_pad; j++) {
                float v                              = (j <= query_abs_pos) ? 0.0f : -INFINITY;
                mask_data[(size_t) i * n_kv_pad + j] = ggml_fp32_to_fp16(v);
            }
        }
        ggml_backend_tensor_set(mask, mask_data.data(), 0, (size_t) n_kv_pad * n_tokens * sizeof(uint16_t));
    }

    // Compute
    ggml_backend_sched_graph_compute(m->sched, gf);

    // Read logits [V]
    ggml_backend_tensor_get(lgt, logits, 0, c.vocab_size * sizeof(float));

    // Advance KV position. The arena and the sched allocation persist
    // into the next forward.
    m->kv_pos[kv_set] += n_tokens;
}

// Verify forward: token_ids[n_tokens] -> logits[out_V * n_tokens] (ALL positions)
// Used by speculative decoding: target model verifies K draft tokens in one pass.
// Returns one logit vector per input position (not just last).
// lm_offset/lm_count: partial LM head (0 = full vocab).
static void qw3lm_forward_verify(Qwen3LM * m, const int * token_ids, int n_tokens, int kv_set, float * logits,
                                  int lm_offset = 0, int lm_count = 0) {
    // As in qw3lm_forward, which leaves its own graph allocated in the scheduler.
    if (m->batch_graph.graph.sched_allocated) {
        static_graph_release(&m->batch_graph.graph, m->sched);
        m->batch_graph.built = false;
    }
    ggml_backend_sched_reset(m->sched);

    const Qwen3LMConfig & c      = m->cfg;
    int                   kv_pos = m->kv_pos[kv_set];
    int                   kv_len = kv_pos + n_tokens;

    if (kv_len > c.max_seq_len) {
        fprintf(stderr, "[LM-Verify] FATAL: kv_len %d > max_seq %d\n", kv_len, c.max_seq_len);
        return;
    }

    // Attention window rounded up to 256, clamped to cache size (same shape
    // policy as prefill/decode; the mask kills the padded tail).
    const int kv_pad_raw = (int) GGML_PAD(kv_len, 256);
    const int n_kv_pad   = kv_pad_raw < c.max_seq_len ? kv_pad_raw : c.max_seq_len;

    size_t                  ctx_size = (size_t) 16384 * ggml_tensor_overhead() + ggml_graph_overhead();
    struct ggml_init_params gp       = { ctx_size, NULL, true };
    struct ggml_context *   ctx      = ggml_init(gp);
    struct ggml_cgraph *    gf       = ggml_new_graph_custom(ctx, 16384, false);

    // Inputs
    struct ggml_tensor * positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(positions, "positions");
    ggml_set_input(positions);

    // Causal mask over the padded window (always present: covers the padded
    // tail past the causal context).
    struct ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv_pad, n_tokens);
    ggml_set_name(mask, "causal_mask");
    ggml_set_input(mask);

    struct ggml_tensor * token_ids_t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(token_ids_t, "token_ids");
    ggml_set_input(token_ids_t);

    struct ggml_tensor * hidden = ggml_get_rows(ctx, m->embed_tokens, token_ids_t);
    // Artist token (textual inversion). The prompt builder spliced k copies of a
    // placeholder id into the caption; those positions get the learned vectors
    // added to the placeholder's embedding. The CFG uncond prompt is built
    // WITHOUT the splice, so it contains no such run and is untouched here —
    // the token conditions the positive branch only, by construction.
    {
        const int     art_off = artist_token_find(token_ids, n_tokens);
        ggml_tensor * art     = art_off >= 0 ? artist_token_tensor(m->backend) : nullptr;
        if (art) {
            hidden = ggml_acc(ctx, hidden, art, hidden->nb[1], hidden->nb[2], hidden->nb[3],
                              (size_t) art_off * hidden->nb[1]);
        }
    }

    // KV write positions as data (set_rows destinations)
    struct ggml_tensor * kv_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    ggml_set_name(kv_rows, "kv_rows");
    ggml_set_input(kv_rows);

    // Transformer layers
    for (int l = 0; l < c.n_layers; l++) {
        Qwen3Layer * ly = &m->layers[l];

        struct ggml_tensor * norm = qwen3_rms_norm(ctx, hidden, ly->input_layernorm, c.rms_norm_eps);
        struct ggml_tensor * attn =
            qw3lm_build_attn(ctx, gf, c, ly, norm, positions, mask, kv_rows, m->kv_k[kv_set][l], m->kv_v[kv_set][l],
                             n_kv_pad, n_tokens, m->use_flash_attn, m->clamp_fp16);
        hidden = ggml_add(ctx, hidden, attn);
        if (m->clamp_fp16) {
            hidden = ggml_clamp(ctx, hidden, -65504.0f, 65504.0f);
        }

        norm                     = qwen3_rms_norm(ctx, hidden, ly->post_attn_layernorm, c.rms_norm_eps);
        struct ggml_tensor * mlp = qwen3_build_mlp(ctx, ly, norm, n_tokens, m->ffn_down_scale);
        hidden                   = ggml_add(ctx, hidden, mlp);
        // Steering applies here too so the verify path stays bit-comparable with
        // the production forward instead of diverging whenever steering is on.
        if (!m->steer_vecs.empty() && m->steer_vecs[l]) {
            hidden = ggml_add(ctx, hidden, m->steer_vecs[l]);
        }
        if (m->clamp_fp16) {
            hidden = ggml_clamp(ctx, hidden, -65504.0f, 65504.0f);
        }
    }

    // Final norm — keep ALL positions: hidden is [H, n_tokens]
    hidden = qwen3_rms_norm(ctx, hidden, m->final_norm, c.rms_norm_eps);

    // LM head: project ALL hidden states -> [out_V, n_tokens]
    int                  out_V     = (lm_count > 0) ? lm_count : c.vocab_size;
    struct ggml_tensor * lm_weight = m->embed_tokens;
    if (lm_count > 0 && m->lm_head_phase2) {
        lm_weight = m->lm_head_phase2;
    } else if (lm_count > 0) {
        out_V = c.vocab_size;
    }
    struct ggml_tensor * lgt = ggml_mul_mat(ctx, lm_weight, hidden);  // [out_V, n_tokens]
    ggml_set_name(lgt, "logits");
    ggml_set_output(lgt);
    ggml_build_forward_expand(gf, lgt);
    qw3lm_vk_f32_acc(m, gf);

    // Allocate
    if (!ggml_backend_sched_alloc_graph(m->sched, gf)) {
        fprintf(stderr, "[LM] FATAL: failed to allocate graph (verify, %d tokens)\n", n_tokens);
        exit(1);
    }

    ggml_backend_tensor_set(token_ids_t, token_ids, 0, n_tokens * sizeof(int));

    {
        std::vector<int> pos_data(n_tokens);
        for (int i = 0; i < n_tokens; i++) {
            pos_data[i] = (kv_pos - m->kv_base[kv_set]) + i;  // prefix columns carry no position
        }
        ggml_backend_tensor_set(positions, pos_data.data(), 0, n_tokens * sizeof(int));

        std::vector<int64_t> rows_data(n_tokens);
        for (int i = 0; i < n_tokens; i++) {
            rows_data[i] = (int64_t) (kv_pos + i);
        }
        ggml_backend_tensor_set(kv_rows, rows_data.data(), 0, n_tokens * sizeof(int64_t));
    }

    {
        // Causal mask over [n_kv_pad, n_tokens]: query at kv_pos+i attends
        // columns [0..kv_pos+i]; everything past that (padded tail included)
        // carries neg inf.
        std::vector<uint16_t> mask_data((size_t) n_kv_pad * n_tokens);
        for (int i = 0; i < n_tokens; i++) {
            int query_abs_pos = kv_pos + i;
            for (int j = 0; j < n_kv_pad; j++) {
                float v                              = (j <= query_abs_pos) ? 0.0f : -INFINITY;
                mask_data[(size_t) i * n_kv_pad + j] = ggml_fp32_to_fp16(v);
            }
        }
        ggml_backend_tensor_set(mask, mask_data.data(), 0, (size_t) n_kv_pad * n_tokens * sizeof(uint16_t));
    }

    ggml_backend_sched_graph_compute(m->sched, gf);

    // Read ALL logits [out_V, n_tokens]
    ggml_backend_tensor_get(lgt, logits, 0, (size_t) out_V * n_tokens * sizeof(float));

    m->kv_pos[kv_set] += n_tokens;

    ggml_backend_sched_reset(m->sched);
    ggml_free(ctx);
}

// Batched decode forward: N tokens (1 per sequence), batched weight matmuls.
// kv_pos per element from m->kv_pos[kv_sets[i]], supports different prompt lengths.
// kv_sets[N]: which KV set each token uses.
// logits: [N * out_V] output, N logit vectors concatenated.
// lm_offset/lm_count: when lm_count>0, project only [lm_offset..lm_offset+lm_count)
//   of vocab (partial LM head). out_V = lm_count. When 0: full vocab, out_V = V.
static void qw3lm_forward_batch(Qwen3LM *   m,
                                const int * token_ids,
                                const int * kv_sets,
                                int         N,
                                float *     logits,
                                int         lm_offset = 0,
                                int         lm_count  = 0) {
    const Qwen3LMConfig & c   = m->cfg;
    int                   D   = c.head_dim;
    int                   Nh  = c.n_heads;
    int                   Nkv = c.n_kv_heads;

    // Per-element kv_pos (supports different prompt lengths)
    int max_kv_len = 0;
    for (int i = 0; i < N; i++) {
        int kl = m->kv_pos[kv_sets[i]] + 1;
        if (kl > max_kv_len) {
            max_kv_len = kl;
        }
        if (kl > c.max_seq_len) {
            fprintf(stderr, "[LM-Batch] FATAL: kv_len %d > max_seq %d (set %d)\n", kl, c.max_seq_len, kv_sets[i]);
            exit(1);
        }
    }

    // Attention window rounded up to 256 and clamped to the cache size:
    // fixed shapes over spans of 256 decode steps keep the CUDA graph
    // executable updatable in place.
    const int kv_pad_raw = (int) GGML_PAD(max_kv_len, 256);
    const int n_kv_pad   = kv_pad_raw < c.max_seq_len ? kv_pad_raw : c.max_seq_len;

    // Persistent arena: stable node addresses across decode steps.
    struct ggml_cgraph * gf          = nullptr;
    struct ggml_tensor * token_ids_t = nullptr;
    struct ggml_tensor * positions   = nullptr;
    struct ggml_tensor * attn_mask   = nullptr;
    struct ggml_tensor * kv_rows     = nullptr;
    struct ggml_tensor * lgt         = nullptr;
    int                  out_V       = 0;

    const int  s0         = kv_sets[0];
    const bool need_build = !m->batch_graph.built || m->batch_graph.key_n_kv_pad != n_kv_pad ||
                            m->batch_graph.key_N != N || m->batch_graph.key_s0 != s0 ||
                            m->batch_graph.key_lm_offset != lm_offset || m->batch_graph.key_lm_count != lm_count;
    if (need_build) {
        static_graph_release(&m->batch_graph.graph, m->sched);
        m->batch_graph.built      = false;
        struct ggml_context * ctx = graph_arena_begin(&m->arena_batch);
        gf                        = ggml_new_graph_custom(ctx, QW3LM_GRAPH_NODES, false);

        // Embedding via ggml_get_rows (scheduler handles backend fallback)
        token_ids_t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N);
        ggml_set_name(token_ids_t, "token_ids");
        ggml_set_input(token_ids_t);

        // Positions: [N], per-element kv_pos
        positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N);
        ggml_set_name(positions, "positions");
        ggml_set_input(positions);

        // Batched attention mask: [n_kv_pad, 1, 1, N] f16
        // Per-element: 0 for valid KV positions, neg inf past elem kv_len,
        // padded tail included
        attn_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv_pad, 1, 1, N);
        ggml_set_name(attn_mask, "attn_mask");
        ggml_set_input(attn_mask);

        // Per-element KV write positions as data: one row per set, broadcast
        // across the Nkv head dim. Identical topology at every step, pure CUDA
        // graph replay across the batched decode loop.
        kv_rows = ggml_new_tensor_3d(ctx, GGML_TYPE_I64, 1, 1, N);
        ggml_set_name(kv_rows, "kv_rows");
        ggml_set_input(kv_rows);

            struct ggml_tensor * hidden = ggml_get_rows(ctx, m->embed_tokens, token_ids_t);
        // Artist token (textual inversion). The prompt builder spliced k copies of a
        // placeholder id into the caption; those positions get the learned vectors
        // added to the placeholder's embedding. The CFG uncond prompt is built
        // WITHOUT the splice, so it contains no such run and is untouched here —
        // the token conditions the positive branch only, by construction.
        {
            const int     art_off = artist_token_find(token_ids, N);
            ggml_tensor * art     = art_off >= 0 ? artist_token_tensor(m->backend) : nullptr;
            if (art) {
                hidden = ggml_acc(ctx, hidden, art, hidden->nb[1], hidden->nb[2], hidden->nb[3],
                                  (size_t) art_off * hidden->nb[1]);
            }
        }

        for (int l = 0; l < c.n_layers; l++) {
            Qwen3Layer * ly = &m->layers[l];

            // Pre-attention norm [H, N]
            struct ggml_tensor * norm = qwen3_rms_norm(ctx, hidden, ly->input_layernorm, c.rms_norm_eps);

            // Batched QKV projections (fused, partial, or separate)
            struct ggml_tensor *q, *k, *v;
            int                 q_dim  = Nh * D;
            int                 kv_dim = Nkv * D;
            if (ly->qkv) {
                struct ggml_tensor * qkv = qwen3_linear(ctx, ly->qkv, norm);
                q                        = ggml_cont(ctx, ggml_view_2d(ctx, qkv, q_dim, N, qkv->nb[1], 0));
                k = ggml_cont(ctx, ggml_view_2d(ctx, qkv, kv_dim, N, qkv->nb[1], (size_t) q_dim * qkv->nb[0]));
                v = ggml_cont(ctx,
                              ggml_view_2d(ctx, qkv, kv_dim, N, qkv->nb[1], (size_t) (q_dim + kv_dim) * qkv->nb[0]));
            } else if (ly->qk) {
                struct ggml_tensor * qk = qwen3_linear(ctx, ly->qk, norm);
                q                       = ggml_cont(ctx, ggml_view_2d(ctx, qk, q_dim, N, qk->nb[1], 0));
                k = ggml_cont(ctx, ggml_view_2d(ctx, qk, kv_dim, N, qk->nb[1], (size_t) q_dim * qk->nb[0]));
                v = qwen3_linear(ctx, ly->v_proj, norm);
            } else {
                q = qwen3_linear_lora(ctx, ly->q_proj, qwen3_lora_slot(ly->lora, QW_LORA_Q), norm);
                k = qwen3_linear_lora(ctx, ly->k_proj, qwen3_lora_slot(ly->lora, QW_LORA_K), norm);
                v = qwen3_linear_lora(ctx, ly->v_proj, qwen3_lora_slot(ly->lora, QW_LORA_V), norm);
            }

            // Reshape to heads: [D, Heads, N]
            q = ggml_reshape_3d(ctx, q, D, Nh, N);
            k = ggml_reshape_3d(ctx, k, D, Nkv, N);
            v = ggml_reshape_3d(ctx, v, D, Nkv, N);

            // QK-Norm (rms_norm on dim0=D, per head per seq)
            q = ggml_rms_norm(ctx, q, c.rms_norm_eps);
            q = ggml_mul(ctx, q, qwen3_f32(ctx, ly->q_norm));
            k = ggml_rms_norm(ctx, k, c.rms_norm_eps);
            k = ggml_mul(ctx, k, qwen3_f32(ctx, ly->k_norm));

            // RoPE: positions [N] maps to dim 2 of [D, Heads, N]
            q = ggml_rope_ext(ctx, q, positions, NULL, D, 2, 0, c.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(ctx, k, positions, NULL, D, 2, 0, c.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

            // Contiguous for clean slicing
            q = ggml_cont(ctx, q);
            k = ggml_cont(ctx, k);
            v = ggml_cont(ctx, v);

            // Clamp V before F16 cast (sub-Ampere FP16 accumulation overflow)
            if (m->clamp_fp16) {
                v = ggml_clamp(ctx, v, -65504.0f, 65504.0f);
            }

            // Batched attention with 4D KV cache
            float scale = 1.0f / sqrtf((float) D);

            // Write new K,V to the 4D cache via set_rows over the N consecutive
            // sets: dst views the [D, max_seq, Nkv, N] slice starting at s0, src
            // reshapes the fresh [D, Nkv, N] to [D, 1, Nkv, N] (same layout), and
            // kv_rows [1, 1, N] carries one destination row per set, broadcast
            // across Nkv.
            // sets are always consecutive: [s0, s0+1, ..., s0+N-1]
            size_t off_s0 = (size_t) s0 * m->kv_k4[l]->nb[3];

            struct ggml_tensor * k_sets = ggml_view_4d(ctx, m->kv_k4[l], D, c.max_seq_len, Nkv, N, m->kv_k4[l]->nb[1],
                                                       m->kv_k4[l]->nb[2], m->kv_k4[l]->nb[3], off_s0);
            struct ggml_tensor * v_sets = ggml_view_4d(ctx, m->kv_v4[l], D, c.max_seq_len, Nkv, N, m->kv_v4[l]->nb[1],
                                                       m->kv_v4[l]->nb[2], m->kv_v4[l]->nb[3], off_s0);

            struct ggml_tensor * k_new = ggml_reshape_4d(ctx, k, D, 1, Nkv, N);
            struct ggml_tensor * v_new = ggml_reshape_4d(ctx, v, D, 1, Nkv, N);

            ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_sets, k_new, kv_rows));
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_sets, v_new, kv_rows));

            // Q: [D, Nh, N] -> [D, 1, Nh, N] (n_batch=1, ne3=N for batched flash_attn)
            struct ggml_tensor * q4 = ggml_reshape_4d(ctx, q, D, 1, Nh, N);

            // Batched KV read: [D, n_kv_pad, Nkv, N] view of 4D cache
            struct ggml_tensor * k_batch = ggml_view_4d(ctx, m->kv_k4[l], D, n_kv_pad, Nkv, N, m->kv_k4[l]->nb[1],
                                                        m->kv_k4[l]->nb[2], m->kv_k4[l]->nb[3], off_s0);
            struct ggml_tensor * v_batch = ggml_view_4d(ctx, m->kv_v4[l], D, n_kv_pad, Nkv, N, m->kv_v4[l]->nb[1],
                                                        m->kv_v4[l]->nb[2], m->kv_v4[l]->nb[3], off_s0);

            // Batched attention (flash or F32 manual fallback)
            struct ggml_tensor * attn_result =
                m->use_flash_attn ? ggml_flash_attn_ext(ctx, q4, k_batch, v_batch, attn_mask, scale, 0.0f, 0.0f) :
                                    qwen3_attn_f32(ctx, q4, k_batch, v_batch, attn_mask, scale);
            if (m->use_flash_attn) {
                ggml_prec_set_acc(attn_result, GGML_PREC_F32);
            }

            // Output: [D, Nh, 1, N] -> [Nh*D, N]
            struct ggml_tensor * attn_cat = ggml_reshape_2d(ctx, attn_result, Nh * D, N);

            // Batched O proj
            struct ggml_tensor * attn_out = qwen3_linear_lora(ctx, ly->o_proj, qwen3_lora_slot(ly->lora, QW_LORA_O), attn_cat);
            hidden                        = ggml_add(ctx, hidden, attn_out);
            if (m->clamp_fp16) {
                hidden = ggml_clamp(ctx, hidden, -65504.0f, 65504.0f);
            }

            // Batched FFN
            norm                     = qwen3_rms_norm(ctx, hidden, ly->post_attn_layernorm, c.rms_norm_eps);
            struct ggml_tensor * mlp = qwen3_build_mlp(ctx, ly, norm, N, m->ffn_down_scale);
            hidden                   = ggml_add(ctx, hidden, mlp);
            // Concept steering (see qw3lm_forward). Must be applied on the
            // batched path too — phase-1/phase-2 generation runs through here,
            // so hooking only the single-sequence forward would leave steering
            // silently dead on the default path.
            if (!m->steer_vecs.empty() && m->steer_vecs[l]) {
                hidden = ggml_add(ctx, hidden, m->steer_vecs[l]);
            }
            if (m->clamp_fp16) {
                hidden = ggml_clamp(ctx, hidden, -65504.0f, 65504.0f);
            }
        }

        // Final norm + LM head
        hidden                         = qwen3_rms_norm(ctx, hidden, m->final_norm, c.rms_norm_eps);
        out_V                          = (lm_count > 0) ? lm_count : c.vocab_size;
        struct ggml_tensor * lm_weight = m->embed_tokens;
        if (lm_count > 0 && m->lm_head_phase2) {
            // Pre-extracted partial head: contiguous tensor, no view needed
            lm_weight = m->lm_head_phase2;
        } else if (lm_count > 0) {
            // No pre-extracted head available, fall back to full vocab
            out_V = c.vocab_size;
        }
        lgt = ggml_mul_mat(ctx, lm_weight, hidden);  // [out_V, N]
        ggml_set_name(lgt, "logits");
        ggml_set_output(lgt);
        ggml_build_forward_expand(gf, lgt);
        qw3lm_vk_f32_acc(m, gf);

        if (!static_graph_alloc(&m->batch_graph.graph, m->backend, m->sched, gf)) {
            fprintf(stderr, "[LM] FATAL: failed to allocate graph (batch decode, N=%d)\n", N);
            exit(1);
        }

        m->batch_graph.gf            = gf;
        m->batch_graph.token_ids_t   = token_ids_t;
        m->batch_graph.positions     = positions;
        m->batch_graph.kv_rows       = kv_rows;
        m->batch_graph.attn_mask     = attn_mask;
        m->batch_graph.lgt           = lgt;
        m->batch_graph.out_V         = out_V;
        m->batch_graph.key_n_kv_pad  = n_kv_pad;
        m->batch_graph.key_N         = N;
        m->batch_graph.key_s0        = s0;
        m->batch_graph.key_lm_offset = lm_offset;
        m->batch_graph.key_lm_count  = lm_count;
        m->batch_graph.pos_data.resize((size_t) N);
        m->batch_graph.rows_data.resize((size_t) N);
        m->batch_graph.mask_data.resize((size_t) n_kv_pad * (size_t) N);
        m->batch_graph.built = true;
    } else {
        gf          = m->batch_graph.gf;
        token_ids_t = m->batch_graph.token_ids_t;
        positions   = m->batch_graph.positions;
        kv_rows     = m->batch_graph.kv_rows;
        attn_mask   = m->batch_graph.attn_mask;
        lgt         = m->batch_graph.lgt;
        out_V       = m->batch_graph.out_V;
    }

    // Set token IDs
    ggml_backend_tensor_set(token_ids_t, token_ids, 0, N * sizeof(int));

    for (int i = 0; i < N; i++) {
        m->batch_graph.pos_data[(size_t) i]  = m->kv_pos[kv_sets[i]] - m->kv_base[kv_sets[i]];
        m->batch_graph.rows_data[(size_t) i] = (int64_t) m->kv_pos[kv_sets[i]];
    }
    ggml_backend_tensor_set(positions, m->batch_graph.pos_data.data(), 0, (size_t) N * sizeof(int));
    ggml_backend_tensor_set(kv_rows, m->batch_graph.rows_data.data(), 0, (size_t) N * sizeof(int64_t));

    // Attention mask: [n_kv_pad, 1, 1, N] f16
    // 0.0 for valid KV positions, neg inf past each element's kv_len,
    // padded tail included
    for (int i = 0; i < N; i++) {
        int kvl = m->kv_pos[kv_sets[i]] + 1;
        for (int j = 0; j < n_kv_pad; j++) {
            m->batch_graph.mask_data[(size_t) i * (size_t) n_kv_pad + (size_t) j] =
                ggml_fp32_to_fp16((j < kvl) ? 0.0f : -INFINITY);
        }
    }
    ggml_backend_tensor_set(attn_mask, m->batch_graph.mask_data.data(), 0,
                            m->batch_graph.mask_data.size() * sizeof(uint16_t));
    static_graph_compute(&m->batch_graph.graph, m->backend, m->sched, gf);

    // Read logits [out_V, N]
    ggml_backend_tensor_get(lgt, logits, 0, (size_t) out_V * N * sizeof(float));

    // Advance all KV positions. The arena and the sched allocation
    // persist into the next forward.
    for (int i = 0; i < N; i++) {
        m->kv_pos[kv_sets[i]]++;
    }
}

// Free all resources
static void qw3lm_free(Qwen3LM * m) {
    static_graph_release(&m->batch_graph.graph, m->sched);
    graph_arena_free(&m->arena_batch);
    graph_arena_free(&m->arena_decode);
    graph_arena_free(&m->arena_prefill);
    if (m->sched) {
        ggml_backend_sched_free(m->sched);
    }
    if (m->lm_head_buf) {
        ggml_backend_buffer_free(m->lm_head_buf);
    }
    if (m->lm_head_ctx) {
        ggml_free(m->lm_head_ctx);
    }
    qw3lm_steer_free(m);
    if (m->kv_buf) {
        ggml_backend_buffer_free(m->kv_buf);
    }
    if (m->kv_ctx) {
        ggml_free(m->kv_ctx);
    }
    backend_release(m->backend, m->cpu_backend);
    wctx_free(&m->wctx);
    *m = {};
}
