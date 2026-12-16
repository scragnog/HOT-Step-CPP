#pragma once
// Flash LM adapter training (LoRA, DoRA, LoKr): the stack walker over flash-lm-train-graph.h.
//
// Per-block recompute, as the YuE2 trainer does (train/yue2-aitk-block-executor.h): the
// forward runs one logical layer per graph and keeps each layer's input on the device;
// the backward rebuilds one layer at a time with its input as a parameter, seeds it with
// the gradient arriving on its output, and writes the input gradient for the layer below.
// LoRA gradients add into device sums, so a core layer's pair collects both loop visits.
//
// The loop: the prelude reaches the loss only through the write vector (loop.projection
// of the prelude's output). The first core visit starts from the per-position table, so
// its block takes no input gradient; the write's gradient, summed over both visit starts,
// becomes the prelude's output gradient.
//
// A window can start after a detached prefix: a forward-only pass over the prefix tokens
// (adapter on) leaves each delta layer's conv tail and state and each attention layer's
// K/V in the window's prefix canvases. Nothing differentiates through them.

#include "../safetensors.h"
#include "../train/st-write.h"
#include "flash-lm-train-graph.h"
#include "ggml-alloc.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <initializer_list>
#include <map>
#include <string>
#include <vector>

#define FLASH_TRAIN_NODES 32768

// ---------------------------------------------------------------------------------------
// Step profile, on when FLASH_TRAIN_PROFILE is set: wall time per bucket, per step. Each
// graph compute is timed by its label (layer kind and direction) and synchronised; "graph
// check + alloc" is the supports_op walk and the allocator; the rest are host work (window
// buffers, label rows, gradient zeroing). The run loop owns the steps (flash_train_prof_step).
// Off, it costs one bool test per call and nothing else changes.

struct FlashTrainProf {
    bool                                            on = getenv("FLASH_TRAIN_PROFILE") != nullptr;
    std::map<std::string, double>                   step;  // this step's buckets
    std::map<std::string, std::map<std::string, double>> sum;  // per step kind, over the counted steps
    std::map<std::string, int>                      steps;
    std::map<std::string, double>                   wall;
};

static FlashTrainProf & flash_train_prof() {
    static FlashTrainProf p;
    return p;
}

// Reads the clock only while profiling.
struct FlashProfScope {
    const char *                          key;
    bool                                  on;
    std::chrono::steady_clock::time_point t0;
    explicit FlashProfScope(const char * k) : key(k), on(flash_train_prof().on) {
        if (on) {
            t0 = std::chrono::steady_clock::now();
        }
    }
    ~FlashProfScope() {
        if (on) {
            flash_train_prof().step[key] +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
    }
};

// A JSON number, or null when not finite: a norm's FP32 sum of squares overflows on large
// finite weights, and a bare inf or nan would make the whole event line unreadable.
static std::string flash_train_json_num(double v) {
    if (!std::isfinite(v)) {
        return "null";
    }
    char b[32];
    snprintf(b, sizeof(b), "%.6g", v);
    return b;
}

// End of a step of `kind` that took `ms`: fold its buckets in (unless `count` is false, for
// the warm-up step) and start the next.
static void flash_train_prof_step(const char * kind, double ms, bool count) {
    FlashTrainProf & p = flash_train_prof();
    if (!p.on) {
        return;
    }
    if (count) {
        for (const auto & b : p.step) {
            p.sum[kind][b.first] += b.second;
        }
        p.steps[kind]++;
        p.wall[kind] += ms;
    }
    p.step.clear();
}

// One table per step kind: mean ms per step for each bucket and its share of the step.
static void flash_train_prof_print() {
    FlashTrainProf & p = flash_train_prof();
    for (const auto & k : p.sum) {
        const int    n    = p.steps[k.first];
        const double wall = p.wall[k.first] / n;
        double       seen = 0;
        printf("profile %s: %d steps, mean %.1f ms a step\n", k.first.c_str(), n, wall);
        std::vector<std::pair<double, std::string>> rows;
        for (const auto & b : k.second) {
            rows.push_back({ b.second / n, b.first });
            seen += b.second / n;
        }
        rows.push_back({ wall - seen, "unmeasured (graph build, host)" });
        std::sort(rows.rbegin(), rows.rend());
        for (const auto & r : rows) {
            printf("  %-34s %9.1f ms %5.1f%%\n", r.second.c_str(), r.first, 100.0 * r.first / wall);
        }
    }
    fflush(stdout);
}

// Weights only, on one backend: no cache, no scheduler. f32 converts every weight to F32
// (the parity gates run this way); otherwise the GGUF's own types.
static bool flash_train_load(FlashLM * m, const char * path, ggml_backend_t backend, bool f32, int visits) {
    *m = {};
    gguf_init_params gp  = { true, nullptr };
    gguf_context *   hdr = gguf_init_from_file(path, gp);
    const char *     fam = hdr ? flash_gguf_family(hdr) : nullptr;
    const bool       ok  = fam && !strcmp(fam, "Flash LM");
    if (hdr) {
        gguf_free(hdr);
    }
    if (!ok || !gf_load(&m->gf, path)) {
        fprintf(stderr, "[Flash-Train] %s is not a Flash LM GGUF\n", path);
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
    m->visits           = visits;

    int64_t sec = gguf_find_key(g.gguf, "qwen35.rope.dimension_sections");
    int64_t rec = gguf_find_key(g.gguf, "qwen35.attention.recurrent_layers");
    // positive sizes first: later checks and the graphs divide by them
    if (m->n_embd <= 0 || m->n_head <= 0 || m->n_head_kv <= 0 || m->head_dim <= 0 || m->d_state <= 0 ||
        m->dt_rank <= 0 || m->n_group <= 0 || m->d_conv < 2 || m->loop_start < 0 || m->loop_length <= 0 ||
        m->n_layer <= 0 || m->loop_depth < 1 || visits < 1 || visits > m->loop_depth || m->n_layer > FLASH_LM_MAX_LAYERS || sec < 0 ||
        rec < 0 || gguf_get_arr_n(g.gguf, sec) != 4 || (int) gguf_get_arr_n(g.gguf, rec) < m->n_layer ||
        m->d_inner != m->dt_rank * m->d_state || m->head_dim * m->n_head != m->n_embd || m->n_group != m->dt_rank ||
        m->n_head % m->n_head_kv != 0) {
        fprintf(stderr, "[Flash-Train] unsupported loop or layer metadata in %s\n", path);
        gf_close(&m->gf);
        return false;
    }
    memcpy(m->rope_sections, gguf_get_arr_data(g.gguf, sec), sizeof(m->rope_sections));
    const int8_t * recurrent = (const int8_t *) gguf_get_arr_data(g.gguf, rec);

    wctx_init(&m->wctx, (int) gguf_get_n_tensors(g.gguf));
    int  missing = 0;
    auto load    = [&](const std::string & name, bool to_f32) -> ggml_tensor * {
        if (gguf_find_tensor(g.gguf, name.c_str()) < 0) {
            fprintf(stderr, "[Flash-Train] %s: tensor %s missing\n", path, name.c_str());
            missing++;
            return nullptr;
        }
        return to_f32 || f32 ? gf_load_tensor_f32(&m->wctx, g, name) : gf_load_tensor(&m->wctx, g, name);
    };
    // The tied head stays F32 whatever the other weights are. On CUDA its backward rounds
    // dlogits, (p - onehot) / n over 280k rows and mostly below F16's normal range, to the
    // weight type, and in F16 they underflow: gate 3 min factor cosine 0.9968 with an F16
    // head, 0.99997 with F32. Costs 1.15 GB.
    m->tok_embd     = load("token_embd.weight", true);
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
        auto name   = [&](const char * suffix) { return "blk." + std::to_string(il) + "." + suffix; };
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
    if (missing || !wctx_alloc(&m->wctx, backend)) {
        wctx_free(&m->wctx);
        gf_close(&m->gf);
        return false;
    }
    m->n_vocab = (int) m->tok_embd->ne[1];
    gf_close(&m->gf);
    return true;
}

static void flash_train_unload(FlashLM * m) {
    wctx_free(&m->wctx);
    *m = {};
}

// The GGUF block that owns a layer's weights and adapter: later core visits map to the first.
static int flash_train_owner(const FlashLM * m, int il) {
    const int core_end = m->loop_start + m->loop_length * m->loop_depth;
    return il >= m->loop_start && il < core_end ? m->loop_start + (il - m->loop_start) % m->loop_length : il;
}

// ---------------------------------------------------------------------------------------
// Adapter: one site per owning block and tensor (flash-adapter-sites.h), plus a gradient sum of
// the same shape.

struct FlashTrainAdapter {
    int                   kind  = FLASH_ADAPTER_LORA;
    int                   rank  = 0;     // LoRA rank, or LoKr dim
    float                 scale = 0.0f;  // alpha / rank (LoKr: each site's lokr.scale)
    FlashLoraLayer        w[FLASH_LM_MAX_LAYERS];
    FlashLoraLayer        grad[FLASH_LM_MAX_LAYERS];
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
};

static void flash_train_adapter_free(FlashTrainAdapter * a) {
    if (a->buf) {
        ggml_backend_buffer_free(a->buf);
    }
    if (a->ctx) {
        ggml_free(a->ctx);
    }
    *a = {};
}

// One trainable site: the frozen matrix it adapts, its factors and their gradient sums.
struct FlashTrainSite {
    ggml_tensor *   w;
    FlashLoraPair * p;
    FlashLoraPair * g;
};

// Every site's factors and gradient sums in the one order (sites in order, factors per
// flash_site_params). kaiming: which factors start from PEFT's Kaiming-uniform draw (the rest
// start at zero, or DoRA's m at the norm).
static void flash_train_site_lists(const std::vector<FlashTrainSite> & sites, std::vector<ggml_tensor *> * params,
                                   std::vector<ggml_tensor *> * grads, std::vector<bool> * kaiming = nullptr) {
    for (const FlashTrainSite & s : sites) {
        std::vector<FlashSiteParam> ps, gs;
        flash_site_params(*s.p, &ps);
        flash_site_params(*s.g, &gs);
        for (size_t i = 0; i < ps.size(); i++) {
            params->push_back(ps[i].t);
            grads->push_back(gs[i].t);
            if (kaiming) {
                kaiming->push_back(!ps[i].zero_init && ps[i].t != s.p->m);
            }
        }
    }
}

static std::vector<FlashTrainSite> flash_train_sites(FlashTrainAdapter * a, const FlashLM * m) {
    std::vector<FlashTrainSite> out;
    for (int il = 0; il < m->n_layer; il++) {
        for (int s = 0; s < FLASH_LORA_SLOTS; s++) {
            if (flash_pair_on(a->w[il].f[s])) {
                out.push_back({ flash_lm_lora_base(m->layers[il], s), &a->w[il].f[s], &a->grad[il].f[s] });
            }
        }
    }
    return out;
}

// Every owning block gets all its sites, zero-filled, with zeroed gradient sums. kind: LoRA,
// DoRA or LoKr; rank is the LoKr dim for LoKr. A DoRA adapter needs flash_train_dora_init.
static bool flash_train_adapter_init(FlashTrainAdapter * a, const FlashLM * m, ggml_backend_t backend, int rank,
                                     float alpha, int kind = FLASH_ADAPTER_LORA, int lokr_factor = 8) {
    *a                   = {};
    a->kind              = kind;
    a->rank              = rank;
    a->scale             = alpha / (float) rank;
    ggml_init_params ip  = { (size_t) 8 * FLASH_LM_MAX_LAYERS * FLASH_LORA_SLOTS * ggml_tensor_overhead() + 1024,
                             nullptr, true };
    a->ctx               = ggml_init(ip);
    for (int il = 0; il < m->n_layer; il++) {
        if (flash_train_owner(m, il) != il) {
            continue;
        }
        const FlashLMLayer & L = m->layers[il];
        for (int s = 0; s < FLASH_LORA_SLOTS; s++) {
            if (!flash_lora_slot_on(L.recurrent, s)) {
                continue;
            }
            const ggml_tensor * W = flash_lm_lora_base(L, s);
            flash_site_new(a->ctx, "blk." + std::to_string(il) + "." + flash_lora_slot_names[s], kind, W->ne[0], W->ne[1],
                           rank, alpha, lokr_factor, &a->w[il].f[s], &a->grad[il].f[s]);
        }
    }
    a->buf = ggml_backend_alloc_ctx_tensors(a->ctx, backend);
    if (!a->buf) {
        fprintf(stderr, "[Flash-Train] cannot allocate the adapter\n");
        flash_train_adapter_free(a);
        return false;
    }
    ggml_backend_buffer_clear(a->buf, 0);
    return true;
}

// Fill the factors from a safetensors file in the layout flash_train_adapter_save writes (F32,
// torch order). Every factor must be present, except DoRA's m: one the file lacks is left as it
// is (a LoRA file read into a DoRA adapter).
static bool flash_train_sites_read(const std::vector<FlashTrainSite> & sites, const char * path, const char * who) {
    STFile st = {};
    if (!st_open(&st, path)) {
        fprintf(stderr, "[%s] cannot open adapter %s\n", who, path);
        return false;
    }
    int bad = 0;
    for (const FlashTrainSite & s : sites) {
        std::vector<FlashSiteParam> ps;
        flash_site_params(*s.p, &ps);
        for (const FlashSiteParam & q : ps) {
            const std::vector<int64_t> sh   = flash_site_shape(*s.p, q.t);
            const float *              data = sh.size() == 1 ? flash_st_f32(st, ggml_get_name(q.t), { sh[0] }) :
                                                               flash_st_f32(st, ggml_get_name(q.t), { sh[0], sh[1] });
            if (!data && q.t == s.p->m && !st_find(st, ggml_get_name(q.t))) {
                continue;
            }
            if (!data) {
                fprintf(stderr, "[%s] adapter %s: %s missing, not F32 or the wrong size\n", who, path, ggml_get_name(q.t));
                bad++;
                continue;
            }
            ggml_backend_tensor_set(q.t, data, 0, ggml_nbytes(q.t));
        }
    }
    st_close(&st);
    return bad == 0;
}

static bool flash_train_adapter_read(FlashTrainAdapter * a, const FlashLM * m, const char * path) {
    return flash_train_sites_read(flash_train_sites(a, m), path, "Flash-Train");
}

// Write the sites in the layout flash_train_sites_read and the inference loaders read, plus
// lora.scale: alpha / rank, or 1 for LoKr (each LoKr site carries its own lokr_scale).
static bool flash_train_sites_save(const std::vector<FlashTrainSite> & sites, int kind, int rank, float scale,
                                   const char * format, const char * path, const std::string & trigger) {
    std::vector<std::vector<float>> data;
    std::vector<STWTensor>          ts;
    data.reserve(5 * sites.size() + 1);
    for (const FlashTrainSite & s : sites) {
        std::vector<FlashSiteParam> ps;
        flash_site_params(*s.p, &ps);
        for (const FlashSiteParam & q : ps) {
            data.emplace_back(ggml_nelements(q.t));
            ggml_backend_tensor_get(q.t, data.back().data(), 0, ggml_nbytes(q.t));
            ts.push_back({ ggml_get_name(q.t), flash_site_shape(*s.p, q.t), data.back().data() });
        }
        if (s.p->lokr.w1) {
            const std::string name = ggml_get_name(s.p->lokr.w1);
            data.push_back({ s.p->lokr.scale });
            ts.push_back({ name.substr(0, name.size() - strlen(".lokr_w1")) + ".lokr_scale", { 1 }, data.back().data() });
        }
    }
    data.push_back({ kind == FLASH_ADAPTER_LOKR ? 1.0f : scale });
    ts.push_back({ "lora.scale", { 1 }, data.back().data() });
    std::vector<std::pair<std::string, std::string>> meta = {
        { "format", format }, { kind == FLASH_ADAPTER_LOKR ? "dim" : "rank", std::to_string(rank) },
        { "alpha", std::to_string(scale * rank) } };
    if (kind != FLASH_ADAPTER_LORA) {
        meta.push_back({ "adapter", flash_adapter_kind_name(kind) });  // LoRA files stay as they were
    }
    if (!trigger.empty()) {
        meta.push_back({ "hot_step_trigger", trigger });
        meta.push_back({ "hot_step_trigger_position", "prepend" });
        meta.push_back({ "modelspec.trigger_phrase", trigger });
    }
    return st_write_file(path, ts, meta, STW_F32);
}

static bool flash_train_adapter_save(FlashTrainAdapter * a, const FlashLM * m, const char * path,
                                     const std::string & trigger = {}) {
    const char * format = a->kind == FLASH_ADAPTER_LOKR ? "flash-lm-lokr-v1" :
                          a->kind == FLASH_ADAPTER_DORA ? "flash-lm-dora-v1" : "flash-lm-lora-v1";
    return flash_train_sites_save(flash_train_sites(a, m), a->kind, a->rank, a->scale, format, path, trigger);
}

// Zero one site's gradient sums (a site's sums are themselves a site: flash_site_params walks them).
static void flash_train_pair_zero_grad(const FlashLoraPair & g) {
    std::vector<FlashSiteParam> gs;
    flash_site_params(g, &gs);
    for (const FlashSiteParam & q : gs) {
        ggml_backend_tensor_memset(q.t, 0, 0, ggml_nbytes(q.t));
    }
}

static void flash_train_adapter_zero_grad(FlashTrainAdapter * a) {
    FlashProfScope ps("zero grad");
    for (const FlashLoraLayer & L : a->grad) {
        for (const FlashLoraPair & g : L.f) {
            flash_train_pair_zero_grad(g);
        }
    }
}

// ---------------------------------------------------------------------------------------
// The rows the loss scores: their vocabulary ids in row order, each id's row (-1 when not
// scored), and the F32 [n_embd, rows] matrix of those embedding rows on the device.

struct FlashTrainHead {
    std::vector<int>      ids, row;
    ggml_tensor *         w   = nullptr;
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
};

static void flash_train_head_free(FlashTrainHead * hd) {
    if (hd->buf) {
        ggml_backend_buffer_free(hd->buf);
    }
    if (hd->ctx) {
        ggml_free(hd->ctx);
    }
    *hd = {};
}

static bool flash_train_head_init(FlashTrainHead * hd, const FlashLM * m, ggml_backend_t backend,
                                  const std::vector<int> & ids) {
    *hd     = {};
    hd->ids = ids;
    hd->row.assign(m->n_vocab, -1);
    for (size_t r = 0; r < ids.size(); r++) {
        if (ids[r] < 0 || ids[r] >= m->n_vocab || hd->row[ids[r]] >= 0) {
            fprintf(stderr, "[Flash-Train] head row %d is outside the vocabulary or repeated\n", ids[r]);
            return false;
        }
        hd->row[ids[r]] = (int) r;
    }
    ggml_init_params ip = { 2 * ggml_tensor_overhead(), nullptr, true };
    hd->ctx             = ggml_init(ip);
    hd->w               = ggml_new_tensor_2d(hd->ctx, GGML_TYPE_F32, m->n_embd, (int64_t) ids.size());
    hd->buf             = ggml_backend_alloc_ctx_tensors(hd->ctx, backend);
    if (!hd->buf) {
        flash_train_head_free(hd);
        return false;
    }
    const size_t       row_bytes = (size_t) m->n_embd * sizeof(float);  // tok_embd stays F32
    std::vector<float> v((size_t) m->n_embd);
    for (size_t r = 0; r < ids.size(); r++) {
        ggml_backend_tensor_get(m->tok_embd, v.data(), (size_t) ids[r] * row_bytes, row_bytes);
        ggml_backend_tensor_set(hd->w, v.data(), r * row_bytes, row_bytes);
    }
    return true;
}

// ---------------------------------------------------------------------------------------
// One window: its inputs, the layer checkpoints and the prefix canvases, on the device.

struct FlashTrainWindow {
    int                             n = 0, prefix = 0;
    const FlashTrainHead *          head = nullptr;  // scored rows; null scores every row
    bool                            keep  = false;  // all checkpoints (backward) or two (forward only)
    std::vector<int>                order;          // GGUF layer per logical layer
    FlashWindowInputs               in;
    ggml_tensor *                   tok   = nullptr;  // I32 [n]
    ggml_tensor *                   labels = nullptr;  // F32 [scored rows, n]: backward, or forward-only with a head
    std::vector<ggml_tensor *>      h;                // checkpoints [n_embd, n]
    ggml_tensor *                   write = nullptr, *dwrite = nullptr;
    ggml_tensor *                   grad[2] = { nullptr, nullptr };
    std::vector<FlashLayerPrefix>   pre;  // per logical layer, what this window starts from
    ggml_context *                  ctx = nullptr;
    ggml_backend_buffer_t           buf = nullptr;
};

static void flash_train_window_free(FlashTrainWindow * w) {
    FlashProfScope ps("window free");
    if (w->buf) {
        ggml_backend_buffer_free(w->buf);
    }
    if (w->ctx) {
        ggml_free(w->ctx);
    }
    *w = {};
}

static ggml_tensor * flash_train_h(const FlashTrainWindow * w, int i) {
    return w->keep ? w->h[i] : w->h[i % 2];
}

// keep: every layer input stays for the backward. backward: gradient buffers and labels.
// head: the rows the loss scores (kept by the caller), or null for every row. A forward-only
// window with a head also gets labels, for flash_train_window_loss (held-out loss).
static bool flash_train_window_init(FlashTrainWindow * w, const FlashLM * m, ggml_backend_t backend, int n, int prefix,
                                    bool keep, bool backward, const FlashTrainHead * head = nullptr) {
    FlashProfScope ps("window init");
    *w        = {};
    w->n      = n;
    w->prefix = prefix;
    w->head   = head;
    w->keep   = keep;
    w->order  = flash_lm_schedule(m);
    const int L = (int) w->order.size();
    ggml_init_params ip = { (size_t) (8 * L + 64) * ggml_tensor_overhead() + 1024, nullptr, true };
    w->ctx              = ggml_init(ip);
    ggml_context * c    = w->ctx;
    w->tok              = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    w->in.n             = n;
    w->in.prefix        = prefix;
    w->in.pos           = ggml_new_tensor_1d(c, GGML_TYPE_I32, 4 * n);
    w->in.mask          = ggml_new_tensor_2d(c, GGML_TYPE_F32, prefix + n, n);
    for (int i = 0; i < (keep ? L + 1 : 2); i++) {
        w->h.push_back(ggml_new_tensor_2d(c, GGML_TYPE_F32, m->n_embd, n));
    }
    w->write = ggml_new_tensor_2d(c, GGML_TYPE_F32, m->n_embd, n);
    if (backward) {
        w->dwrite  = ggml_new_tensor_2d(c, GGML_TYPE_F32, m->n_embd, n);
        w->grad[0] = ggml_new_tensor_2d(c, GGML_TYPE_F32, m->n_embd, n);
        w->grad[1] = ggml_new_tensor_2d(c, GGML_TYPE_F32, m->n_embd, n);
    }
    if (backward || head) {
        w->labels = ggml_new_tensor_2d(c, GGML_TYPE_F32, head ? (int64_t) head->ids.size() : m->n_vocab, n);
    }
    const int64_t conv_ch = flash_lm_conv_channels(m), S = m->d_inner / m->dt_rank;
    for (int i = 0; i < L; i++) {
        FlashLayerPrefix p;
        if (m->layers[w->order[i]].recurrent) {
            p.conv = ggml_new_tensor_2d(c, GGML_TYPE_F32, conv_ch, m->d_conv - 1);
            p.ssm  = ggml_new_tensor_3d(c, GGML_TYPE_F32, S, S, m->dt_rank);
        } else if (prefix > 0) {
            p.k = ggml_new_tensor_3d(c, GGML_TYPE_F32, m->head_dim, prefix, m->n_head_kv);
            p.v = ggml_new_tensor_3d(c, GGML_TYPE_F32, m->head_dim, prefix, m->n_head_kv);
        }
        w->pre.push_back(p);
    }
    w->buf = ggml_backend_alloc_ctx_tensors(c, backend);
    if (!w->buf) {
        fprintf(stderr, "[Flash-Train] cannot allocate a %d-token window after %d prefix tokens\n", n, prefix);
        flash_train_window_free(w);
        return false;
    }
    ggml_backend_buffer_clear(w->buf, 0);  // cold start: zero conv and delta state

    std::vector<int32_t> pos((size_t) 4 * n, 0);
    std::vector<float>   mask((size_t) (prefix + n) * n);
    for (int t = 0; t < n; t++) {
        pos[t] = pos[n + t] = pos[2 * n + t] = prefix + t;
        for (int j = 0; j < prefix + n; j++) {
            mask[(size_t) t * (prefix + n) + j] = j <= prefix + t ? 0.0f : -INFINITY;
        }
    }
    ggml_backend_tensor_set(w->in.pos, pos.data(), 0, ggml_nbytes(w->in.pos));
    ggml_backend_tensor_set(w->in.mask, mask.data(), 0, ggml_nbytes(w->in.mask));
    return true;
}

// tokens: n window ids; targets: n next-token ids (backward only). Every token must be a row
// of the vocabulary and every target a scored head row: the embedding lookup and the label
// rows index with them unchecked.
// soft_ids / soft_p (with targets): k vocabulary ids and their weights per target, row-major
// [n, k]. The label row is the weights over their sum, so a row need not sum to 1; ids with
// weight 0 are ignored. Without them the label row is one-hot on the target. A one-hot soft
// row (weight 1 on the target) writes the same label bits as the hard path.
static bool flash_train_window_set(FlashTrainWindow * w, const FlashLM * m, const int32_t * tokens,
                                   const int32_t * targets, const int32_t * soft_ids = nullptr,
                                   const float * soft_p = nullptr, int k = 0) {
    FlashProfScope ps("tokens + label upload");
    auto row = [&](int id) { return id < 0 || id >= m->n_vocab ? -1 : w->head ? w->head->row[id] : id; };
    for (int t = 0; t < w->n; t++) {
        if (tokens[t] < 0 || tokens[t] >= m->n_vocab || (targets && row(targets[t]) < 0)) {
            fprintf(stderr, "[Flash-Train] token %d of the window is outside the vocabulary or the scored rows\n", t);
            return false;
        }
    }
    ggml_backend_tensor_set(w->tok, tokens, 0, ggml_nbytes(w->tok));
    if (targets && w->labels) {
        const size_t       rows = (size_t) w->labels->ne[0];
        std::vector<float> lab(rows * w->n, 0.0f);
        for (int t = 0; t < w->n; t++) {
            float * dst = lab.data() + (size_t) t * rows;
            if (!soft_ids) {
                dst[row(targets[t])] = 1.0f;
                continue;
            }
            const int32_t * id  = soft_ids + (size_t) t * k;
            const float *   p   = soft_p + (size_t) t * k;
            float           sum = 0.0f;
            for (int j = 0; j < k; j++) {
                if (!(p[j] >= 0.0f) || !std::isfinite(p[j]) || (p[j] > 0.0f && row(id[j]) < 0)) {
                    fprintf(stderr, "[Flash-Train] soft label %d of row %d: weight %g on id %d is invalid\n", j, t, p[j], id[j]);
                    return false;
                }
                sum += p[j];
            }
            if (!(sum > 0.0f)) {
                fprintf(stderr, "[Flash-Train] soft label row %d has no weight\n", t);
                return false;
            }
            for (int j = 0; j < k; j++) {
                if (p[j] > 0.0f) {
                    dst[row(id[j])] += p[j] / sum;
                }
            }
        }
        ggml_backend_tensor_set(w->labels, lab.data(), 0, ggml_nbytes(w->labels));
    }
    return true;
}

// ---------------------------------------------------------------------------------------
// Graph execution: one graph per block on one backend, sharing an allocator.

struct FlashTrainExec {
    ggml_backend_t backend = nullptr;
    ggml_gallocr_t galloc  = nullptr;
    bool           dry     = false;  // build and check support only (the init probe)
    std::string    error;
};

static void flash_train_exec_free(FlashTrainExec * x) {
    if (x->galloc) {
        ggml_gallocr_free(x->galloc);
    }
    x->galloc = nullptr;
}

struct FlashTrainCtx {
    ggml_context * ctx = nullptr;
    FlashTrainCtx() {
        ggml_init_params ip = { (size_t) FLASH_TRAIN_NODES * ggml_tensor_overhead() * 3 +
                                    ggml_graph_overhead_custom(FLASH_TRAIN_NODES, true),
                                nullptr, true };
        ctx                 = ggml_init(ip);
    }
    ~FlashTrainCtx() { ggml_free(ctx); }
};

// Every node must run on this backend; there is no scheduler to fall back to the CPU.
static bool flash_train_supported(FlashTrainExec * x, ggml_cgraph * gf, const char * what) {
    std::string bad;
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
        ggml_tensor * t = ggml_graph_node(gf, i);
        if (ggml_backend_supports_op(x->backend, t)) {
            continue;
        }
        std::string one = std::string(ggml_op_desc(t)) + " -> " + ggml_type_name(t->type);
        for (int s = 0; s < GGML_MAX_SRC && t->src[s]; s++) {
            one += std::string(s ? ", " : " from ") + ggml_type_name(t->src[s]->type) +
                   (ggml_is_contiguous(t->src[s]) ? "" : " (strided)");
        }
        if (bad.find(one) == std::string::npos) {
            bad += (bad.empty() ? "" : "; ") + one;
        }
    }
    if (!bad.empty()) {
        x->error = std::string(what) + ": " + ggml_backend_name(x->backend) + " cannot run " + bad;
        return false;
    }
    return true;
}

// what: the label errors and the step profile use.
static bool flash_train_compute(FlashTrainExec * x, ggml_cgraph * gf, bool backward, const char * what) {
    {
        FlashProfScope ps("graph check + alloc");
        if (!flash_train_supported(x, gf, what)) {
            return false;
        }
        if (x->dry) {
            return true;
        }
        if (!x->galloc) {
            x->galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(x->backend));
        }
        if (!ggml_gallocr_alloc_graph(x->galloc, gf)) {
            x->error = std::string(what) + ": graph allocation failed";
            return false;
        }
        if (backward) {
            ggml_graph_reset(gf);  // loss gradient 1, accumulators 0
        }
    }
    FlashProfScope ps(what);  // ggml_backend_graph_compute synchronises before it returns
    if (ggml_backend_graph_compute(x->backend, gf) != GGML_STATUS_SUCCESS) {
        x->error = std::string(what) + ": compute failed";
        return false;
    }
    return true;
}

// --stats-every: the global L2 norms of the gradient sums and of the adapter factors, in one
// graph. Reads only; the step's tensors are left as they were.
static bool flash_train_norms(FlashTrainExec * x, const std::vector<ggml_tensor *> & params,
                              const std::vector<ggml_tensor *> & grads, float * grad_norm, float * adapter_norm) {
    FlashTrainCtx c;
    ggml_cgraph * gf  = ggml_new_graph_custom(c.ctx, FLASH_TRAIN_NODES, false);
    auto          sum = [&](const std::vector<ggml_tensor *> & ts) {
        ggml_tensor * s = nullptr;
        for (ggml_tensor * t : ts) {
            ggml_tensor * one = ggml_sum(c.ctx, ggml_sqr(c.ctx, t));
            s                 = s ? ggml_add(c.ctx, s, one) : one;
        }
        ggml_set_output(s);
        ggml_build_forward_expand(gf, s);
        return s;
    };
    ggml_tensor * g = sum(grads), *p = sum(params);
    if (!flash_train_compute(x, gf, false, "stats norms")) {
        return false;
    }
    float gv = 0, pv = 0;
    ggml_backend_tensor_get(g, &gv, 0, sizeof(float));
    ggml_backend_tensor_get(p, &pv, 0, sizeof(float));
    *grad_norm    = sqrtf(gv);
    *adapter_norm = sqrtf(pv);
    return true;
}

// Add every factor gradient of n sites into its sum, through sink(param, sum, add).
template <typename Sink>
static bool flash_train_sink_sites(const FlashLoraPair * w, const FlashLoraPair * g, int n, Sink & sink) {
    std::vector<FlashSiteParam> ps, gs;
    for (int s = 0; s < n; s++) {
        ps.clear(), gs.clear();
        flash_site_params(w[s], &ps);
        flash_site_params(g[s], &gs);
        for (size_t i = 0; i < ps.size(); i++) {
            if (!sink(ps[i].t, gs[i].t, true)) {
                return false;
            }
        }
    }
    return true;
}

// DoRA's detached norm, nrm = ||W + s BA||_row per site (flash-adapter-sites.h). A and B move
// only at the optimiser step, so the trainers refresh it after every step, after init and after
// a resume, and the next forward is exact. strict: the DiT trainer's F32 matmuls.
static bool flash_train_dora_refresh(FlashTrainExec * x, const std::vector<FlashTrainSite> & sites, float s,
                                     bool strict = false) {
    FlashProfScope ps("DoRA norm refresh");
    FlashTrainCtx  c;
    ggml_cgraph *  gf = ggml_new_graph_custom(c.ctx, FLASH_TRAIN_NODES, false);
    int            n  = 0;
    for (const FlashTrainSite & t : sites) {
        if (t.p->m) {
            ggml_build_forward_expand(gf, ggml_cpy(c.ctx, flash_dora_norm_expanded(c.ctx, t.w, *t.p, s), t.p->nrm));
            n++;
        }
    }
    for (int i = 0; strict && i < ggml_graph_n_nodes(gf); i++) {
        if (ggml_graph_node(gf, i)->op == GGML_OP_MUL_MAT) {
            ggml_mul_mat_set_hint(ggml_graph_node(gf, i), GGML_HINT_STRICT_F32);
        }
    }
    return n == 0 || flash_train_compute(x, gf, false, "DoRA norm refresh");
}

// DoRA init: ||W||_row^2 once per site (one [in, out] F32 copy of W per graph), then the norm,
// and m starts at it. B is zero, so m / nrm is exactly 1 and the first forward is the LoRA one.
// Before any forward, and before a resume restores m.
static bool flash_train_dora_init(FlashTrainExec * x, const std::vector<FlashTrainSite> & sites, float s,
                                  bool strict = false) {
    for (const FlashTrainSite & t : sites) {
        if (!t.p->m) {
            continue;
        }
        FlashTrainCtx c;
        ggml_cgraph * gf = ggml_new_graph_custom(c.ctx, 64, false);
        ggml_tensor * sq = ggml_sum_rows(c.ctx, ggml_sqr(c.ctx, ggml_cast(c.ctx, t.w, GGML_TYPE_F32)));  // [1, out]
        ggml_build_forward_expand(gf, ggml_cpy(c.ctx, sq, t.p->w0sq));
        if (!flash_train_compute(x, gf, false, "DoRA init")) {
            return false;
        }
    }
    if (!flash_train_dora_refresh(x, sites, s, strict)) {
        return false;
    }
    for (const FlashTrainSite & t : sites) {
        if (t.p->m && !x->dry) {
            ggml_backend_tensor_copy(t.p->nrm, t.p->m);
        }
    }
    return true;
}

// Mark a checkpoint as a parameter for one backward graph only.
struct FlashParamGuard {
    ggml_tensor * t;
    int32_t       flags;
    explicit FlashParamGuard(ggml_tensor * p) : t(p), flags(p ? p->flags : 0) {
        if (t) {
            ggml_set_param(t);
        }
    }
    ~FlashParamGuard() {
        if (t) {
            t->flags = flags;
        }
    }
};

static bool flash_train_is_visit_start(const FlashLM * m, int il) {
    const int core_end = m->loop_start + m->loop_length * m->loop_depth;
    return il >= m->loop_start && il < core_end && (il - m->loop_start) % m->loop_length == 0;
}

// Logical layer i's block on input x: injection at a visit start, then the layer.
static ggml_tensor * flash_train_block(const FlashLM * m, const FlashTrainAdapter * a, const FlashTrainWindow * w,
                                       ggml_context * ctx, int i, ggml_tensor * x, FlashLayerCapture * cap) {
    const int il = w->order[i];
    if (flash_train_is_visit_start(m, il)) {
        x = flash_lt_inject(m, ctx, il == m->loop_start ? flash_lt_initial(m, ctx, w->in) : x, w->write);
    }
    return flash_lt_layer(m, ctx, il, a->w[flash_train_owner(m, il)], a->scale, x, w->in, w->pre[i], cap);
}

// Forward over the window. capture: the window that follows this one (its prefix canvases
// take this pass's state), or null. Its prefix length must equal this window's
// prefix + n, and this window must have started from the same earlier state.
static bool flash_train_forward(FlashTrainExec * x, const FlashLM * m, const FlashTrainAdapter * a,
                                FlashTrainWindow * w, FlashTrainWindow * capture) {
    const int L = (int) w->order.size();
    if (capture && (capture->prefix != w->prefix + w->n || capture->order != w->order)) {
        x->error = "capture window does not follow this one";
        return false;
    }
    {
        FlashTrainCtx c;
        ggml_cgraph * gf = ggml_new_graph_custom(c.ctx, 64, false);
        ggml_build_forward_expand(gf, ggml_cpy(c.ctx, ggml_get_rows(c.ctx, m->tok_embd, w->tok), flash_train_h(w, 0)));
        if (!flash_train_compute(x, gf, false, "embedding")) {
            return false;
        }
    }
    for (int i = 0; i < L; i++) {
        const int il = w->order[i];
        if (il == m->loop_start) {
            FlashTrainCtx c;
            ggml_cgraph * gf = ggml_new_graph_custom(c.ctx, 64, false);
            ggml_build_forward_expand(gf, ggml_cpy(c.ctx, flash_lt_write(m, c.ctx, flash_train_h(w, i)), w->write));
            if (!flash_train_compute(x, gf, false, "loop write")) {
                return false;
            }
        }
        FlashTrainCtx     c;
        ggml_cgraph *     gf = ggml_new_graph_custom(c.ctx, FLASH_TRAIN_NODES, false);
        FlashLayerCapture cap;
        ggml_tensor *     out = flash_train_block(m, a, w, c.ctx, i, flash_train_h(w, i), capture ? &cap : nullptr);
        ggml_build_forward_expand(gf, ggml_cpy(c.ctx, out, flash_train_h(w, i + 1)));
        if (capture) {
            const FlashLayerPrefix & dst = capture->pre[i];
            if (cap.conv) {
                ggml_build_forward_expand(gf, ggml_cpy(c.ctx, cap.conv, dst.conv));
                ggml_build_forward_expand(gf, ggml_cpy(c.ctx, cap.ssm, dst.ssm));
            } else {
                // this window's K/V after the earlier prefix: [D, prefix + n, Hkv]
                ggml_tensor * k = cap.k, *v = cap.v;
                if (w->prefix > 0) {
                    k = ggml_concat(c.ctx, w->pre[i].k, k, 1);
                    v = ggml_concat(c.ctx, w->pre[i].v, v, 1);
                }
                ggml_build_forward_expand(gf, ggml_cpy(c.ctx, k, dst.k));
                ggml_build_forward_expand(gf, ggml_cpy(c.ctx, v, dst.v));
            }
        }
        // the profile's buckets: detached prefix or trained window, delta or attention layer
        const bool  delta = m->layers[il].recurrent;
        const char * what = w->keep ? (delta ? "window delta forward" : "window attention forward") :
                                      (delta ? "prefix delta forward" : "prefix attention forward");
        if (!flash_train_compute(x, gf, false, what)) {
            return false;
        }
    }
    return true;
}

// Backward after flash_train_forward on the same window (keep = true). Adds the LoRA
// gradients into a->grad and returns the mean cross-entropy loss in *loss.
static bool flash_train_backward(FlashTrainExec * x, const FlashLM * m, FlashTrainAdapter * a, FlashTrainWindow * w,
                                 float * loss) {
    const int         L = (int) w->order.size();
    FlashSiteBackward sb;
    if (!w->keep || !w->labels) {
        x->error = "backward needs a window with checkpoints and labels";
        return false;
    }
    int cur = 0;  // w->grad[cur] holds the gradient on the current layer's output
    if (!x->dry) {
        ggml_backend_tensor_memset(w->dwrite, 0, 0, ggml_nbytes(w->dwrite));
    }
    {
        FlashTrainCtx   c;
        FlashParamGuard pg(w->h[L]);
        ggml_tensor *   l  = flash_lt_head_loss(m, c.ctx, w->h[L], w->labels, w->head ? w->head->w : nullptr);
        ggml_cgraph *   gf = ggml_new_graph_custom(c.ctx, FLASH_TRAIN_NODES, true);
        ggml_set_loss(l);
        ggml_set_output(l);
        ggml_build_forward_expand(gf, l);
        ggml_build_backward_expand(c.ctx, gf, nullptr);
        ggml_build_forward_expand(gf, ggml_cpy(c.ctx, ggml_graph_get_grad(gf, w->h[L]), w->grad[cur]));
        if (!flash_train_compute(x, gf, true, "head backward")) {
            return false;
        }
        if (loss && !x->dry) {
            ggml_backend_tensor_get(l, loss, 0, sizeof(float));
        }
    }
    for (int i = L - 1; i >= 0; i--) {
        const int  il      = w->order[i];
        const int  own     = flash_train_owner(m, il);
        const bool start   = flash_train_is_visit_start(m, il);
        const bool first   = il == m->loop_start;  // input replaced by the table
        const bool want_dx = i > 0 && !first;
        {
            FlashTrainCtx   c;
            FlashParamGuard px(want_dx ? w->h[i] : nullptr);
            FlashParamGuard pw(start ? w->write : nullptr);
            ggml_tensor *   out = flash_train_block(m, a, w, c.ctx, i, w->h[i], nullptr);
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
            bool ok = flash_train_sink_sites(a->w[own].f, a->grad[own].f, FLASH_LORA_SLOTS, sink);
            if (start) {
                ok = ok && sink(w->write, w->dwrite, true);
            }
            if (want_dx) {
                ok = ok && sink(w->h[i], w->grad[cur ^ 1], false);
            }
            if (!ok) {
                x->error = "layer backward: a parameter has no gradient";
                return false;
            }
            if (!flash_train_compute(x, gf, true,
                                     m->layers[il].recurrent ? "delta layer backward" : "attention layer backward")) {
                return false;
            }
        }
        if (first) {
            // the prelude's output reaches the loss only through the write
            FlashTrainCtx   c;
            FlashParamGuard px(w->h[i]);
            ggml_tensor *   l  = ggml_sum(c.ctx, ggml_mul(c.ctx, flash_lt_write(m, c.ctx, w->h[i]), w->dwrite));
            ggml_cgraph *   gf = ggml_new_graph_custom(c.ctx, 1024, true);
            ggml_set_loss(l);
            ggml_build_forward_expand(gf, l);
            ggml_build_backward_expand(c.ctx, gf, nullptr);
            ggml_build_forward_expand(gf, ggml_cpy(c.ctx, ggml_graph_get_grad(gf, w->h[i]), w->grad[cur ^ 1]));
            if (!flash_train_compute(x, gf, true, "loop write backward")) {
                return false;
            }
        }
        cur ^= 1;
    }
    return true;
}

// Mean cross-entropy of a window after flash_train_forward, against the labels
// flash_train_window_set wrote; no gradients. The window needs labels (backward, or a head).
static bool flash_train_window_loss(FlashTrainExec * x, const FlashLM * m, const FlashTrainWindow * w, float * loss) {
    if (!w->labels) {
        x->error = "window loss needs labels";
        return false;
    }
    FlashTrainCtx c;
    ggml_tensor * l  = flash_lt_head_loss(m, c.ctx, flash_train_h(w, (int) w->order.size()), w->labels,
                                          w->head ? w->head->w : nullptr);
    ggml_cgraph * gf = ggml_new_graph_custom(c.ctx, 64, false);
    ggml_set_output(l);
    ggml_build_forward_expand(gf, l);
    if (!flash_train_compute(x, gf, false, "window loss")) {
        return false;
    }
    if (!x->dry) {
        ggml_backend_tensor_get(l, loss, 0, sizeof(float));
    }
    return true;
}

// Build every graph a step uses on a tiny window and check the backend runs all of it.
// GGML_BACKWARD_MM=1 makes activation gradients of frozen F16/BF16 weights a mul_mat
// (OUT_PROD, the default, has no F16 kernel on CUDA); set before the first backward build.
static bool flash_train_probe(const FlashLM * m, FlashTrainAdapter * a, ggml_backend_t backend, std::string * error) {
#ifdef _WIN32
    _putenv_s("GGML_BACKWARD_MM", "1");
#else
    setenv("GGML_BACKWARD_MM", "1", 1);
#endif
    FlashTrainWindow pre, win;
    FlashTrainExec   x;
    x.backend = backend;
    x.dry     = true;
    // the dry run builds but never computes, so the windows need no real data
    bool ok = flash_train_window_init(&pre, m, backend, 4, 4, false, false) &&
              flash_train_window_init(&win, m, backend, 4, 8, true, true) &&
              flash_train_forward(&x, m, a, &pre, &win) && flash_train_forward(&x, m, a, &win, nullptr) &&
              flash_train_backward(&x, m, a, &win, nullptr);
    if (!ok && error) {
        *error = x.error.empty() ? "cannot allocate the probe windows" : x.error;
    }
    flash_train_window_free(&pre);
    flash_train_window_free(&win);
    return ok;
}
