#pragma once
// One adapted Flash matrix (an LM GGUF tensor or a DiT backbone matrix): LoRA, DoRA or LoKr.
// Shared by inference (lm.h, dit.h) and the trainers (flash-lm-train-graph.h and what builds on it).
//
//   LoRA  y = W x + s B (A x)                           A ggml [in, r], B [r, out], s = alpha / rank
//   DoRA  y = (W x + s B (A x)) * m / ||W + s B A||_row  m [out], trained; the norm is detached
//   LoKr  y = W x + kron(w1, w2) x * scale              lokr-apply.h; scale per site (lokr.scale)
//
// Adapter file keys, per site, beside the file's lora.scale (alpha / rank; 1 for LoKr files):
//   <site>.lora_a (r, in), <site>.lora_b (out, r)                      LoRA and DoRA
//   <site>.lora_magnitude_vector (out)                                  DoRA
//   <site>.lokr_w1 (out_l, in_m), <site>.lokr_w2 (out_k, in_n), or
//   <site>.lokr_w2_a (out_k, dim) and <site>.lokr_w2_b (dim, in_n),
//   <site>.lokr_scale (1)                                               LoKr
// all F32, torch order.
//
// Inference runs the adapter beside the weights (never merged). The dials scale the adapter's
// change to the layer output linearly, for every kind: at strength t (the dial product),
//   LoRA / LoKr  y = W x + t * delta
//   DoRA         y = W x + t * (DoRA(x) - W x) = W x * (1 + t (g - 1)) + t s g * B (A x),  g = m / nrm
// so t = 1 is the trained adapter and t = 0 the base model. g is computed once at load from the
// frozen W, A and B (flash_dora_factors), as minimax/mm3-lm-dora.h does.

#include "../backend.h"
#include "../dora-common.h"
#include "../lokr-apply.h"
#include "../lokr-common.h"
#include "../safetensors.h"
#include "flash-safetensors.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

enum FlashAdapterKind { FLASH_ADAPTER_LORA, FLASH_ADAPTER_LOKR, FLASH_ADAPTER_DORA };

static const char * flash_adapter_kind_name(int k) {
    return k == FLASH_ADAPTER_LOKR ? "lokr" : k == FLASH_ADAPTER_DORA ? "dora" : "lora";
}

// A zero row of W + s BA outputs 0 whatever m is (0 / 0 would be NaN); as YuE2's DoRA.
constexpr float kFlashDoraNormFloor = 1e-12f;

struct FlashLoraPair {
    ggml_tensor * a     = nullptr;  // [in, r]
    ggml_tensor * b     = nullptr;  // [r, out]
    float         scale = 0.0f;     // inference: this slot's strength now (base x dials); 0 skips the site
    LokrApplySite lokr;             // LoKr factors instead of a and b (lokr.w1 set); lokr.scale is the site's own
    ggml_tensor * m     = nullptr;  // DoRA magnitude [out] (training; inference keeps g instead)
    ggml_tensor * nrm   = nullptr;  // training: detached ||W + s BA||_row [out], refreshed after every update
    ggml_tensor * w0sq  = nullptr;  // training: ||W||_row^2 [out], once, for the expanded refresh
    ggml_tensor * g     = nullptr;  // inference: m / nrm [out]
};

static bool flash_pair_on(const FlashLoraPair & p) {
    return p.a || p.lokr.w1;
}

// ---------------------------------------------------------------------------------------
// Inference.

// y = W x for a site, plus its adapter at strength p.scale. base: the file's lora.scale (alpha /
// rank), which DoRA needs to split the strength into s and t. The LoRA branch is the single-pair
// graph lm.h and dit.h always built, node for node.
static ggml_tensor * flash_adapter_apply(ggml_context * ctx, const FlashLoraPair & p, float base, ggml_tensor * y,
                                         ggml_tensor * x) {
    if (!flash_pair_on(p) || p.scale == 0.0f) {
        return y;
    }
    if (p.lokr.w1) {
        LokrApplySite k = p.lokr;  // a LoKr file's lora.scale is 1, so p.scale is the dial product
        k.scale *= p.scale;
        return ggml_add(ctx, y, ggml_reshape(ctx, lokr_apply_delta(ctx, x, k), y));
    }
    ggml_tensor * d = ggml_mul_mat(ctx, p.b, ggml_mul_mat(ctx, p.a, x));
    if (!p.g) {
        return ggml_add(ctx, y, ggml_scale(ctx, d, p.scale));
    }
    const float t = p.scale / base;  // base > 0: the loaders refuse a DoRA file without it
    return ggml_add(ctx, ggml_mul(ctx, y, ggml_scale_bias(ctx, p.g, t, 1.0f - t)), ggml_scale(ctx, ggml_mul(ctx, d, p.g), p.scale));
}

// One site of an adapter file, as read: pointers into the mapped file, valid until st_close.
struct FlashSiteData {
    int           kind = FLASH_ADAPTER_LORA;
    int64_t       r    = 0;
    const float * a = nullptr, *b = nullptr, *m = nullptr;
    const float * w1 = nullptr, *w2 = nullptr, *w2_a = nullptr, *w2_b = nullptr;
    LokrApplySite k;  // dims, order and scale; no tensors
};

// 1: the site is in the file and fits W [in, out]; 0: absent; -1: present but malformed.
static int flash_site_read(const STFile & st, const std::string & base, int64_t in, int64_t out, FlashSiteData * d) {
    *d                  = {};
    const STEntry * ea  = st_find(st, (base + ".lora_a").c_str());
    const STEntry * ew1 = st_find(st, (base + ".lokr_w1").c_str());
    if (!ea && !ew1) {
        return 0;
    }
    if (ea) {
        // r comes from the file; flash_st_f32 rejects r <= 0 and any shape whose bytes do not
        // fit the file before multiplying, so a huge r cannot wrap the size checks
        d->r = ea->n_dims == 2 ? ea->shape[0] : 0;
        d->a = flash_st_f32(st, (base + ".lora_a").c_str(), { d->r, in });
        d->b = flash_st_f32(st, (base + ".lora_b").c_str(), { out, d->r });
        if (st_find(st, (base + ".lora_magnitude_vector").c_str())) {
            d->kind = FLASH_ADAPTER_DORA;
            d->m    = flash_st_f32(st, (base + ".lora_magnitude_vector").c_str(), { out });
            if (!d->m) {
                return -1;
            }
        }
        return d->a && d->b ? 1 : -1;
    }
    d->kind            = FLASH_ADAPTER_LOKR;
    LokrApplySite & k  = d->k;
    const STEntry * e2 = st_find(st, (base + ".lokr_w2").c_str());
    const STEntry * ea2 = st_find(st, (base + ".lokr_w2_a").c_str());
    const STEntry * eb2 = st_find(st, (base + ".lokr_w2_b").c_str());
    const float *   sc  = flash_st_f32(st, (base + ".lokr_scale").c_str(), { 1 });
    if (ew1->n_dims != 2 || !sc || !std::isfinite(*sc) || (!e2 && !(ea2 && eb2))) {
        return -1;
    }
    k.out_l = ew1->shape[0], k.in_m = ew1->shape[1];
    k.mono  = e2 != nullptr;
    if (k.mono) {
        if (e2->n_dims != 2) {
            return -1;
        }
        k.out_k = e2->shape[0], k.in_n = e2->shape[1];
    } else {
        if (ea2->n_dims != 2 || eb2->n_dims != 2) {
            return -1;
        }
        k.out_k = ea2->shape[0], k.dim = ea2->shape[1], k.in_n = eb2->shape[1];
    }
    // every factor positive before the products (flash_st_f32 re-checks them against the bytes)
    if (k.out_l <= 0 || k.in_m <= 0 || k.out_k <= 0 || k.in_n <= 0 || (!k.mono && k.dim <= 0) ||
        k.out_l > out || k.out_k > out || k.in_m > in || k.in_n > in || k.out_l * k.out_k != out || k.in_m * k.in_n != in) {
        return -1;
    }
    d->w1 = flash_st_f32(st, (base + ".lokr_w1").c_str(), { k.out_l, k.in_m });
    if (k.mono) {
        d->w2 = flash_st_f32(st, (base + ".lokr_w2").c_str(), { k.out_k, k.in_n });
    } else {
        d->w2_a = flash_st_f32(st, (base + ".lokr_w2_a").c_str(), { k.out_k, k.dim });
        d->w2_b = flash_st_f32(st, (base + ".lokr_w2_b").c_str(), { k.dim, k.in_n });
    }
    k.scale = *sc;
    k.order = lokr_pick_order(k.mono, k.in_m, k.in_n, k.out_l, k.out_k, k.dim);
    return d->w1 && (k.mono ? d->w2 != nullptr : d->w2_a && d->w2_b) ? 1 : -1;
}

// The site's tensors in ctx (no_alloc), shaped from d. DoRA gets g, filled by flash_dora_factors.
static void flash_site_alloc(ggml_context * ctx, const FlashSiteData & d, int64_t in, int64_t out, FlashLoraPair * p) {
    if (d.kind == FLASH_ADAPTER_LOKR) {
        p->lokr    = d.k;
        p->lokr.w1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d.k.in_m, d.k.out_l);
        if (d.k.mono) {
            p->lokr.w2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d.k.in_n, d.k.out_k);
        } else {
            p->lokr.w2_a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d.k.dim, d.k.out_k);
            p->lokr.w2_b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d.k.in_n, d.k.dim);
        }
        return;
    }
    p->a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, in, d.r);
    p->b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d.r, out);
    if (d.kind == FLASH_ADAPTER_DORA) {
        p->g = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out);
    }
}

static void flash_site_upload(const FlashSiteData & d, const FlashLoraPair & p) {
    auto put = [](ggml_tensor * t, const float * v) {
        if (t) {
            ggml_backend_tensor_set(t, v, 0, ggml_nbytes(t));
        }
    };
    put(p.a, d.a);
    put(p.b, d.b);
    put(p.lokr.w1, d.w1);
    put(p.lokr.w2, d.w2);
    put(p.lokr.w2_a, d.w2_a);
    put(p.lokr.w2_b, d.w2_b);
}

// g = m / max(||W + s B A||_row, floor) for every DoRA site, with m from the file (host). W, A
// and B are frozen at inference, so one pass is exact for every token. One small graph per site:
// the [in, out] F32 copy of W is the whole cost (as minimax/mm3-lm-dora.h).
struct FlashDoraJob {
    ggml_tensor *  w;
    FlashLoraPair * p;
    const float *  m;
};

static bool flash_dora_factors(const std::vector<FlashDoraJob> & jobs, float s, const char * label) {
    if (jobs.empty()) {
        return true;
    }
    BackendPair          bp    = backend_init(label);
    ggml_backend_sched_t sched = backend_sched_new(bp, 64);
    bool                 ok    = true;
    std::vector<float>   nrm, g;
    for (const FlashDoraJob & j : jobs) {
        const size_t         need = ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(64, false);
        std::vector<uint8_t> mem(need);
        ggml_init_params     ip  = { need, mem.data(), true };
        ggml_context *       ctx = ggml_init(ip);
        ggml_tensor *        n   = dora_col_norm(ctx, ggml_cast(ctx, j.w, GGML_TYPE_F32), j.p->a, j.p->b, s);  // [1, out]
        ggml_set_output(n);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 64, false);
        ggml_build_forward_expand(gf, n);
        ggml_backend_sched_reset(sched);
        ok = ggml_backend_sched_alloc_graph(sched, gf) && ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS;
        if (ok) {
            nrm.resize((size_t) ggml_nelements(n));
            g.resize(nrm.size());
            ggml_backend_tensor_get(n, nrm.data(), 0, nrm.size() * sizeof(float));
            for (size_t i = 0; i < g.size(); i++) {
                g[i] = j.m[i] / std::max(nrm[i], kFlashDoraNormFloor);
            }
            ggml_backend_tensor_set(j.p->g, g.data(), 0, g.size() * sizeof(float));
        }
        ggml_free(ctx);
        if (!ok) {
            fprintf(stderr, "[%s] DoRA norm pass failed (out of memory?)\n", label);
            break;
        }
    }
    ggml_backend_sched_free(sched);
    backend_release(bp.backend, bp.cpu_backend);
    return ok;
}

// ---------------------------------------------------------------------------------------
// Training: a site's trainable factors, in the one order every walker uses (slot lists,
// gradient sums, the optimiser, the state file, the adapter file). zero_init marks the factor
// that starts at zero, so the delta is 0 at step 0; DoRA's m starts at the norm instead.

struct FlashSiteParam {
    ggml_tensor * t;
    const char *  suffix;
    bool          zero_init;
};

static void flash_site_params(const FlashLoraPair & p, std::vector<FlashSiteParam> * out) {
    if (p.lokr.w1) {
        // As train/dit-adapter-lokr.h: w1 and w2_a kaiming, w2 and w2_b zero.
        out->push_back({ p.lokr.w1, ".lokr_w1", false });
        if (p.lokr.mono) {
            out->push_back({ p.lokr.w2, ".lokr_w2", true });
        } else {
            out->push_back({ p.lokr.w2_a, ".lokr_w2_a", false });
            out->push_back({ p.lokr.w2_b, ".lokr_w2_b", true });
        }
        return;
    }
    if (p.a) {
        out->push_back({ p.a, ".lora_a", false });
        out->push_back({ p.b, ".lora_b", true });
    }
    // after A and B, so a DoRA run draws A's initial values as a LoRA run does
    if (p.m) {
        out->push_back({ p.m, ".lora_magnitude_vector", false });
    }
}

// The tensors of one trainable site and its gradient sum, in ctx (no_alloc). in, out: W's shape.
// rank is the LoRA rank or the LoKr dim; alpha gives the scale (alpha / rank, or alpha / dim with
// LyCORIS's rule that a monolithic w2 trains at scale 1).
static void flash_site_new(ggml_context * ctx, const std::string & name, int kind, int64_t in, int64_t out, int rank,
                           float alpha, int lokr_factor, FlashLoraPair * p, FlashLoraPair * g) {
    auto t2 = [&](ggml_tensor ** pt, ggml_tensor ** gt, int64_t n0, int64_t n1, const char * suffix) {
        *pt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n0, n1);
        *gt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n0, n1);
        ggml_set_name(*pt, (name + suffix).c_str());
        ggml_set_name(*gt, (name + suffix + ".grad").c_str());
        ggml_set_param(*pt);
    };
    if (kind == FLASH_ADAPTER_LOKR) {
        LokrApplySite & k = p->lokr;
        lokr_factorization(out, lokr_factor, &k.out_l, &k.out_k);
        lokr_factorization(in, lokr_factor, &k.in_m, &k.in_n);
        k.dim   = rank;
        k.mono  = lokr_w2_mono(rank, k.out_k, k.in_n);
        k.scale = k.mono ? 1.0f : alpha / (float) rank;
        k.order = lokr_pick_order(k.mono, k.in_m, k.in_n, k.out_l, k.out_k, k.dim);
        g->lokr = k;
        t2(&k.w1, &g->lokr.w1, k.in_m, k.out_l, ".lokr_w1");
        if (k.mono) {
            t2(&k.w2, &g->lokr.w2, k.in_n, k.out_k, ".lokr_w2");
        } else {
            t2(&k.w2_a, &g->lokr.w2_a, k.dim, k.out_k, ".lokr_w2_a");
            t2(&k.w2_b, &g->lokr.w2_b, k.in_n, k.dim, ".lokr_w2_b");
        }
        return;
    }
    t2(&p->a, &g->a, in, rank, ".lora_a");
    t2(&p->b, &g->b, rank, out, ".lora_b");
    if (kind == FLASH_ADAPTER_DORA) {
        p->m    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out);
        g->m    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out);
        p->nrm  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out);
        p->w0sq = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out);
        ggml_set_name(p->m, (name + ".lora_magnitude_vector").c_str());
        ggml_set_name(g->m, (name + ".lora_magnitude_vector.grad").c_str());
        ggml_set_name(p->nrm, (name + ".dora_nrm").c_str());
        ggml_set_name(p->w0sq, (name + ".dora_w0sq").c_str());
        ggml_set_param(p->m);
    }
}

// Torch-order shape of a site's factor as the adapter file stores it, by its role: DoRA's m is a
// vector, every other factor a matrix, also when one side is 1 (a rank-1 A, a dim-1 w2_b, a 1 x 1
// w1), which ggml_n_dims would call a vector and the loaders would then refuse.
static std::vector<int64_t> flash_site_shape(const FlashLoraPair & p, const ggml_tensor * t) {
    return t == p.m ? std::vector<int64_t>{ t->ne[0] } : std::vector<int64_t>{ t->ne[1], t->ne[0] };
}

// True while a trainer builds a graph it will differentiate (FlashSiteBackward). It only picks
// how DoRA's rescale is built; both forms compute the same bits.
static bool & flash_site_backward() {
    static bool on = false;
    return on;
}

struct FlashSiteBackward {
    bool was;
    FlashSiteBackward() : was(flash_site_backward()) { flash_site_backward() = true; }
    ~FlashSiteBackward() { flash_site_backward() = was; }
};

// Training forward of a site's adapter on y = W x. LoRA is the graph the trainers always built.
// DoRA multiplies by m / nrm. In a graph that is differentiated, as a K = 1 GEMM against ones, so
// the backward sums m's gradient over the tokens in OUT_PROD; a broadcast mul would sum it in
// REPEAT_BACK, whose CUDA kernel walks the tokens serially per row (YuE2's dora_rescale, measured
// there). The ones come from the constant nrm and take no gradient. A forward-only graph (the
// detached prefix) takes the broadcast mul: the GEMM is f * 1 with K = 1, so the bits match (adapter
// and state files byte-identical), and an LM step on the 5090 went from 812 to 786 ms.
static ggml_tensor * flash_site_train(ggml_context * ctx, const FlashLoraPair & p, float scale, ggml_tensor * y,
                                      ggml_tensor * x) {
    if (p.lokr.w1) {
        return ggml_add(ctx, y, ggml_reshape(ctx, lokr_apply_delta(ctx, x, p.lokr), y));
    }
    if (!p.a) {
        return y;
    }
    y = ggml_add(ctx, y, ggml_scale(ctx, ggml_mul_mat(ctx, p.b, ggml_mul_mat(ctx, p.a, x)), scale));
    if (!p.m) {
        return y;
    }
    if (!flash_site_backward()) {
        return ggml_mul(ctx, y, ggml_div(ctx, p.m, p.nrm));
    }
    const int64_t out   = y->ne[0], S = ggml_nelements(y) / out;
    ggml_tensor * f     = ggml_reshape_2d(ctx, ggml_div(ctx, p.m, p.nrm), 1, out);
    ggml_tensor * ones  = ggml_repeat(ctx, ggml_scale_bias(ctx, ggml_view_1d(ctx, p.nrm, 1, 0), 0.0f, 1.0f),
                                      ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, S));
    ggml_tensor * rows  = ggml_mul_mat(ctx, f, ones);  // [out, S]
    ggml_prec_set_acc(rows, GGML_PREC_F32);
    return ggml_mul(ctx, y, ggml_reshape(ctx, rows, y));
}

// The DoRA norm of one site from rank-r products (YuE2's dora_norm_expanded):
//   ||W + s BA||^2 = ||W||^2 + 2 s <W, BA> + s^2 ||BA||^2   per output row,
// with <W, BA>_o = sum_r B[o, r] (W A^T)[o, r] and ||BA||_o^2 = B_o (A A^T) B_o^T. One forward
// GEMM of rank r per site, never the [in, out] product. Returns [1, out].
static ggml_tensor * flash_dora_norm_expanded(ggml_context * ctx, ggml_tensor * w, const FlashLoraPair & p, float s) {
    const int64_t out   = p.b->ne[1];
    ggml_tensor * pa    = ggml_mul_mat(ctx, w, p.a);  // [out, r] = W A^T
    ggml_tensor * cross = ggml_sum_rows(ctx, ggml_mul(ctx, p.b, ggml_cont(ctx, ggml_transpose(ctx, pa))));
    ggml_tensor * gram  = ggml_mul_mat(ctx, p.a, p.a);  // [r, r] = A A^T
    ggml_prec_set_acc(gram, GGML_PREC_F32);
    ggml_tensor * gb = ggml_mul_mat(ctx, gram, p.b);  // [r, out]
    ggml_prec_set_acc(gb, GGML_PREC_F32);
    ggml_tensor * ba = ggml_sum_rows(ctx, ggml_mul(ctx, p.b, gb));
    ggml_tensor * sq = ggml_add(ctx, ggml_add(ctx, ggml_reshape_2d(ctx, p.w0sq, 1, out), ggml_scale(ctx, cross, 2.0f * s)),
                                ggml_scale(ctx, ba, s * s));
    return ggml_sqrt(ctx, ggml_clamp(ctx, sq, kFlashDoraNormFloor * kFlashDoraNormFloor, FLT_MAX));
}
