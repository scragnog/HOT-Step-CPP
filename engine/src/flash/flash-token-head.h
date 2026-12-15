#pragma once
// flash/flash-token-head.h — the Flash token head: MERT features -> ACE Music Flash music tokens
// (25 fps, 0..32767). HOT-Step file; its reference is tools/flash-head/train_head.py.
//
// Same Tok module as the YuE2 tokenizer head (1024 -> 512, 512 learned positions, 8 pre-norm
// layers, LayerNorm, 512 -> 32768), so the weights and the graph are yue2-tok-head.h's. Three
// differences, each of which runs and gives plausible tokens when wrong:
//
//  1. The input is a learned softmax mix of several MERT blocks (flash_tok.blocks; block 20 is the
//     head-input features `yue2-tokenize --dump-mert` writes, the rest `--dump-mert-blocks`). The
//     mix is a weighted sum, done here on the host in F32, as autocast leaves it in PyTorch.
//  2. Exact erf GELU. The YuE2 head's reference ran on PyTorch's fused encoder fast path (tanh);
//     train_head.py runs under autocast, which turns that path off (torch/nn/modules/transformer.py,
//     "autocast is enabled"), so F.gelu is the exact one.
//  3. train_head.predict()'s windows: stride 384, each window's middle kept (64 frames trimmed each
//     side, none at the song's ends), the last window flush right, and no padding: a song shorter
//     than 512 frames runs as one short window.
//
// The features are rounded to F16 before the mix, because the reference read them from the .f16
// files the dump writes. The reference ran its matmuls in bf16; this runs F32 (TF32 off), so
// near-tied frames can pick a different token.

#include "yue2/yue2-tok-head.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>
#include <vector>

struct FlashTokHead {
    Yue2TokHead        h;
    std::vector<int>   blocks;  // MERT blocks, in the mix's order; 20 = the head-input features
    std::vector<float> mix;     // softmax weights, one per block
    int64_t            stride = 384;
};

static void flash_tok_head_free(FlashTokHead * f) {
    yue2_tok_head_free(&f->h);
    f->blocks.clear();
    f->mix.clear();
}

static bool flash_tok_head_load(const std::string & path, FlashTokHead * f, std::string * err) {
    flash_tok_head_free(f);
    auto fail = [&](const std::string & m) {
        if (err) {
            *err = path + ": " + m;
        }
        return false;
    };
    GGUFModel gf = {};
    if (!gf_load(&gf, path.c_str())) {
        return fail("cannot open GGUF");
    }
    const char * arch = gf_get_str(gf, "general.architecture");
    const int64_t kb  = gguf_find_key(gf.gguf, "flash_tok.blocks");
    const void * mix  = gf_get_data(gf, "flash_tok.mix");
    ggml_tensor * mt  = ggml_get_tensor(gf.meta, "flash_tok.mix");
    if (!arch || std::string(arch) != "flash-tok" || kb < 0 || gguf_get_arr_type(gf.gguf, kb) != GGUF_TYPE_INT32 || !mix ||
        !mt || mt->type != GGML_TYPE_F32) {
        gf_close(&gf);
        return fail("not a Flash token head (general.architecture flash-tok, flash_tok.blocks, flash_tok.mix)");
    }
    const int n = (int) gguf_get_arr_n(gf.gguf, kb);
    for (int i = 0; i < n; i++) {
        f->blocks.push_back(((const int32_t *) gguf_get_arr_data(gf.gguf, kb))[i]);
    }
    if (n < 1 || ggml_nelements(mt) != n) {
        gf_close(&gf);
        return fail("flash_tok.mix does not match flash_tok.blocks");
    }
    float mx = -INFINITY, z = 0.0f;
    for (int i = 0; i < n; i++) mx = std::max(mx, ((const float *) mix)[i]);
    for (int i = 0; i < n; i++) z += f->mix.emplace_back(std::exp(((const float *) mix)[i] - mx));
    for (float & w : f->mix) w /= z;
    f->stride = gf_get_u32(gf, "flash_tok.stride");

    Yue2TokHeadConfig & c = f->h.cfg;
    c.win = 512, c.d = 512, c.layers = 8, c.heads = 8, c.head_dim = 64, c.ff = 2048, c.din = 1024;
    c.vocab = 32768, c.ln_eps = 1e-5f, c.attn_scale = 0.125f, c.gelu_erf = true;
    if (f->stride < 2 || f->stride > (int64_t) c.win || (c.win - f->stride) % 2) {
        gf_close(&gf);
        return fail("flash_tok.stride out of range");
    }

    BackendPair bp   = backend_init("Flash-TokHead");
    f->h.backend     = bp.backend;
    f->h.cpu_backend = bp.cpu_backend;
    f->h.backend_ref = true;
    wctx_init(&f->h.wctx, 12 * (int) c.layers + 8);
    std::vector<std::string> errs;
    Yue2Loader               ld;
    ld.wctx      = &f->h.wctx;
    ld.gf        = &gf;
    ld.errors    = &errs;
    ld.force_f32 = true;  // one cuBLAS SGEMM path, as in yue2-tok-head.h
    yue2_tok_head_load_transformer(ld, &f->h);
    if (!errs.empty() || !wctx_alloc(&f->h.wctx, f->h.backend)) {
        gf_close(&gf);
        flash_tok_head_free(f);
        return fail(errs.empty() ? "backend buffer allocation failed" : errs[0]);
    }
    gf_close(&gf);
    f->h.sched  = backend_sched_new(bp, YUE2_TOK_HEAD_MAX_NODES * 2);
    f->h.path   = path;
    f->h.loaded = true;
    fprintf(stderr, "[Flash-TokHead] %s: %d MERT blocks, stride %lld, exact GELU\n", yue2_basename(path).c_str(), n,
            (long long) f->stride);
    if (!yue2_tok_tf32_disabled()) {
        fprintf(stderr, "[Flash-TokHead] WARNING: NVIDIA_TF32_OVERRIDE is not \"0\"; the head's F32 matmuls run on TF32\n");
    }
    return true;
}

// feats: one [T, 1024] row-major array per block, in f->blocks order. Writes the K best tokens per
// frame, best first, to ids [T, K] and their softmax probabilities over the whole vocabulary to probs
// [T, K] (prepare_album.py's topk files). Column 0 is the hard token; ties go to the lower id.
static bool flash_tok_head_predict(FlashTokHead * f, const std::vector<const float *> & feats, int64_t T, int64_t K,
                                   std::vector<int32_t> * ids, std::vector<float> * probs, std::string * err) {
    const int64_t DIN = f->h.cfg.din, WIN = f->h.cfg.win, V = f->h.cfg.vocab, margin = (WIN - f->stride) / 2;
    if (feats.size() != f->blocks.size() || T <= 0 || K < 1 || K > V) {
        if (err) *err = "flash token head: wrong block count, no frames or K outside 1..vocab";
        return false;
    }
    std::vector<float> x((size_t) (T * DIN), 0.0f);
    for (size_t b = 0; b < feats.size(); b++) {
        for (int64_t i = 0; i < T * DIN; i++) {
            x[(size_t) i] += f->mix[b] * ggml_fp16_to_fp32(ggml_fp32_to_fp16(feats[b][i]));
        }
    }
    ids->assign((size_t) (T * K), 0);
    probs->assign((size_t) (T * K), 0.0f);
    std::vector<float>   logits;
    std::vector<int32_t> order((size_t) V);
    for (int64_t s = 0;;) {
        const int64_t e = std::min(s + WIN, T), s0 = std::max<int64_t>(0, e - WIN);
        if (!yue2_tok_head_forward(&f->h, x.data() + s0 * DIN, e - s0, &logits, nullptr, err)) {
            return false;
        }
        const int64_t lo = s0 == 0 ? 0 : margin, hi = e == T ? e - s0 : WIN - margin;
        for (int64_t i = lo; i < hi; i++) {
            const float * row = logits.data() + i * V;
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + K, order.end(),
                              [&](int32_t a, int32_t b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
            double z = 0.0;
            for (int64_t v = 0; v < V; v++) z += std::exp((double) (row[v] - row[order[0]]));
            for (int64_t j = 0; j < K; j++) {
                (*ids)[(size_t) ((s0 + i) * K + j)]   = order[(size_t) j];
                (*probs)[(size_t) ((s0 + i) * K + j)] = (float) (std::exp((double) (row[order[(size_t) j]] - row[order[0]])) / z);
            }
        }
        if (e == T) {
            return true;
        }
        s = s0 + f->stride;
    }
}
