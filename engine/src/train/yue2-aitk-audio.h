#pragma once
// yue2-aitk-audio.h — joint-trainer side of `--audio-loss` (audit row 8).
//
// Reuses the decoder twin and spectral loss from train/yue2-nar-audio-loss.h.
// The joint trainer has no preprocess-nar manifest: its prepared dataset carries
// full-song latents and a copy of the preprocess `source-manifest.json` beside
// it, so the reference audio is joined by item id (the source `name`) and the
// source's `loudness_gain_db`.

#include "yue2-nar-audio-loss.h"

#include "yyjson.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace yue2_aitk {
namespace audio {

struct Source {
    std::string path;
    double      gain_db  = 0.0;
    bool        has_gain = false;
};

// Read sources[] from the preprocess manifest copied beside the prepared
// dataset. Keyed by `name` and by the source basename so a prepared item id
// (native import uses `name`, legacy readers may use the file name) resolves.
inline bool parse_sources(yyjson_val * root, const std::filesystem::path & base,
                          std::unordered_map<std::string, Source> * out) {
    if (!root || !out) {
        return false;
    }
    yyjson_val * arr = yyjson_obj_get(root, "sources");
    if (!yyjson_is_arr(arr)) {
        return false;
    }
    size_t i = 0, max = 0;
    std::unordered_set<std::string> ambiguous;
    yyjson_val * s = nullptr;
    yyjson_arr_foreach(arr, i, max, s) {
        if (!yyjson_is_obj(s)) {
            continue;
        }
        yyjson_val * nv = yyjson_obj_get(s, "name");
        yyjson_val * pv = yyjson_obj_get(s, "source");
        std::string name = (nv && yyjson_is_str(nv)) ? std::string(yyjson_get_str(nv)) : std::string();
        std::string path = (pv && yyjson_is_str(pv)) ? std::string(yyjson_get_str(pv)) : std::string();
        if (path.empty()) {
            continue;
        }
        const std::filesystem::path p = std::filesystem::u8path(path);
        if (p.is_relative() && !base.empty()) {
            const std::filesystem::path candidate = base / p;
            std::error_code ec;
            // Prefer the manifest folder, but keep a CWD-relative path when
            // only that exists (a preprocess run with a relative --audio-dir).
            if (std::filesystem::is_regular_file(candidate, ec) || !std::filesystem::is_regular_file(p, ec)) {
                path = candidate.u8string();
            }
        }
        Source src;
        src.path = path;
        yyjson_val * gv = yyjson_obj_get(s, "loudness_gain_db");
        if (gv && yyjson_is_num(gv)) {
            src.gain_db  = yyjson_get_num(gv);
            src.has_gain = true;
        }
        if (!name.empty()) {
            (*out)[name] = src;
        }
        const std::string base_name = std::filesystem::u8path(path).filename().u8string();
        if (!base_name.empty() && base_name != name && ambiguous.find(base_name) == ambiguous.end()) {
            auto it = out->find(base_name);
            if (it == out->end()) {
                (*out)[base_name] = src;
            } else if (it->second.path != src.path || it->second.has_gain != src.has_gain ||
                       it->second.gain_db != src.gain_db) {
                // Two sources with the same basename must not resolve a bare
                // basename lookup to whichever happened to be listed first.
                out->erase(it);
                ambiguous.insert(base_name);
            }
        }
    }
    return !out->empty();
}

// Decode a [W, LD] frame-major latent window through the decoder twin without
// backward. Same helper as the NAR trainer's gate/alignment readback.
inline bool decode_host(ggml_backend_sched_t sched, const Yue2AudioLoss & A, const float * lat, int64_t W,
                        std::vector<float> * out, int64_t * S_out, std::string * err) {
    const size_t      MAX_NODES = 16384;
    ggml_init_params  ip = { ggml_tensor_overhead() * MAX_NODES * 2 + ggml_graph_overhead_custom(MAX_NODES, false),
                             nullptr, true };
    ggml_context *    ctx = ggml_init(ip);
    if (!ctx) {
        if (err) *err = "audio decode ctx init failed";
        return false;
    }
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, A.latent_dim, W);
    ggml_set_input(x);
    ggml_tensor * y = yue2_al_decode(ctx, A, x);
    ggml_set_output(y);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, MAX_NODES, false);
    ggml_build_forward_expand(gf, y);
    ggml_backend_sched_reset(sched);
    bool ok = ggml_backend_sched_alloc_graph(sched, gf);
    if (ok) {
        ggml_backend_tensor_set(x, lat, 0, ggml_nbytes(x));
        ok = ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS;
    }
    if (ok) {
        out->resize((size_t) ggml_nelements(y));
        ggml_backend_tensor_get(y, out->data(), 0, ggml_nbytes(y));
        *S_out = y->ne[0];
    } else if (err) {
        *err = "audio-loss decode graph failed";
    }
    ggml_free(ctx);
    return ok;
}

// Alignment gate on one clip: decode the clean latents and correlate against
// the reference audio. Pass = best correlation at lag 0 is at least 0.5 with
// no other lag clearly better. Reports the numbers either way.
inline bool align(ggml_backend_sched_t sched, const Yue2AudioLoss & A, const std::vector<float> & z, int64_t LD,
                  int64_t s0, const std::vector<float> & track, int64_t win_start, std::string * err) {
    std::vector<float> dec;
    int64_t            S = 0;
    std::string        derr;
    if (!decode_host(sched, A, z.data() + s0 * LD, A.win(), &dec, &S, &derr)) {
        if (err) *err = "alignment check: " + derr;
        return false;
    }
    const int64_t TS = (int64_t) track.size() / 2, a0 = A.margin * A.ratio, n = A.samples(), L = 480;
    if (a0 + n > S) {
        if (err) *err = "alignment check: decode shorter than the scored span";
        return false;
    }
    auto corr = [&](int64_t lag, double * snr) {
        double xy = 0, xx = 0, yy = 0, e = 0;
        for (int64_t i = 0; i < n; i++) {
            const int64_t j = win_start + a0 + i + lag;
            if (j < 0 || j >= TS) {
                continue;
            }
            for (int ch = 0; ch < 2; ch++) {
                const double x = dec[(size_t) (ch * S + a0 + i)], y = track[(size_t) (ch * TS + j)];
                xy += x * y;
                xx += x * x;
                yy += y * y;
                e += (x - y) * (x - y);
            }
        }
        if (snr) {
            *snr = 10.0 * std::log10(yy / std::max(1e-30, e));
        }
        return xy / std::sqrt(std::max(1e-30, xx * yy));
    };
    double  snr0 = 0, c0 = corr(0, &snr0), best = c0;
    int64_t best_lag = 0;
    for (int64_t lag = -L; lag <= L; lag++) {
        const double cv = corr(lag, nullptr);
        if (cv > best) {
            best     = cv;
            best_lag = lag;
        }
    }
    const bool pass = best_lag == 0 && c0 >= 0.5;
    fprintf(stderr,
            "[yue2-audio] alignment: VAE decode of the clean latents vs the reference: corr %.4f at lag 0 "
            "(recon SNR %.1f dB), best %.4f at lag %lld samples -> %s\n",
            c0, snr0, best, (long long) best_lag, pass ? "PASS" : "FAIL");
    if (!pass && err) {
        *err = "audio-loss alignment gate failed (reference audio and latents do not line up)";
    }
    return pass;
}

// d(aux)/d(x0_hat window) for the audio term alone: x0_hat [LD, W] frame-major
// -> aux = spectral loss(VAE_dec(x0_hat)[margin..margin+frames], ref). Also
// returns the unweighted aux value. Uses ggml autodiff with x as the only
// parameter; the decoder twin weights and STFT bases are frozen.
inline bool aux_grad(ggml_backend_sched_t sched, const Yue2AudioLoss & A, const std::vector<float> & x0_hat_win,
                     const std::vector<float> & ref, std::vector<float> * grad_out, float * aux_out, std::string * err) {
    const int64_t LD = A.latent_dim, W = A.win(), S = A.samples();
    if ((int64_t) x0_hat_win.size() != LD * W || (int64_t) ref.size() != S * 2) {
        if (err) *err = "audio-loss aux_grad: bad tensor size";
        return false;
    }
    const size_t      MAX_NODES = 32768;
    ggml_init_params  ip = { ggml_tensor_overhead() * MAX_NODES * 3 + ggml_graph_overhead_custom(MAX_NODES, true),
                             nullptr, true };
    ggml_context *    ctx = ggml_init(ip);
    if (!ctx) {
        if (err) *err = "audio-loss aux ctx init failed";
        return false;
    }
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, LD, W);
    ggml_set_input(x);
    ggml_set_param(x);
    ggml_tensor * rt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, 2);
    ggml_set_input(rt);
    ggml_tensor * audio = yue2_al_decode_scored(ctx, A, x);
    ggml_tensor * loss  = yue2_al_spec_loss(ctx, A, audio, rt).total;
    ggml_set_output(audio);
    ggml_set_output(loss);
    ggml_set_loss(loss);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, MAX_NODES, true);
    if (!gf) {
        ggml_free(ctx);
        if (err) *err = "audio-loss aux graph build failed";
        return false;
    }
    ggml_build_forward_expand(gf, loss);
    ggml_build_forward_expand(gf, audio);
    ggml_build_backward_expand(ctx, gf, nullptr);
    ggml_tensor * gx = ggml_graph_get_grad(gf, x);
    if (!gx) {
        ggml_free(ctx);
        if (err) *err = "audio-loss aux: no gradient for the decoder input";
        return false;
    }
    for (ggml_tensor * t = gx; t; t = t->view_src) {
        ggml_set_output(t);
    }
    ggml_backend_sched_reset(sched);
    bool ok = ggml_backend_sched_alloc_graph(sched, gf);
    if (ok) {
        ggml_backend_tensor_set(x, x0_hat_win.data(), 0, ggml_nbytes(x));
        ggml_backend_tensor_set(rt, ref.data(), 0, ggml_nbytes(rt));
        ggml_graph_reset(gf);
        ok = ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS;
    }
    if (ok) {
        ggml_backend_tensor_get(loss, aux_out, 0, sizeof(float));
        grad_out->resize((size_t) ggml_nelements(gx));
        ggml_backend_tensor_get(gx, grad_out->data(), 0, ggml_nbytes(gx));
    } else if (err) {
        *err = "audio-loss aux graph compute failed";
    }
    ggml_free(ctx);
    return ok;
}

} // namespace audio
} // namespace yue2_aitk
