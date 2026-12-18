#pragma once
// hissyfilter.h: Hissyfilter post-filter, PCM in, PCM out.
//
// Port of hissyfilter/model.py from https://huggingface.co/mcnameface/ACE-Music-v1-Flash-hissyfilter
// (code Apache License 2.0; the weights are under the ACE Music v1 Flash Community License,
// https://acemusic.ai). The network reads the 4096-point STFT (hop 480) of mid and side and returns a
// complex gain per cell; strength s scales that gain in polar form (|g|^s, angle(g) * s).
//
// The STFT pair, the features, the gain and the chunk loop run on the CPU in f32 and follow the
// reference line for line: torch.stft (centred, reflect padding, periodic Hann, 2049 bins, 1 + n / hop
// frames) and torch.istft (window-squared envelope, Nyquist kept). Only the convolution stack runs in
// ggml, as [time, frequency, channels], the reference's memory order. The weights file declares its
// sample rate, FFT size, hop and dilations (engine/tools/convert-flash-hissy.py); other input rates
// are resampled to the declared rate and back.

#include "../backend.h"
#include "../gguf-weights.h"
#include "../audio-resample.h"
#include "../../vendor/pocketfft/pocketfft_hdronly.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <string>
#include <thread>
#include <vector>

struct HissyBlock {
    ggml_tensor *norm_w, *norm_b, *conv_w, *conv_b, *mix_w, *mix_b;
    int          dil_time, dil_freq;
};

struct Hissyfilter {
    int sample_rate = 0, fft = 0, hop = 0, channels = 0;

    ggml_tensor *           inp_w = nullptr, *inp_b = nullptr, *out_w = nullptr, *out_b = nullptr;
    std::vector<HissyBlock> blocks;

    BackendPair          backends{};
    ggml_backend_sched_t sched = nullptr;
    WeightCtx            weights{};
    bool                 loaded = false;

    ggml_context *       graph_ctx = nullptr;
    std::vector<uint8_t> graph_memory;
    ggml_cgraph *        graph  = nullptr;
    ggml_tensor *        input  = nullptr;
    ggml_tensor *        output = nullptr;
    int                  graph_frames = 0;
    size_t               compute_bytes = 0;  // largest compute buffer seen
};

// What a run did, for logs and the parity tool.
struct HissyReport {
    int    chunks = 0, splits = 0, cpu_nodes = 0;
    size_t compute_bytes = 0;
    float  peak_in = 0.0f, peak_out = 0.0f;
    double seconds = 0.0;
};

static void hissy_free(Hissyfilter * h) {
    if (h->graph_ctx) {
        ggml_free(h->graph_ctx);
    }
    if (h->sched) {
        ggml_backend_sched_free(h->sched);
    }
    if (h->loaded) {
        wctx_free(&h->weights);
        backend_release(h->backends.backend, h->backends.cpu_backend);
    }
    *h = Hissyfilter{};
}

static bool hissy_load(Hissyfilter * h, const char * path, std::string & err) {
    GGUFModel gf = {};
    if (!gf_load(&gf, path)) {
        err = std::string("cannot read ") + path;
        return false;
    }
    auto fail = [&](const std::string & why) {
        gf_close(&gf);
        err = why;
        return false;
    };
    const int64_t arch = gguf_find_key(gf.gguf, "general.architecture");
    if (arch < 0 || std::string(gguf_get_val_str(gf.gguf, arch)) != "hissyfilter") {
        return fail("not a Hissyfilter weights file");
    }
    const int64_t kt = gguf_find_key(gf.gguf, "hissyfilter.dilation_time");
    const int64_t kf = gguf_find_key(gf.gguf, "hissyfilter.dilation_freq");
    if (kt < 0 || kf < 0 || gguf_get_arr_n(gf.gguf, kt) != gguf_get_arr_n(gf.gguf, kf) ||
        gguf_get_arr_type(gf.gguf, kt) != GGUF_TYPE_INT32 || gguf_get_arr_type(gf.gguf, kf) != GGUF_TYPE_INT32) {
        return fail("Hissyfilter weights file has no dilation table");
    }
    const int n_blocks = (int) gguf_get_arr_n(gf.gguf, kt);
    // Check every tensor first: gf_load_tensor exits the process on a missing one.
    std::vector<std::string> names = { "inp.weight", "inp.bias", "out.weight", "out.bias" };
    for (int i = 0; i < n_blocks; i++) {
        for (const char * part : { "norm.norm.weight", "norm.norm.bias", "conv.weight", "conv.bias", "mix.weight", "mix.bias" }) {
            names.push_back("blocks." + std::to_string(i) + "." + part);
        }
    }
    for (const auto & name : names) {
        if (gguf_find_tensor(gf.gguf, name.c_str()) < 0) {
            return fail("Hissyfilter weights file lacks " + name);
        }
    }

    h->sample_rate = (int) gf_get_u32(gf, "hissyfilter.sample_rate");
    h->fft         = (int) gf_get_u32(gf, "hissyfilter.fft_size");
    h->hop         = (int) gf_get_u32(gf, "hissyfilter.hop_size");
    h->channels    = (int) gf_get_u32(gf, "hissyfilter.channels");
    const int32_t * dt = (const int32_t *) gguf_get_arr_data(gf.gguf, kt);
    const int32_t * df = (const int32_t *) gguf_get_arr_data(gf.gguf, kf);

    h->backends = backend_init("Hissyfilter");
    h->sched    = backend_sched_new(h->backends, 1024);
    wctx_init(&h->weights, (int) names.size());
    auto load = [&](const std::string & name) { return gf_load_tensor(&h->weights, gf, name); };
    h->inp_w = load("inp.weight");
    h->inp_b = load("inp.bias");
    h->out_w = load("out.weight");
    h->out_b = load("out.bias");
    for (int i = 0; i < n_blocks; i++) {
        const std::string p = "blocks." + std::to_string(i) + ".";
        h->blocks.push_back({ load(p + "norm.norm.weight"), load(p + "norm.norm.bias"), load(p + "conv.weight"),
                              load(p + "conv.bias"), load(p + "mix.weight"), load(p + "mix.bias"), dt[i], df[i] });
    }
    h->loaded = true;
    if (!wctx_alloc(&h->weights, h->backends.backend)) {
        return fail("cannot allocate Hissyfilter weights");
    }
    gf_close(&gf);
    return true;
}

// x: [time, frequency, channels]; kernel: [k_time, k_freq, in, out]; padding = dilation.
static ggml_tensor * hissy_conv(ggml_context * ctx, ggml_tensor * kernel, ggml_tensor * bias, ggml_tensor * x, int dt,
                                int df) {
    const int    pt = kernel->ne[0] > 1 ? dt : 0, pf = kernel->ne[1] > 1 ? df : 0;
    ggml_tensor * y = ggml_conv_2d_direct(ctx, kernel, ggml_reshape_4d(ctx, x, x->ne[0], x->ne[1], x->ne[2], 1), 1, 1,
                                          pt, pf, dt, df);
    y = ggml_reshape_3d(ctx, y, y->ne[0], y->ne[1], y->ne[2]);
    return ggml_add(ctx, y, ggml_reshape_3d(ctx, bias, 1, 1, bias->ne[0]));
}

// LayerNorm over the channels of each cell: channels to axis 0, normalise, back.
static ggml_tensor * hissy_chan_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
    ggml_tensor * c = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));  // [channels, time, frequency]
    c               = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, c, 1e-5f), w), b);
    return ggml_cont(ctx, ggml_permute(ctx, c, 2, 0, 1, 3));            // [time, frequency, channels]
}

static bool hissy_build(Hissyfilter * h, int frames, HissyReport & report, std::string & err) {
    if (h->graph_ctx) {
        ggml_backend_sched_reset(h->sched);
        ggml_free(h->graph_ctx);
        h->graph_ctx = nullptr;
    }
    h->graph_memory.resize(ggml_tensor_overhead() * 1024 + ggml_graph_overhead_custom(1024, false));
    ggml_init_params params = { h->graph_memory.size(), h->graph_memory.data(), true };
    ggml_context *   ctx    = ggml_init(params);
    const int        bins   = h->fft / 2 + 1;

    h->input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, frames, bins, 6);
    ggml_set_input(h->input);
    ggml_tensor * x = hissy_conv(ctx, h->inp_w, h->inp_b, h->input, 1, 1);
    for (const HissyBlock & b : h->blocks) {
        ggml_tensor * y = hissy_conv(ctx, b.conv_w, b.conv_b, hissy_chan_norm(ctx, x, b.norm_w, b.norm_b), b.dil_time,
                                     b.dil_freq);
        y               = hissy_conv(ctx, b.mix_w, b.mix_b, ggml_gelu_erf(ctx, y), 1, 1);
        x               = ggml_add(ctx, x, y);
    }
    h->output = hissy_conv(ctx, h->out_w, h->out_b, x, 1, 1);  // [time, frequency, 4]
    ggml_set_output(h->output);

    h->graph = ggml_new_graph_custom(ctx, 1024, false);
    ggml_build_forward_expand(h->graph, h->output);
    h->graph_ctx = ctx;
    if (!ggml_backend_sched_alloc_graph(h->sched, h->graph)) {
        err = "Hissyfilter graph allocation failed for " + std::to_string(frames) + " frames";
        return false;
    }
    h->graph_frames = frames;

    // Dilated conv2d is new to this engine: a convolution, norm or GELU that falls back to the CPU
    // would be silently slow, so it is an error, not a warning.
    int       cpu_nodes = 0, cpu_core = 0;
    const int n_nodes   = ggml_graph_n_nodes(h->graph);
    const bool gpu      = h->backends.backend != h->backends.cpu_backend;
    for (int i = 0; gpu && i < n_nodes; i++) {
        ggml_tensor * node = ggml_graph_node(h->graph, i);
        if (ggml_backend_sched_get_tensor_backend(h->sched, node) != h->backends.cpu_backend) {
            continue;
        }
        cpu_nodes++;  // the input's reshape view is always one
        if (node->op == GGML_OP_CONV_2D || node->op == GGML_OP_NORM ||
            (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_GELU_ERF)) {
            fprintf(stderr, "[Hissyfilter] on the CPU: %s (%s)\n", ggml_op_desc(node), node->name);
            cpu_core++;
        }
    }
    const size_t bytes = ggml_backend_sched_get_buffer_size(h->sched, h->backends.backend);
    h->compute_bytes   = std::max(h->compute_bytes, bytes);
    report.splits      = ggml_backend_sched_get_n_splits(h->sched);
    report.cpu_nodes   = cpu_nodes;
    fprintf(stderr, "[Hissyfilter] graph: %d frames, %d nodes, %d splits, %d on CPU, compute %.0f MB\n", frames,
            n_nodes, report.splits, cpu_nodes, bytes / 1048576.0);
    if (cpu_core) {
        err = std::to_string(cpu_core) + " Hissyfilter conv/norm/GELU nodes landed on the CPU";
        return false;
    }
    return true;
}

// torch.stft(v, fft, hop, window=hann, center=True, pad_mode='reflect', return_complex=True) of one
// channel: spectrum[f * frames + t], frames = 1 + n / hop. Needs n > fft / 2.
static void hissy_stft(const Hissyfilter * h, const float * v, int n, std::vector<std::complex<float>> & spectrum) {
    const int fft = h->fft, half = fft / 2, bins = half + 1, frames = 1 + n / h->hop;
    std::vector<float> window(fft), rows((size_t) frames * fft);
    for (int i = 0; i < fft; i++) window[i] = (float) (0.5 - 0.5 * std::cos(2.0 * M_PI * i / fft));
    for (int t = 0; t < frames; t++) {
        float * row = rows.data() + (size_t) t * fft;
        for (int i = 0; i < fft; i++) {
            int j = t * h->hop + i - half;
            if (j < 0) j = -j;
            if (j >= n) j = 2 * (n - 1) - j;
            row[i] = v[j] * window[i];
        }
    }
    std::vector<std::complex<float>> out((size_t) frames * bins);
    pocketfft::r2c({ (size_t) frames, (size_t) fft }, { (ptrdiff_t) (fft * sizeof(float)), sizeof(float) },
                   { (ptrdiff_t) (bins * sizeof(std::complex<float>)), sizeof(std::complex<float>) }, 1,
                   pocketfft::FORWARD, rows.data(), out.data(), 1.0f, std::max(1u, std::thread::hardware_concurrency()));
    spectrum.resize(out.size());
    for (int t = 0; t < frames; t++) {
        for (int f = 0; f < bins; f++) spectrum[(size_t) f * frames + t] = out[(size_t) t * bins + f];
    }
}

// torch.istft(S, fft, hop, window=hann, center=True, length=n) of spectrum[f * frames + t].
static void hissy_istft(const Hissyfilter * h, const std::complex<float> * spectrum, int frames, int n, float * v) {
    const int fft = h->fft, bins = fft / 2 + 1;
    std::vector<std::complex<float>> rows((size_t) frames * bins);
    for (int t = 0; t < frames; t++) {
        for (int f = 0; f < bins; f++) rows[(size_t) t * bins + f] = spectrum[(size_t) f * frames + t];
    }
    std::vector<float> frame((size_t) frames * fft);
    pocketfft::c2r({ (size_t) frames, (size_t) fft },
                   { (ptrdiff_t) (bins * sizeof(std::complex<float>)), sizeof(std::complex<float>) },
                   { (ptrdiff_t) (fft * sizeof(float)), sizeof(float) }, 1, pocketfft::BACKWARD, rows.data(), frame.data(),
                   1.0f / fft, std::max(1u, std::thread::hardware_concurrency()));
    std::vector<double> sum((size_t) fft + (size_t) h->hop * (frames - 1), 0.0), envelope(sum.size(), 0.0);
    for (int t = 0; t < frames; t++) {
        const float * y = frame.data() + (size_t) t * fft;
        for (int i = 0; i < fft; i++) {
            const double w = 0.5 - 0.5 * std::cos(2.0 * M_PI * i / fft);
            sum[(size_t) t * h->hop + i] += y[i] * w;
            envelope[(size_t) t * h->hop + i] += w * w;
        }
    }
    for (int i = 0; i < n; i++) v[i] = (float) (sum[(size_t) i + fft / 2] / envelope[(size_t) i + fft / 2]);
}

// filter_audio(): one pass over [L: n][R: n] at the model rate, into out (same layout).
static bool hissy_pass(Hissyfilter * h, const float * planar, int n, float strength, float * out, HissyReport & report,
                       std::string & err) {
    const int bins = h->fft / 2 + 1, frames = 1 + n / h->hop;
    const size_t cells = (size_t) bins * frames;
    if (h->graph_frames != frames && !hissy_build(h, frames, report, err)) {
        return false;
    }
    // to_ms: mid = mean(L, R), side = (L - R) / 2.
    std::vector<float> mid(n), side(n);
    for (int i = 0; i < n; i++) {
        mid[i]  = (planar[i] + planar[n + i]) * 0.5f;
        side[i] = (planar[i] - planar[n + i]) * 0.5f;
    }
    std::vector<std::complex<float>> spec[2];
    hissy_stft(h, mid.data(), n, spec[0]);
    hissy_stft(h, side.data(), n, spec[1]);

    // Features: comp.real (mid, side), comp.imag (mid, side), 0.2 * log(|S| + 1e-5) (mid, side).
    std::vector<float> features(6 * cells);
    for (int c = 0; c < 2; c++) {
        for (size_t k = 0; k < cells; k++) {
            const std::complex<float> s   = spec[c][k];
            const float               mag = std::abs(s);
            const std::complex<float> cmp = s / std::pow(mag + 1e-5f, 0.7f);
            features[(0 + c) * cells + k] = cmp.real();
            features[(2 + c) * cells + k] = cmp.imag();
            features[(4 + c) * cells + k] = std::log(mag + 1e-5f) * 0.2f;
        }
    }
    ggml_backend_tensor_set(h->input, features.data(), 0, features.size() * sizeof(float));
    if (!backend_compute_ok(ggml_backend_sched_graph_compute(h->sched, h->graph))) {
        err = "Hissyfilter graph compute failed";
        return false;
    }
    std::vector<float> m(4 * cells);
    ggml_backend_tensor_get(h->output, m.data(), 0, m.size() * sizeof(float));

    // g = 1 + complex(m[0:2], m[2:4]); strength in polar form; S * g; iSTFT; to_lr.
    std::vector<float> filtered[2] = { std::vector<float>(n), std::vector<float>(n) };
    for (int c = 0; c < 2; c++) {
        for (size_t k = 0; k < cells; k++) {
            std::complex<float> g(1.0f + m[(0 + c) * cells + k], m[(2 + c) * cells + k]);
            if (strength != 1.0f) {
                g = std::polar(std::pow(std::abs(g) + 1e-8f, strength), std::arg(g) * strength);
            }
            spec[c][k] *= g;
        }
        hissy_istft(h, spec[c].data(), frames, n, filtered[c].data());
    }
    for (int i = 0; i < n; i++) {
        out[i]     = filtered[0][i] + filtered[1][i];
        out[n + i] = filtered[0][i] - filtered[1][i];
    }
    report.chunks++;
    return true;
}

// apply(): chunk_s seconds at a time; neighbouring chunks overlap by 2 * margin + fade, the outer
// margin of each inner edge is dropped and the rest cross-faded linearly over the fade.
static bool hissy_apply(Hissyfilter * h, const float * planar, int n, float strength, float chunk_s, float * out,
                        HissyReport & report, std::string & err) {
    const int sr = h->sample_rate;
    const int m = (int) (0.75 * sr), f = (int) (0.5 * sr), o = 2 * m + f;
    const int c = std::max((int) (chunk_s * sr), o + sr);
    if (n <= h->fft / 2) {  // too short for the reflect padding: nothing to filter
        std::copy(planar, planar + 2 * (size_t) n, out);
        return true;
    }
    if (n <= c) {
        return hissy_pass(h, planar, n, strength, out, report, err);
    }
    std::vector<double> acc(2 * (size_t) n, 0.0), wsum(n, 0.0);
    std::vector<float>  ramp(f), part, chunk;
    for (int i = 0; i < f; i++) ramp[i] = (float) i / (float) (f - 1);
    for (int start = 0; start < n; start += c - o) {
        int       s = start;
        const int e = std::min(n, s + c);
        if (e - s < o + f && s > 0) {  // a tail too short for its own fades: extend the previous window
            // Deviation from the reference, which starts this window at e - c: off the hop grid,
            // the filter sees a shifted STFT (a 240-sample shift costs ~11 dB of residual SNR).
            // Rounding down to the grid keeps the chunked output equal to a single pass.
            s = std::max(0, e - c);
            s -= s % h->hop;
        }
        const int len = e - s;
        chunk.resize(2 * (size_t) len);
        part.resize(2 * (size_t) len);
        std::copy(planar + s, planar + e, chunk.begin());
        std::copy(planar + n + s, planar + n + e, chunk.begin() + len);
        if (!hissy_pass(h, chunk.data(), len, strength, part.data(), report, err)) {
            return false;
        }
        std::vector<float> w(len, 1.0f);
        if (s > 0) {
            std::fill(w.begin(), w.begin() + m, 0.0f);
            std::copy(ramp.begin(), ramp.end(), w.begin() + m);
        }
        if (e < n) {
            std::fill(w.begin() + (len - m), w.end(), 0.0f);
            std::copy(ramp.rbegin(), ramp.rend(), w.begin() + (len - m - f));
        }
        for (int i = 0; i < len; i++) {
            acc[s + i] += (double) part[i] * w[i];
            acc[(size_t) n + s + i] += (double) part[(size_t) len + i] * w[i];
            wsum[s + i] += w[i];
        }
        if (e == n) {
            break;
        }
    }
    for (int i = 0; i < n; i++) {
        const double ws = std::max(wsum[i], 1e-6);
        out[i]          = (float) (acc[i] / ws);
        out[n + i]      = (float) (acc[(size_t) n + i] / ws);
    }
    return true;
}

// The entry point the ace-server route and the hissy-filter tool share. planar [L: n][R: n] at
// sample_rate in, filtered audio at the same rate and length out. Loads the weights, filters in
// 10 s chunks (or chunk_s), frees everything again.
static bool hissy_run(const char * weights_path, const float * planar, int n, int sample_rate, float strength,
                      std::vector<float> & out, HissyReport & report, std::string & err, float chunk_s = 10.0f) {
    const auto started = std::chrono::steady_clock::now();
    for (size_t i = 0; i < 2 * (size_t) n; i++) report.peak_in = std::max(report.peak_in, std::fabs(planar[i]));
    if (strength <= 0.0f) {  // off: no weights needed, audio unchanged
        out.assign(planar, planar + 2 * (size_t) n);
        report.peak_out = report.peak_in;
        return true;
    }
    Hissyfilter h;
    if (!hissy_load(&h, weights_path, err)) {
        hissy_free(&h);
        return false;
    }
    const int     model_rate = h.sample_rate;
    const float * src = planar;
    int           len = n;
    float *       resampled = nullptr;
    if (sample_rate != model_rate) {
        resampled = audio_resample(planar, n, sample_rate, model_rate, 2, &len);
        if (!resampled) {
            hissy_free(&h);
            err = "resampling to the filter's rate failed";
            return false;
        }
        src = resampled;
    }
    std::vector<float> filtered(2 * (size_t) len);
    const bool         ok = hissy_apply(&h, src, len, strength, chunk_s, filtered.data(), report, err);
    report.compute_bytes  = h.compute_bytes;
    hissy_free(&h);
    free(resampled);
    if (!ok) {
        return false;
    }
    if (sample_rate != model_rate) {
        int     back_len = 0;
        float * back     = audio_resample(filtered.data(), len, model_rate, sample_rate, 2, &back_len);
        if (!back) {
            err = "resampling back to the input rate failed";
            return false;
        }
        out.assign(2 * (size_t) n, 0.0f);
        const int keep = std::min(n, back_len);
        std::copy(back, back + keep, out.begin());
        std::copy(back + back_len, back + back_len + keep, out.begin() + n);
        free(back);
    } else {
        out.swap(filtered);
    }
    for (float v : out) report.peak_out = std::max(report.peak_out, std::fabs(v));
    report.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return true;
}
