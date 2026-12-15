#pragma once
// Forward port of romananderson's AceSpecEncoderV2 (Apache-2.0).
// See server/src/data/licenses/flash-spec-encoder-NOTICE for credits and source.

#include "backend.h"
#include "gguf-weights.h"
#include "../../vendor/pocketfft/pocketfft_hdronly.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <deque>
#include <initializer_list>
#include <numeric>
#include <string>
#include <vector>

namespace flash {

struct SpecEncoderConv {
    ggml_tensor * w, * b;
};

struct SpecEncoderDown {
    SpecEncoderConv conv1, conv2, proj;
    ggml_tensor * alpha1, * beta1, * alpha2, * beta2;
    int stride_f, stride_t;
};

struct SpecEncoderSequence {
    ggml_tensor * dw_norm, * attn_norm, * ffn_norm;
    SpecEncoderConv dw, pw1, pw2;
    ggml_tensor * qkv, * attn_out, * w12, * w3;
    ggml_tensor * gamma_conv, * gamma_attn, * gamma_ffn;
};

struct SpecEncoder {
    static constexpr int samples_per_frame = 1920;
    static constexpr int channels = 128;
    static constexpr int max_nodes = 2048;

    WeightCtx weights = {};
    BackendPair backends = {};
    ggml_backend_sched_t sched = nullptr;
    ggml_context * ctx = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * long_spec = nullptr, * short_spec = nullptr, * positions = nullptr, * output = nullptr;
    int graph_frames = 0;
    SpecEncoderConv long_in, short_in, long_proj, short_proj, head;
    SpecEncoderDown long_blocks[8], short_blocks[7];
    SpecEncoderSequence sequence[6];
    ggml_tensor * norm = nullptr;

    SpecEncoder() = default;
    SpecEncoder(const SpecEncoder &) = delete;
    SpecEncoder & operator=(const SpecEncoder &) = delete;

    ~SpecEncoder() {
        if (sched) ggml_backend_sched_free(sched);
        if (ctx) ggml_free(ctx);
        wctx_free(&weights);
        if (backends.backend) backend_release(backends.backend, backends.cpu_backend);
    }

    bool load(const std::string & path, std::string & err);
    bool build(int frames, std::string & err);
    bool encode(const float * left, const float * right, int frames, std::vector<float> & result, std::string & err);
};

inline bool SpecEncoder::load(const std::string & path, std::string & err) {
    GGUFModel gf = {};
    if (!gf_load(&gf, path.c_str())) {
        err = "cannot load latent encoder GGUF: " + path;
        return false;
    }
    const char * arch = gf_get_str(gf, "general.architecture");
    const char * version = gf_get_str(gf, "flash_spec_encoder.version");
    if (!arch || std::string(arch) != "flash-spec-encoder" || !version || std::string(version) != "2.0") {
        gf_close(&gf);
        err = "unsupported latent encoder architecture or version: " + path;
        return false;
    }

    wctx_init(&weights, 256);
    auto tensor = [&](const std::string & name, ggml_type type, std::initializer_list<int64_t> shape) -> ggml_tensor * {
        if (!err.empty()) return nullptr;
        const ggml_tensor * src = ggml_get_tensor(gf.meta, name.c_str());
        int64_t ne[4] = { 1, 1, 1, 1 };
        std::copy(shape.begin(), shape.end(), ne);
        if (!src || src->type != type || !std::equal(ne, ne + 4, src->ne)) {
            err = path + ": missing or incompatible latent encoder tensor " + name;
            return nullptr;
        }
        return gf_load_tensor(&weights, gf, name);
    };
    auto vec = [&](const std::string & name, int width) {
        return tensor(name, GGML_TYPE_F32, { width });
    };
    auto lin = [&](const std::string & name, int in, int out) {
        return tensor(name + ".weight", GGML_TYPE_F16, { in, out });
    };
    auto affine = [&](const std::string & name, int in, int out) -> SpecEncoderConv {
        return { lin(name, in, out), vec(name + ".bias", out) };
    };
    auto conv = [&](const std::string & name, int kf, int kt, int in, int out) -> SpecEncoderConv {
        return { tensor(name + ".weight", GGML_TYPE_F16, { kf, kt, in, out }), vec(name + ".bias", out) };
    };
    auto down = [&](const std::string & p, int in, int out, int bins, int sf, int st) -> SpecEncoderDown {
        const bool project = sf != 1 || st != 1 || in != out;
        return { conv(p + ".conv1", 3, 3, in, in),
                 conv(p + ".conv2", std::max(3, 2 * sf), std::max(3, 2 * st), in, out),
                 project ? conv(p + ".proj", 1, 1, in, out) : SpecEncoderConv{},
                 vec(p + ".act1.alpha", bins), vec(p + ".act1.beta", bins),
                 vec(p + ".act2.alpha", bins), vec(p + ".act2.beta", bins), sf, st };
    };

    long_in = conv("in_conv_4096", 5, 5, 10, 64);
    short_in = conv("in_conv_960", 5, 5, 10, 32);
    constexpr int long_width[] = { 64, 96, 128, 192, 256, 320, 384, 512 };
    constexpr int short_width[] = { 32, 48, 64, 96, 128, 160, 192, 192 };
    constexpr int long_stride[] = { 2, 2, 4, 2, 2, 2, 2 };
    constexpr int short_stride[] = { 2, 2, 3, 2, 2, 2, 1 };
    int long_bins = 2048, short_bins = 480;
    for (int i = 0; i < 7; ++i) {
        const std::string suffix = "." + std::to_string(i);
        const int st = i >= 5 ? 2 : 1;
        long_blocks[i] = down("stream_4096" + suffix, long_width[i], long_width[i + 1], long_bins, long_stride[i], st);
        short_blocks[i] = down("stream_960" + suffix, short_width[i], short_width[i + 1], short_bins, short_stride[i], st);
        long_bins /= long_stride[i];
        short_bins /= short_stride[i];
    }
    long_blocks[7] = down("post_4096", 512, 512, long_bins, 1, 1);
    long_proj = affine("proj_4096", long_bins * 512, 576);
    short_proj = affine("proj_960", short_bins * 192, 192);
    for (int i = 0; i < 6; ++i) {
        const std::string p = "seq_blocks." + std::to_string(i);
        auto & w = sequence[i];
        w.dw_norm = vec(p + ".dw_norm.weight", 768);
        w.dw = { tensor(p + ".dw_conv.weight", GGML_TYPE_F16, { 7, 1, 768 }), vec(p + ".dw_conv.bias", 768) };
        w.pw1 = affine(p + ".dw_pw1", 768, 1536);
        w.pw2 = affine(p + ".dw_pw2", 1536, 768);
        w.attn_norm = vec(p + ".attn_norm.weight", 768);
        w.qkv = lin(p + ".qkv", 768, 3 * 768);
        w.attn_out = lin(p + ".o_proj", 768, 768);
        w.ffn_norm = vec(p + ".ffn_norm.weight", 768);
        w.w12 = lin(p + ".w12", 768, 4096);
        w.w3 = lin(p + ".w3", 2048, 768);
        w.gamma_conv = vec(p + ".gamma_conv", 768);
        w.gamma_attn = vec(p + ".gamma_attn", 768);
        w.gamma_ffn = vec(p + ".gamma_ffn", 768);
    }
    norm = vec("z0_norm.weight", 768);
    head = affine("z0_head", 768, channels);
    if (err.empty()) {
        backends = backend_init("Flash-SpecEncoder");
        if (!backends.backend || !wctx_alloc(&weights, backends.backend)) {
            err = "cannot allocate latent encoder weights";
        } else {
            sched = backend_sched_new(backends, max_nodes);
            if (!sched) err = "cannot allocate latent encoder scheduler";
        }
    }
    gf_close(&gf);
    return err.empty();
}

inline ggml_tensor * spec_encoder_conv(ggml_context * ctx, const SpecEncoderConv & w, ggml_tensor * x,
                                       int sf = 1, int st = 1) {
    const int pf = (int) w.w->ne[0] - sf, pt = (int) w.w->ne[1] - st;
    // ggml convolution adds symmetric padding; add the extra right bin for the stride-3 branch.
    if ((pf % 2) || (pt % 2)) x = ggml_pad(ctx, x, pf % 2, pt % 2, 0, 0);
    auto * y = ggml_conv_2d_direct(ctx, w.w, x, sf, st, pf / 2, pt / 2, 1, 1);
    return ggml_add(ctx, y, ggml_reshape_3d(ctx, w.b, 1, 1, w.b->ne[0]));
}

inline ggml_tensor * spec_encoder_snake(ggml_context * ctx, ggml_tensor * x, ggml_tensor * a, ggml_tensor * b) {
    auto * wave = ggml_sin(ctx, ggml_mul(ctx, x, a));
    return ggml_add(ctx, x, ggml_mul(ctx, ggml_sqr(ctx, wave), b));
}

inline ggml_tensor * spec_encoder_down(ggml_context * ctx, const SpecEncoderDown & w, ggml_tensor * x) {
    auto * h = spec_encoder_snake(ctx, x, w.alpha1, w.beta1);
    h = spec_encoder_conv(ctx, w.conv1, h);
    h = spec_encoder_snake(ctx, h, w.alpha2, w.beta2);
    h = spec_encoder_conv(ctx, w.conv2, h, w.stride_f, w.stride_t);
    if (w.stride_f != 1 || w.stride_t != 1) {
        x = ggml_pool_2d(ctx, x, GGML_OP_POOL_AVG, w.stride_f, w.stride_t, w.stride_f, w.stride_t, 0, 0);
    }
    if (w.proj.w) x = spec_encoder_conv(ctx, w.proj, x);
    return ggml_add(ctx, h, x);
}

inline ggml_tensor * spec_encoder_affine(ggml_context * ctx, const SpecEncoderConv & w, ggml_tensor * x) {
    return ggml_add(ctx, ggml_mul_mat(ctx, w.w, x), w.b);
}

inline ggml_tensor * spec_encoder_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), w);
}

inline ggml_tensor * spec_encoder_sequence(ggml_context * ctx, const SpecEncoderSequence & w, ggml_tensor * x,
                                           ggml_tensor * positions) {
    constexpr int d = 768, heads = 12, hd = d / heads;
    const int64_t t = x->ne[1];
    // Depthwise 7-tap temporal convolution expects time contiguous and channels on axis 2.
    auto * h = ggml_cont(ctx, ggml_transpose(ctx, spec_encoder_norm(ctx, x, w.dw_norm)));
    h = ggml_reshape_4d(ctx, h, t, 1, d, 1);
    auto * kernel = ggml_reshape_4d(ctx, w.dw.w, 7, 1, 1, d);
    h = ggml_conv_2d_dw_direct(ctx, kernel, h, 1, 1, 3, 0, 1, 1);
    h = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, h, t, d)));
    h = ggml_add(ctx, h, w.dw.b);
    h = spec_encoder_affine(ctx, w.pw2, ggml_silu(ctx, spec_encoder_affine(ctx, w.pw1, h)));
    x = ggml_add(ctx, x, ggml_mul(ctx, h, w.gamma_conv));

    h = ggml_mul_mat(ctx, w.qkv, spec_encoder_norm(ctx, x, w.attn_norm));
    auto split = [&](int i) {
        auto * view = ggml_view_3d(ctx, h, hd, heads, t, hd * h->nb[0], h->nb[1], i * d * h->nb[0]);
        return ggml_cont(ctx, view);
    };
    auto rope = [&](ggml_tensor * v) {
        return ggml_rope_ext(ctx, v, positions, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f,
                             0.0f, 1.0f, 0.0f, 0.0f);
    };
    auto * q = ggml_cont(ctx, ggml_permute(ctx, rope(split(0)), 0, 2, 1, 3));
    auto * k = ggml_cont(ctx, ggml_permute(ctx, rope(split(1)), 0, 2, 1, 3));
    auto * v = ggml_cont(ctx, ggml_permute(ctx, split(2), 1, 2, 0, 3));
    auto * scores = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, k, q), nullptr, 0.125f, 0.0f);
    h = ggml_cont_2d(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, v, scores), 0, 2, 1, 3), d, t);
    x = ggml_add(ctx, x, ggml_mul(ctx, ggml_mul_mat(ctx, w.attn_out, h), w.gamma_attn));

    h = ggml_mul_mat(ctx, w.w12, spec_encoder_norm(ctx, x, w.ffn_norm));
    auto * gate = ggml_cont(ctx, ggml_view_2d(ctx, h, 2048, t, h->nb[1], 0));
    auto * up = ggml_cont(ctx, ggml_view_2d(ctx, h, 2048, t, h->nb[1], 2048 * h->nb[0]));
    h = ggml_mul_mat(ctx, w.w3, ggml_mul(ctx, ggml_silu(ctx, gate), up));
    return ggml_add(ctx, x, ggml_mul(ctx, h, w.gamma_ffn));
}

inline bool SpecEncoder::build(int frames, std::string & err) {
    ggml_backend_sched_reset(sched);
    if (ctx) ggml_free(ctx);
    graph_frames = 0;
    ctx = ggml_init({ max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false), nullptr, true });
    if (!ctx) {
        err = "cannot allocate latent encoder graph context";
        return false;
    }
    long_spec = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, frames * 4, 10);
    short_spec = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 480, frames * 4, 10);
    positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, frames);
    for (auto * input : { long_spec, short_spec, positions }) ggml_set_input(input);

    auto stream = [&](ggml_tensor * input, const SpecEncoderConv & in, const auto & blocks, const SpecEncoderConv & proj) {
        auto * h = spec_encoder_conv(ctx, in, input);
        for (const auto & w : blocks) h = spec_encoder_down(ctx, w, h);
        // Torch flattens (channel, freq) for each frame, so frequency is still the fastest index.
        h = ggml_cont_2d(ctx, ggml_permute(ctx, h, 0, 2, 1, 3), h->ne[0] * h->ne[2], frames);
        return spec_encoder_affine(ctx, proj, h);
    };
    auto * a = stream(long_spec, long_in, long_blocks, long_proj);
    auto * b = stream(short_spec, short_in, short_blocks, short_proj);
    auto * x = ggml_concat(ctx, a, b, 0);
    for (const auto & w : sequence) x = spec_encoder_sequence(ctx, w, x, positions);
    output = spec_encoder_affine(ctx, head, spec_encoder_norm(ctx, x, norm));
    ggml_set_output(output);
    graph = ggml_new_graph_custom(ctx, max_nodes, false);
    ggml_build_forward_expand(graph, output);
    if (!ggml_backend_sched_alloc_graph(sched, graph)) {
        err = "cannot allocate latent encoder backend graph";
        return false;
    }
    std::vector<int32_t> pos(frames);
    std::iota(pos.begin(), pos.end(), 0);
    ggml_backend_tensor_set(positions, pos.data(), 0, ggml_nbytes(positions));
    graph_frames = frames;
    return true;
}

// Apply the upstream peak protection once per track, before cutting windows.
// The first centered filter takes the minimum gain; the second averages it.
inline std::vector<float> spec_encoder_gain(const float * left, const float * right, int samples) {
    constexpr float limit = 0.98f;
    constexpr int radius = 480;
    std::vector<float> gain(samples);
    bool limited = false;
    for (int i = 0; i < samples; ++i) {
        const float peak = std::max(std::abs(left[i]), std::abs(right[i]));
        gain[i] = peak > limit ? limit / peak : 1.0f;
        limited |= peak > limit;
    }
    if (!limited) return {};

    std::deque<int> queue;
    std::vector<double> sums((size_t) samples + 1, 0.0);
    int next = 0;
    for (int i = 0; i < samples; ++i) {
        while (!queue.empty() && queue.front() < i - radius) queue.pop_front();
        const int end = std::min(samples - 1, i + radius);
        while (next <= end) {
            while (!queue.empty() && gain[queue.back()] >= gain[next]) queue.pop_back();
            queue.push_back(next++);
        }
        sums[i + 1] = sums[i] + gain[queue.front()];
    }
    for (int i = 0; i < samples; ++i) {
        const int lo = std::max(0, i - radius), hi = std::min(samples, i + radius + 1);
        gain[i] = (float) ((sums[hi] - sums[lo]) / (hi - lo));
    }
    return gain;
}

// Center the periodic Hann window at each 480-sample hop, zero outside this chunk, and drop Nyquist.
inline void spec_encoder_stft(const float * left, const float * right, const float * gain, int samples, int fft,
                              std::vector<float> & planes) {
    const size_t bins = fft / 2, hops = samples / 480, plane = hops * bins;
    const size_t fft_out = bins + 1;
    std::vector<float> hann(fft);
    for (int i = 0; i < fft; ++i) hann[i] = 0.5f - 0.5f * std::cos(i * (6.2831853071795864769f / fft));
    std::vector<float> in(2 * hops * fft, 0.0f);
    std::vector<std::complex<float>> spectrum(2 * hops * fft_out);
    for (int ch = 0; ch < 2; ++ch) {
        const float * pcm = ch == 0 ? left : right;
        for (size_t hop = 0; hop < hops; ++hop) {
            const int offset = (int) hop * 480 - fft / 2;
            float * row = in.data() + (ch * hops + hop) * fft;
            for (int i = std::max(0, -offset); i < std::min(fft, samples - offset); ++i) {
                const int at = offset + i;
                row[i] = pcm[at] * (gain ? gain[at] : 1.0f) * hann[i];
            }
        }
    }
    using Complex = std::complex<float>;
    pocketfft::r2c({ 2 * hops, (size_t) fft }, { fft * (ptrdiff_t) sizeof(float), sizeof(float) },
                   { (ptrdiff_t) (fft_out * sizeof(Complex)), sizeof(Complex) }, 1, pocketfft::FORWARD,
                   in.data(), spectrum.data(), 1.0f, 4);
    planes.resize(10 * plane);
    for (size_t t = 0; t < hops; ++t) {
        for (size_t f = 0; f < bins; ++f) {
            const Complex l = spectrum[t * fft_out + f], r = spectrum[(hops + t) * fft_out + f];
            const Complex m = (l + r) * 0.70710678f, s = (l - r) * 0.70710678f;
            const float vals[] = { l.real(), l.imag(), r.real(), r.imag(), m.real(), m.imag(), s.real(), s.imag(),
                                   0.20f * std::log(std::sqrt(std::norm(m) + 1e-8f) + 1e-4f),
                                   0.20f * std::log(std::sqrt(std::norm(s) + 1e-8f) + 1e-4f) };
            for (int c = 0; c < 10; ++c) planes[c * plane + t * bins + f] = vals[c];
        }
    }
}

inline bool SpecEncoder::encode(const float * left, const float * right, int frames, std::vector<float> & result,
                                std::string & err) {
    constexpr int window = 128, stride = 96, overlap = window - stride;
    const int chunk = std::min(frames, window);
    if (graph_frames != chunk && !build(chunk, err)) return false;
    const auto gain = spec_encoder_gain(left, right, frames * samples_per_frame);
    std::vector<float> spec, latents((size_t) chunk * channels), weights_by_frame(frames, 0.0f);
    result.assign((size_t) frames * channels, 0.0f);
    // Long tracks use full windows, with the final window flush right even when the actual overlap is larger.
    const int last = frames - chunk;
    for (int start = 0;; start = std::min(start + stride, last)) {
        const int offset = start * samples_per_frame, samples = chunk * samples_per_frame;
        const float * gain_chunk = gain.empty() ? nullptr : gain.data() + offset;
        spec_encoder_stft(left + offset, right + offset, gain_chunk, samples, 4096, spec);
        ggml_backend_tensor_set(long_spec, spec.data(), 0, ggml_nbytes(long_spec));
        spec_encoder_stft(left + offset, right + offset, gain_chunk, samples, 960, spec);
        ggml_backend_tensor_set(short_spec, spec.data(), 0, ggml_nbytes(short_spec));
        if (!backend_compute_ok(ggml_backend_sched_graph_compute(sched, graph))) {
            err = "latent encoder graph compute failed";
            return false;
        }
        ggml_backend_tensor_get(output, latents.data(), 0, ggml_nbytes(output));
        for (int t = 0; t < chunk; ++t) {
            float w = 1.0f;
            if (start != 0 && t < overlap) w = (t + 1.0f) / (overlap + 1);
            if (start != last && t >= chunk - overlap) w = (chunk - t) / (overlap + 1.0f);
            weights_by_frame[start + t] += w;
            for (int c = 0; c < channels; ++c) result[(size_t) (start + t) * channels + c] += w * latents[t * channels + c];
        }
        if (start == last) break;
    }
    for (int t = 0; t < frames; ++t) {
        for (int c = 0; c < channels; ++c) {
            float & value = result[(size_t) t * channels + c];
            value /= weights_by_frame[t];
            if (!std::isfinite(value)) {
                err = "latent encoder produced a non-finite value";
                return false;
            }
        }
    }
    return true;
}

}  // namespace flash
