#pragma once
// flash/flash-ms2-encoder.h — mcnameface's MS2 Flash latent encoder, forward only.
// See server/src/data/licenses/flash-ms2-encoder-NOTICE for credits and source.
//
// 48 kHz stereo -> Flash latents [frames, 128] at 25 Hz, as ms2_latent_encoder's encode(): windows of 96 frames
// with 16 frames of context on each side, hard cut. Each window runs
//
//   trunk: STFT planes of mid, side and their cross-spectrum -> 4 Down blocks -> + low band + wide magnitudes
//          -> 12 gated time blocks -> head, de-normalised by mean and std;
//   bass patch: the Flash decoder's low corner renders the trunk's latent below 375 Hz, its mid is compared with
//          the input's low mid spectrum, and a 3-layer conv1d adds a correction inside a 16-direction subspace.
//
// The decoder is borrowed, never copied: load() takes a loaded flash::AudioDecoder and the trunk graph reads its
// weight tensors (one shared GPU backend). Only the decoder's bottleneck, pre-split block and the lowest bins of
// each stream block run (NARROW below, the reference's crop). STFT features, the decoder render's iSTFT, its
// re-STFT and the subspace projection stay on the CPU in f32.

#include "backend.h"
#include "gguf-weights.h"
#include "audio-decoder.h"
#include "istft.h"
#include "../../vendor/pocketfft/pocketfft_hdronly.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <initializer_list>
#include <string>
#include <vector>

namespace flash {

struct Ms2Affine {
    ggml_tensor * w = nullptr, * b = nullptr;
};

struct Ms2Down {
    Ms2Affine down, norm1, conv, norm2, mix;
    int ft = 1, ff = 1;
};

struct Ms2TimeBlock {
    Ms2Affine pre, expand, conv, out;
    int dilation = 1;
};

struct Ms2Encoder {
    static constexpr int samples_per_frame = 1920;
    static constexpr int channels = 128;
    static constexpr int window = 96, context = 16;
    static constexpr int max_nodes = 4096;
    // Input bins kept by each decoder stream block in the low-band render (ms2_latent_encoder/decoder.py NARROW).
    static constexpr int narrow[7] = { 8, 12, 12, 12, 12, 16, 24 };
    static constexpr int low_bins = 32;  // render bins kept, below 375 Hz

    WeightCtx weights = {};
    BackendPair backends = {};
    ggml_backend_sched_t sched = nullptr, patch_sched = nullptr;
    const AudioDecoder * decoder = nullptr;

    Ms2Down joint[2], fuse[2];
    Ms2Affine proj_norm, proj, low, wide_norm, wide, head_norm, head, patch[3];
    Ms2TimeBlock seq[12];
    ggml_tensor * mean_t = nullptr, * std_t = nullptr;
    std::vector<float> mean, std, subspace;  // CPU copies; subspace [128][rank]
    int rank = 0;
    ISTFT istft = istft_new(4096, 480);

    ggml_context * ctx = nullptr, * patch_ctx = nullptr;
    ggml_cgraph * graph = nullptr, * patch_graph = nullptr;
    ggml_tensor * in_planes = nullptr, * in_low = nullptr, * in_wide = nullptr, * out_z = nullptr, * out_low = nullptr;
    ggml_tensor * in_feats = nullptr, * out_patch = nullptr;
    int graph_frames = 0, patch_frames = 0;
    bool logged[2] = { false, false };  // the trunk's and the patch's placement line, printed once

    Ms2Encoder() = default;
    Ms2Encoder(const Ms2Encoder &) = delete;
    Ms2Encoder & operator=(const Ms2Encoder &) = delete;

    ~Ms2Encoder() {
        if (sched) ggml_backend_sched_free(sched);
        if (patch_sched) ggml_backend_sched_free(patch_sched);
        if (ctx) ggml_free(ctx);
        if (patch_ctx) ggml_free(patch_ctx);
        wctx_free(&weights);
        if (backends.backend) backend_release(backends.backend, backends.cpu_backend);
    }

    bool load(const std::string & path, const AudioDecoder * dec, std::string & err);
    // patch = false: the trunk alone (parity checks).
    bool encode(const float * left, const float * right, int frames, std::vector<float> & result, std::string & err,
                bool patch = true);

  private:
    bool build(int frames, std::string & err);
    bool build_patch(int frames, std::string & err);
    bool run_window(const float * left, const float * right, int frames, bool patch, std::vector<float> & z,
                    std::string & err);
};

inline bool Ms2Encoder::load(const std::string & path, const AudioDecoder * dec, std::string & err) {
    if (!dec || !dec->output_w) {
        err = "MS2 needs the Flash decoder, install flash-decoder-f16";
        return false;
    }
    decoder = dec;
    GGUFModel gf = {};
    if (!gf_load(&gf, path.c_str())) {
        err = "cannot load latent encoder GGUF: " + path;
        return false;
    }
    const char * arch = gf_get_str(gf, "general.architecture");
    if (!arch || std::string(arch) != "flash-ms2-encoder") {
        gf_close(&gf);
        err = "unsupported latent encoder architecture: " + path;
        return false;
    }
    rank = (int) gf_get_u32(gf, "flash_ms2_encoder.subspace");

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
    auto vec = [&](const std::string & name, int width) { return tensor(name, GGML_TYPE_F32, { width }); };
    auto norm = [&](const std::string & name, int width) -> Ms2Affine {
        return { vec(name + ".weight", width), vec(name + ".bias", width) };
    };
    auto linear = [&](const std::string & name, int in, int out) -> Ms2Affine {
        return { tensor(name + ".weight", GGML_TYPE_F16, { in, out }), vec(name + ".bias", out) };
    };
    auto conv = [&](const std::string & name, int kf, int kt, int in, int out) -> Ms2Affine {
        return { tensor(name + ".weight", GGML_TYPE_F16, { kf, kt, in, out }), vec(name + ".bias", out) };
    };
    auto down = [&](const std::string & p, int in, int out, int ft, int ff) -> Ms2Down {
        return { conv(p + ".down", ff + 2, ft + 2, in, out), norm(p + ".local.0", out), conv(p + ".local.2", 3, 3, out, out),
                 norm(p + ".local.3", out), conv(p + ".local.5", 1, 1, out, out), ft, ff };
    };
    joint[0] = down("joint.0", 48, 96, 1, 4);
    joint[1] = down("joint.1", 96, 192, 1, 4);
    fuse[0] = down("fuse.0", 192, 192, 2, 2);
    fuse[1] = down("fuse.1", 192, 256, 2, 2);
    proj_norm = norm("proj.0", 2048);
    proj = linear("proj.1", 2048, 640);
    low = linear("low", 512, 640);
    wide_norm = norm("wide.0", 8192);
    wide = linear("wide.1", 8192, 640);
    constexpr int dilation[6] = { 1, 2, 4, 1, 2, 4 };
    for (int i = 0; i < 12; ++i) {
        const std::string p = (i < 6 ? "seq." : "seq2.") + std::to_string(i % 6);
        seq[i] = { norm(p + ".pre", 640), linear(p + ".expand", 640, 2560),
                   { tensor(p + ".conv.weight", GGML_TYPE_F16, { 5, 1, 1280 }), vec(p + ".conv.bias", 1280) },
                   linear(p + ".out", 1280, 640), dilation[i % 6] };
    }
    head_norm = norm("head.0", 640);
    head = linear("head.1", 640, channels);
    patch[0] = { tensor("bass_patch.0.weight", GGML_TYPE_F16, { 3, 960, 256 }), vec("bass_patch.0.bias", 256) };
    patch[1] = { tensor("bass_patch.2.weight", GGML_TYPE_F16, { 3, 256, 256 }), vec("bass_patch.2.bias", 256) };
    patch[2] = { tensor("bass_patch.4.weight", GGML_TYPE_F16, { 1, 256, channels }), vec("bass_patch.4.bias", channels) };
    mean_t = vec("mean", channels);
    std_t = vec("std", channels);
    ggml_tensor * subspace_t = tensor("subspace", GGML_TYPE_F32, { rank, channels });
    if (err.empty()) {
        auto host = [&](const ggml_tensor * t, std::vector<float> & out) {
            const int64_t idx = gguf_find_tensor(gf.gguf, ggml_get_name(t));
            const float * data = (const float *) (gf.mapping + gf.data_offset + gguf_get_tensor_offset(gf.gguf, idx));
            out.assign(data, data + ggml_nelements(t));
        };
        host(mean_t, mean);
        host(std_t, std);
        host(subspace_t, subspace);
        backends = backend_init("Flash-MS2Encoder");
        if (!backends.backend || !wctx_alloc(&weights, backends.backend)) {
            err = "cannot allocate latent encoder weights";
        } else {
            sched = backend_sched_new(backends, max_nodes);
            patch_sched = backend_sched_new(backends, 64);
        }
    }
    gf_close(&gf);
    return err.empty();
}

inline ggml_tensor * ms2_channel_bias(ggml_context * ctx, ggml_tensor * x, ggml_tensor * b) {
    return ggml_add(ctx, x, ggml_reshape_3d(ctx, b, 1, 1, b->ne[0]));
}

// x [frequency, time, channels]; kernel [kf, kt, in, out]. Frequency is the first axis, so it takes stride0.
inline ggml_tensor * ms2_conv(ggml_context * ctx, const Ms2Affine & c, ggml_tensor * x, int sf, int st, int pad) {
    return ms2_channel_bias(ctx, ggml_conv_2d_direct(ctx, c.w, x, sf, st, pad, pad, 1, 1), c.b);
}

// nn.GroupNorm(8, C): statistics over each group of channels, then the per-channel affine.
inline ggml_tensor * ms2_group_norm(ggml_context * ctx, ggml_tensor * x, const Ms2Affine & n) {
    x = ggml_mul(ctx, ggml_group_norm(ctx, x, 8, 1e-5f), ggml_reshape_3d(ctx, n.w, 1, 1, n.w->ne[0]));
    return ms2_channel_bias(ctx, x, n.b);
}

inline ggml_tensor * ms2_layer_norm(ggml_context * ctx, ggml_tensor * x, const Ms2Affine & n) {
    return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, 1e-5f), n.w), n.b);
}

inline ggml_tensor * ms2_linear(ggml_context * ctx, const Ms2Affine & l, ggml_tensor * x) {
    return ggml_add(ctx, ggml_mul_mat(ctx, l.w, x), l.b);
}

inline ggml_tensor * ms2_down(ggml_context * ctx, const Ms2Down & d, ggml_tensor * x) {
    x = ms2_conv(ctx, d.down, x, d.ff, d.ft, 1);
    ggml_tensor * h = ggml_silu(ctx, ms2_group_norm(ctx, x, d.norm1));
    h = ms2_conv(ctx, d.conv, h, 1, 1, 1);
    h = ggml_silu(ctx, ms2_group_norm(ctx, h, d.norm2));
    return ggml_add(ctx, x, ms2_conv(ctx, d.mix, h, 1, 1, 0));
}

// x [640, frames]: x + out(silu(depthwise 5-tap dilated conv over time of a) * b), a and b the halves of expand.
inline ggml_tensor * ms2_time_block(ggml_context * ctx, const Ms2TimeBlock & w, ggml_tensor * x) {
    const int64_t t = x->ne[1], d = 1280;
    ggml_tensor * e = ms2_linear(ctx, w.expand, ms2_layer_norm(ctx, x, w.pre));
    ggml_tensor * a = ggml_cont(ctx, ggml_transpose(ctx, ggml_view_2d(ctx, e, d, t, e->nb[1], 0)));  // [t, d]
    ggml_tensor * b = ggml_cont(ctx, ggml_view_2d(ctx, e, d, t, e->nb[1], d * e->nb[0]));
    a = ggml_conv_2d_dw_direct(ctx, ggml_reshape_4d(ctx, w.conv.w, 5, 1, 1, d), ggml_reshape_4d(ctx, a, t, 1, d, 1), 1, 1,
                               2 * w.dilation, 0, w.dilation, 1);
    a = ggml_add(ctx, ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, a, t, d))), w.conv.b);
    return ggml_add(ctx, x, ms2_linear(ctx, w.out, ggml_mul(ctx, ggml_silu(ctx, a), b)));
}

// Fail when a convolution or norm of this graph would run on the CPU next to a GPU backend.
inline bool ms2_check_placement(ggml_backend_sched_t sched, ggml_cgraph * graph, const BackendPair & bp, const char * what,
                                int frames, bool & logged, std::string & err) {
    if (!logged) {
        fprintf(stderr, "[MS2] %s graph: %d nodes, %d splits for %d frames\n", what, ggml_graph_n_nodes(graph),
                ggml_backend_sched_get_n_splits(sched), frames);
        logged = true;
    }
    if (!bp.has_gpu) return true;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        ggml_tensor * node = ggml_graph_node(graph, i);
        const bool watched = node->op == GGML_OP_CONV_2D || node->op == GGML_OP_CONV_2D_DW ||
                             node->op == GGML_OP_GROUP_NORM || node->op == GGML_OP_NORM;
        if (watched && ggml_backend_sched_get_tensor_backend(sched, node) != bp.backend) {
            err = std::string("latent encoder op ") + ggml_op_desc(node) + " fell back to the CPU";
            return false;
        }
    }
    return true;
}

inline bool Ms2Encoder::build(int frames, std::string & err) {
    ggml_backend_sched_reset(sched);
    if (ctx) ggml_free(ctx);
    graph_frames = 0;
    ctx = ggml_init({ max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false), nullptr, true });
    const int hops = 4 * frames;
    in_planes = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 512, hops, 48);
    in_low = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, frames);
    in_wide = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8192, frames);
    for (auto * input : { in_planes, in_low, in_wide }) ggml_set_input(input);

    // Trunk.
    ggml_tensor * h = in_planes;
    for (const auto & d : joint) h = ms2_down(ctx, d, h);
    for (const auto & d : fuse) h = ms2_down(ctx, d, h);  // [8, frames, 256]
    GGML_ASSERT(h->ne[0] == 8 && h->ne[1] == frames && h->ne[2] == 256);
    // Torch flattens (channel, frequency) per frame, frequency fastest.
    h = ggml_cont_2d(ctx, ggml_permute(ctx, h, 0, 2, 1, 3), h->ne[0] * h->ne[2], frames);
    ggml_tensor * x = ms2_linear(ctx, proj, ms2_layer_norm(ctx, h, proj_norm));
    x = ggml_add(ctx, x, ms2_linear(ctx, low, in_low));
    x = ggml_add(ctx, x, ms2_linear(ctx, wide, ms2_layer_norm(ctx, in_wide, wide_norm)));
    for (const auto & w : seq) x = ms2_time_block(ctx, w, x);
    x = ms2_linear(ctx, head, ms2_layer_norm(ctx, x, head_norm));
    out_z = ggml_add(ctx, ggml_mul(ctx, x, std_t), mean_t);  // [128, frames]
    ggml_set_output(out_z);

    // The decoder's low corner (decoder.py low_spectrum): bottleneck and pre-split block in full, then each stream
    // block on its lowest bins, as audio_decoder_build does for the full decode.
    const AudioDecoder & m = *decoder;
    ggml_tensor * shortcut = ggml_add(ctx, ggml_mul_mat(ctx, m.shortcut_w, out_z), m.shortcut_b);
    ggml_tensor * z = audio_decoder_snake(ctx, out_z, m.act_alpha, m.act_inverse_beta);
    z = ggml_add(ctx, ggml_mul_mat(ctx, m.conv1_w, z), m.conv1_b);
    z = audio_decoder_snake(ctx, z, m.act2_alpha, m.act2_inverse_beta);
    z = ggml_add(ctx, ggml_add(ctx, ggml_mul_mat(ctx, m.conv2_w, z), m.conv2_b), shortcut);
    z = ggml_reshape_3d(ctx, z, 8, z->ne[0] / 8, frames);
    z = ggml_cont(ctx, ggml_permute(ctx, z, 0, 2, 1, 3));  // [frequency, time, channels]
    z = audio_decoder_block(ctx, m.block[0], z);
    const int64_t half = z->ne[2] / 2;
    ggml_tensor * sides[2];
    for (int side = 0; side < 2; ++side) {
        ggml_tensor * y = ggml_cont(ctx, ggml_view_3d(ctx, z, z->ne[0], z->ne[1], half, z->nb[1], z->nb[2], side * half * z->nb[2]));
        for (int i = 1; i < 8; ++i) {
            const int bins = narrow[i - 1];
            if (y->ne[0] > bins) y = ggml_cont(ctx, ggml_view_3d(ctx, y, bins, y->ne[1], y->ne[2], y->nb[1], y->nb[2], 0));
            AudioDecoderBlock b = m.block[i];
            b.alpha = ggml_view_1d(ctx, b.alpha, bins, 0);
            b.inverse_beta = ggml_view_1d(ctx, b.inverse_beta, bins, 0);
            y = audio_decoder_block(ctx, b, y);
        }
        y = audio_decoder_bias(ctx, audio_decoder_conv(ctx, m.output_w, y, 3), m.output_b);  // [48, hops, 2]
        sides[side] = ggml_cont(ctx, ggml_view_3d(ctx, y, low_bins, y->ne[1], y->ne[2], y->nb[1], y->nb[2], 0));
    }
    out_low = ggml_scale(ctx, ggml_add(ctx, sides[0], sides[1]), 0.5f);  // mid: [32, hops, real/imaginary]
    ggml_set_output(out_low);

    graph = ggml_new_graph_custom(ctx, max_nodes, false);
    ggml_build_forward_expand(graph, out_z);
    ggml_build_forward_expand(graph, out_low);
    if (!ggml_backend_sched_alloc_graph(sched, graph)) {
        err = "cannot allocate latent encoder backend graph";
        return false;
    }
    if (!ms2_check_placement(sched, graph, backends, "trunk", frames, logged[0], err)) return false;
    graph_frames = frames;
    return true;
}

inline bool Ms2Encoder::build_patch(int frames, std::string & err) {
    ggml_backend_sched_reset(patch_sched);
    if (patch_ctx) ggml_free(patch_ctx);
    patch_frames = 0;
    patch_ctx = ggml_init({ 64 * ggml_tensor_overhead() + ggml_graph_overhead_custom(64, false), nullptr, true });
    // Conv1d over time: time is the first axis, the 960 feature channels the third.
    in_feats = ggml_new_tensor_3d(patch_ctx, GGML_TYPE_F32, frames, 1, 960);
    ggml_set_input(in_feats);
    ggml_tensor * h = in_feats;
    for (int i = 0; i < 3; ++i) {
        const ggml_tensor * w = patch[i].w;
        ggml_tensor * kernel = ggml_reshape_4d(patch_ctx, patch[i].w, w->ne[0], 1, w->ne[1], w->ne[2]);
        const int pad = (int) w->ne[0] / 2;
        h = ms2_channel_bias(patch_ctx, ggml_conv_2d_direct(patch_ctx, kernel, h, 1, 1, pad, 0, 1, 1), patch[i].b);
        if (i < 2) h = ggml_silu(patch_ctx, h);
    }
    out_patch = h;  // [frames, 1, 128]
    ggml_set_output(out_patch);
    patch_graph = ggml_new_graph_custom(patch_ctx, 64, false);
    ggml_build_forward_expand(patch_graph, out_patch);
    if (!ggml_backend_sched_alloc_graph(patch_sched, patch_graph)) {
        err = "cannot allocate latent encoder patch graph";
        return false;
    }
    if (!ms2_check_placement(patch_sched, patch_graph, backends, "patch", frames, logged[1], err)) return false;
    patch_frames = frames;
    return true;
}

// torch.stft(center=True, pad_mode='constant', periodic Hann) of one channel: frames 0..frames-1 (frame k centred on
// sample k * hop, zeros outside the signal), bins 0..bins-1, out[frame * bins + bin].
inline void ms2_stft(const float * x, int samples, int fft, int hop, int frames, int bins,
                     std::vector<std::complex<float>> & out) {
    const size_t fft_out = fft / 2 + 1;
    std::vector<float> hann(fft), in((size_t) frames * fft, 0.0f);
    for (int i = 0; i < fft; ++i) hann[i] = 0.5f - 0.5f * std::cos(i * (6.2831853071795864769f / fft));
    for (int k = 0; k < frames; ++k) {
        const int offset = k * hop - fft / 2;
        float * row = in.data() + (size_t) k * fft;
        for (int i = std::max(0, -offset); i < std::min(fft, samples - offset); ++i) row[i] = x[offset + i] * hann[i];
    }
    std::vector<std::complex<float>> spectrum((size_t) frames * fft_out);
    pocketfft::r2c({ (size_t) frames, (size_t) fft }, { fft * (ptrdiff_t) sizeof(float), sizeof(float) },
                   { (ptrdiff_t) (fft_out * sizeof(std::complex<float>)), sizeof(std::complex<float>) }, 1,
                   pocketfft::FORWARD, in.data(), spectrum.data(), 1.0f, 4);
    out.resize((size_t) frames * bins);
    for (int k = 0; k < frames; ++k) {
        std::copy_n(spectrum.begin() + k * fft_out, bins, out.begin() + (size_t) k * bins);
    }
}

// spectrum / (|spectrum| + eps)^power
inline std::complex<float> ms2_compress(std::complex<float> c, float eps, float power) {
    return c / std::pow(std::abs(c) + eps, power);
}

inline bool Ms2Encoder::run_window(const float * left, const float * right, int frames, bool apply_patch,
                                   std::vector<float> & z, std::string & err) {
    using C = std::complex<float>;
    const int samples = frames * samples_per_frame, hops = 4 * frames, bins = 2048;
    std::vector<float> mid(samples), side(samples);
    for (int i = 0; i < samples; ++i) {
        mid[i] = (left[i] + right[i]) * 0.5f;
        side[i] = (left[i] - right[i]) * 0.5f;
    }
    // Trunk inputs (model.py trunk). Spectra [hops][2048] of mid and side.
    std::vector<C> spec[2];
    ms2_stft(mid.data(), samples, 4096, 480, hops, bins, spec[0]);
    ms2_stft(side.data(), samples, 4096, 480, hops, bins, spec[1]);
    std::vector<float> planes((size_t) 48 * hops * 512), lows((size_t) frames * 512), wides((size_t) frames * 8192);
    const size_t plane = (size_t) hops * 512;
    for (int k = 0; k < hops; ++k) {
        const int j = k / 4, q = k % 4;
        for (int f = 0; f < bins; ++f) {
            float v[12];
            C unit[2];
            float mag[2];
            for (int ch = 0; ch < 2; ++ch) {
                const C s = spec[ch][(size_t) k * bins + f];
                mag[ch] = std::abs(s);
                const C comp = s / std::pow(mag[ch] + 1e-4f, 0.7f);
                unit[ch] = s / (mag[ch] + 1e-4f);
                C rel = 0.0f;
                if (k > 0) {
                    const C p = spec[ch][(size_t) (k - 1) * bins + f];
                    rel = unit[ch] * std::conj(p / (std::abs(p) + 1e-4f));
                }
                v[4 * ch + 0] = comp.real();
                v[4 * ch + 1] = comp.imag();
                v[4 * ch + 2] = rel.real();
                v[4 * ch + 3] = rel.imag();
                if (ch == 0 && f < 64) {
                    lows[(size_t) j * 512 + q * 128 + f * 2 + 0] = comp.real();
                    lows[(size_t) j * 512 + q * 128 + f * 2 + 1] = comp.imag();
                }
            }
            const C cross = unit[1] * std::conj(unit[0]);
            v[8] = cross.real();
            v[9] = cross.imag();
            v[10] = std::log((mag[1] + 1e-4f) / (mag[0] + 1e-4f)) / 4;
            v[11] = mag[1] / (mag[0] + mag[1] + 1e-4f);
            // [hops, 2048, 12] read as [hops, 512, 48]: channel (f % 4) * 12 + c, frequency f / 4.
            for (int c = 0; c < 12; ++c) planes[((f % 4) * 12 + c) * plane + (size_t) k * 512 + f / 4] = v[c];
        }
        for (int ch = 0; ch < 2; ++ch) {
            for (int i = 0; i < 1024; ++i) {
                const float a = std::pow(std::abs(spec[ch][(size_t) k * bins + 2 * i]) + 1e-4f, 0.3f);
                const float b = std::pow(std::abs(spec[ch][(size_t) k * bins + 2 * i + 1]) + 1e-4f, 0.3f);
                wides[(size_t) j * 8192 + ch * 4096 + q * 1024 + i] = (a + b) * 0.5f;
            }
        }
    }
    if (graph_frames != frames && !build(frames, err)) return false;
    ggml_backend_tensor_set(in_planes, planes.data(), 0, ggml_nbytes(in_planes));
    ggml_backend_tensor_set(in_low, lows.data(), 0, ggml_nbytes(in_low));
    ggml_backend_tensor_set(in_wide, wides.data(), 0, ggml_nbytes(in_wide));
    if (!backend_compute_ok(ggml_backend_sched_graph_compute(sched, graph))) {
        err = "latent encoder graph compute failed";
        return false;
    }
    z.resize((size_t) frames * channels);
    ggml_backend_tensor_get(out_z, z.data(), 0, ggml_nbytes(out_z));
    if (!apply_patch) return true;

    // The decoder's low mid as audio (decoder.py low_mid): its 32 bins in a zero spectrum with one extra zero hop,
    // then the iSTFT, as istft_center_true trims it.
    std::vector<float> rendered(ggml_nelements(out_low)), spectrum((size_t) 2 * bins * (hops + 1), 0.0f), low_mid(samples);
    ggml_backend_tensor_get(out_low, rendered.data(), 0, ggml_nbytes(out_low));
    for (int part = 0; part < 2; ++part) {
        for (int k = 0; k < hops; ++k) {
            std::copy_n(rendered.begin() + ((size_t) part * hops + k) * low_bins, low_bins,
                        spectrum.begin() + ((size_t) part * (hops + 1) + k) * bins);
        }
    }
    istft_run(istft, spectrum.data(), hops + 1, samples, low_mid.data(), 1);

    // Patch features (model.py patch_features), [960][frames], time fastest.
    std::vector<C> s, p, a, f;
    ms2_stft(mid.data(), samples, 4096, 480, hops, 16, s);
    ms2_stft(low_mid.data(), samples, 4096, 480, hops, 16, p);
    ms2_stft(mid.data(), samples, 16384, 1920, frames, 32, a);
    ms2_stft(mid.data(), samples, 2048, 120, 16 * frames, 7, f);
    std::vector<float> feats((size_t) 960 * frames);
    auto put = [&](int c, int j, C v) {
        feats[(size_t) c * frames + j] = v.real();
        feats[(size_t) (c + 1) * frames + j] = v.imag();
    };
    for (int j = 0; j < frames; ++j) {
        for (int c = 0; c < channels; ++c) {
            feats[(size_t) c * frames + j] = (z[(size_t) j * channels + c] - mean[c]) / std[c];
        }
        for (int q = 0; q < 4; ++q) {
            for (int b = 0; b < 16; ++b) {
                const C sv = s[(size_t) (4 * j + q) * 16 + b], pv = p[(size_t) (4 * j + q) * 16 + b];
                put(128 + q * 32 + b * 2, j, ms2_compress(sv, 1e-4f, 0.7f));
                const C diff = (sv - pv) / std::pow(1.0f + std::abs(sv) + std::abs(pv), 0.65f);
                put(832 + q * 32 + b * 2, j, 2.0f * diff);
            }
        }
        for (int b = 0; b < 32; ++b) {
            const C av = a[(size_t) j * 32 + b];
            const C rel = j > 0 ? (av / (std::abs(av) + 2.0f)) * std::conj(a[(size_t) (j - 1) * 32 + b] /
                                                                           (std::abs(a[(size_t) (j - 1) * 32 + b]) + 2.0f))
                                : C(0.0f);
            put(256 + b * 2, j, ms2_compress(av, 1e-4f, 0.7f));
            put(256 + 64 + b * 2, j, 3.0f * rel);
        }
        for (int h = 0; h < 16; ++h) {
            const int g = 16 * j + h;
            for (int b = 0; b < 7; ++b) {
                const C fv = f[(size_t) g * 7 + b];
                const C rel = g > 0 ? (fv / (std::abs(fv) + 1e-3f)) *
                                          std::conj(f[(size_t) (g - 1) * 7 + b] / (std::abs(f[(size_t) (g - 1) * 7 + b]) + 1e-3f))
                                    : C(0.0f);
                put(384 + h * 28 + b * 2, j, ms2_compress(fv, 1e-4f, 0.7f));
                put(384 + h * 28 + 14 + b * 2, j, rel);
            }
        }
    }
    if (patch_frames != frames && !build_patch(frames, err)) return false;
    ggml_backend_tensor_set(in_feats, feats.data(), 0, ggml_nbytes(in_feats));
    if (!backend_compute_ok(ggml_backend_sched_graph_compute(patch_sched, patch_graph))) {
        err = "latent encoder patch compute failed";
        return false;
    }
    std::vector<float> d((size_t) channels * frames);  // [128][frames]
    ggml_backend_tensor_get(out_patch, d.data(), 0, ggml_nbytes(out_patch));
    // z += ((d * std) S) S^T: the correction stays inside the subspace.
    std::vector<float> u(rank);
    for (int j = 0; j < frames; ++j) {
        std::fill(u.begin(), u.end(), 0.0f);
        for (int c = 0; c < channels; ++c) {
            const float v = d[(size_t) c * frames + j] * std[c];
            for (int r = 0; r < rank; ++r) u[r] += v * subspace[(size_t) c * rank + r];
        }
        for (int c = 0; c < channels; ++c) {
            float delta = 0.0f;
            for (int r = 0; r < rank; ++r) delta += u[r] * subspace[(size_t) c * rank + r];
            z[(size_t) j * channels + c] += delta;
        }
    }
    return true;
}

inline bool Ms2Encoder::encode(const float * left, const float * right, int frames, std::vector<float> & result,
                               std::string & err, bool apply_patch) {
    result.assign((size_t) frames * channels, 0.0f);
    std::vector<float> z;
    for (int s = 0; s < frames; s += window) {
        const int a = std::max(0, s - context), e = std::min(frames, s + window + context);
        if (!run_window(left + (size_t) a * samples_per_frame, right + (size_t) a * samples_per_frame, e - a, apply_patch, z,
                        err)) {
            return false;
        }
        const int keep = std::min(window, frames - s);
        std::copy_n(z.begin() + (size_t) (s - a) * channels, (size_t) keep * channels, result.begin() + (size_t) s * channels);
    }
    for (float v : result) {
        if (!std::isfinite(v)) {
            err = "latent encoder produced a non-finite value";
            return false;
        }
    }
    return true;
}

}  // namespace flash
