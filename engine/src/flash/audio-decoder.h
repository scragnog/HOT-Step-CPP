#pragma once
// Ported from ACE Music v1 Flash (github.com/ACE-Music/ACE-Music-V1-Flash), src/cpp/src/audio-decoder.h
// at dd00bae, Apache License 2.0 (the upstream code derives from acestep.cpp, MIT). HOT-Step
// changes: engine include paths and the flash namespace.
// audio-decoder.h: latent frames to 48 kHz stereo PCM
//
// The same model as backend/pytorch/audio_decoder.py and backend/mlx/audio_decoder.py:
// a 1-D bottleneck, a pre-split block, seven upsampling blocks run once for the left and
// once for the right channel, a 7x7 output convolution that predicts the real and imaginary
// spectrum, and an inverse STFT.
//
// Tensor layout is [frequency, time, channels]: frequency is the fastest index, as in the
// reference's (batch, channels, time, frequency). Every 2-D layer is a plain convolution;
// convert/convert_audio_decoder.py rewrites the transposed convolutions into that form (one
// output channel per phase) and depth_to_space below interleaves the phases.

#include <string>  // ../backend.h uses std::wstring on Windows without including it
#include "../backend.h"
#include "../gguf-weights.h"
#include "istft.h"

#include <chrono>
#include <string>
#include <vector>

namespace flash {

// (time stride, frequency stride) of the pre-split block and the seven stream blocks.
static const int AUDIO_DECODER_STRIDES[8][2] = {
    { 1, 1 },
    { 2, 2 },
    { 2, 2 },
    { 1, 2 },
    { 1, 2 },
    { 1, 4 },
    { 1, 2 },
    { 1, 2 }
};

struct AudioDecoderBlock {
    struct ggml_tensor * alpha, *inverse_beta;  // Snake factors, one per frequency bin
    struct ggml_tensor * conv1_w, *conv1_b;
    struct ggml_tensor * upsample_w;            // one output channel per phase, 2 taps on a strided axis
    struct ggml_tensor * shortcut_w;            // 1x1 projection
    struct ggml_tensor * bias;                  // upsampling bias + projection bias
    int                  stride_time, stride_freq;
};

struct AudioDecoder {
    // Bottleneck: Snake, 1x1, Snake, 1x1, plus a 1x1 shortcut.
    struct ggml_tensor *act_alpha, *act_inverse_beta, *act2_alpha, *act2_inverse_beta;
    struct ggml_tensor *conv1_w, *conv1_b, *conv2_w, *conv2_b, *shortcut_w, *shortcut_b;
    AudioDecoderBlock   block[8];
    struct ggml_tensor *output_w, *output_b;

    int latent_channels, width, chunk, overlap, samples_per_latent;

    BackendPair          backends;
    ggml_backend_sched_t sched;
    WeightCtx            weights;
    ISTFT                istft;

    // The graph of one chunk length, rebuilt when the length changes (the last chunk of a
    // short input).
    struct ggml_context * graph_ctx;
    std::vector<uint8_t>  graph_memory;
    struct ggml_cgraph *  graph;
    struct ggml_tensor *  input, *left, *right;
    int                   graph_frames;
    std::vector<float>    spectrum;

    double seconds_graph, seconds_istft;  // time spent since load
};

static void audio_decoder_load(AudioDecoder * m, const char * path) {
    GGUFModel gf = {};
    if (!gf_load(&gf, path)) {
        fprintf(stderr, "[AudioDecoder] FATAL: cannot load %s\n", path);
        exit(1);
    }
    m->latent_channels    = (int) gf_get_u32(gf, "audio_decoder.latent_channels");
    m->width              = (int) gf_get_u32(gf, "audio_decoder.width");
    m->chunk              = (int) gf_get_u32(gf, "audio_decoder.chunk_frames");
    m->overlap            = (int) gf_get_u32(gf, "audio_decoder.chunk_overlap");
    m->samples_per_latent = (int) gf_get_u32(gf, "audio_decoder.samples_per_latent");
    m->istft =
        istft_new((int) gf_get_u32(gf, "audio_decoder.fft_size"), (int) gf_get_u32(gf, "audio_decoder.hop_size"));

    m->backends = backend_init("AudioDecoder");
    m->sched    = backend_sched_new(m->backends, 4096);
    wctx_init(&m->weights, 128);
    auto load = [&](const std::string & name) {
        return gf_load_tensor(&m->weights, gf, name);
    };

    m->act_alpha         = load("bottleneck.act.alpha");
    m->act_inverse_beta  = load("bottleneck.act.inverse_beta");
    m->act2_alpha        = load("bottleneck.act2.alpha");
    m->act2_inverse_beta = load("bottleneck.act2.inverse_beta");
    m->conv1_w           = load("bottleneck.conv1.weight");
    m->conv1_b           = load("bottleneck.conv1.bias");
    m->conv2_w           = load("bottleneck.conv2.weight");
    m->conv2_b           = load("bottleneck.conv2.bias");
    m->shortcut_w        = load("bottleneck.shortcut.weight");
    m->shortcut_b        = load("bottleneck.shortcut.bias");
    for (int i = 0; i < 8; i++) {
        AudioDecoderBlock & b = m->block[i];
        std::string         p = "block." + std::to_string(i);
        b.alpha               = load(p + ".alpha");
        b.inverse_beta        = load(p + ".inverse_beta");
        b.conv1_w             = load(p + ".conv1.weight");
        b.conv1_b             = load(p + ".conv1.bias");
        b.upsample_w          = load(p + ".upsample.weight");
        b.shortcut_w          = load(p + ".shortcut.weight");
        b.bias                = load(p + ".bias");
        b.stride_time         = AUDIO_DECODER_STRIDES[i][0];
        b.stride_freq         = AUDIO_DECODER_STRIDES[i][1];
    }
    m->output_w = load("output.weight");
    m->output_b = load("output.bias");
    if (!wctx_alloc(&m->weights, m->backends.backend)) {
        exit(1);
    }
    gf_close(&gf);

    m->graph_ctx     = NULL;
    m->graph_frames  = 0;
    m->seconds_graph = m->seconds_istft = 0.0;
}

// snake(x) = x + inverse_beta * sin(x * alpha)^2, the factors along the first axis.
static struct ggml_tensor * audio_decoder_snake(struct ggml_context * ctx,
                                                struct ggml_tensor *  x,
                                                struct ggml_tensor *  alpha,
                                                struct ggml_tensor *  inverse_beta) {
    struct ggml_tensor * wave = ggml_sin(ctx, ggml_mul(ctx, x, alpha));
    return ggml_add(ctx, x, ggml_mul(ctx, ggml_sqr(ctx, wave), inverse_beta));
}

// x: [frequency, time, channels], kernel: [k, k, in, out], stride 1.
static struct ggml_tensor * audio_decoder_conv(struct ggml_context * ctx,
                                               struct ggml_tensor *  kernel,
                                               struct ggml_tensor *  x,
                                               int                   padding) {
    struct ggml_tensor * y = ggml_conv_2d_direct(ctx, kernel, ggml_reshape_4d(ctx, x, x->ne[0], x->ne[1], x->ne[2], 1),
                                                 1, 1, padding, padding, 1, 1);
    return ggml_reshape_3d(ctx, y, y->ne[0], y->ne[1], y->ne[2]);
}

static struct ggml_tensor * audio_decoder_bias(struct ggml_context * ctx,
                                               struct ggml_tensor *  x,
                                               struct ggml_tensor *  b) {
    return ggml_add(ctx, x, ggml_reshape_3d(ctx, b, 1, 1, b->ne[0]));
}

// Interleave phase channels: channel freq_slot + stride_freq * (time_slot + stride_time * c)
// of [frequency, time, phases * channels] goes to position
// (frequency * stride_freq + freq_slot, time * stride_time + time_slot, c).
static struct ggml_tensor * audio_decoder_depth_to_space(struct ggml_context * ctx,
                                                         struct ggml_tensor *  y,
                                                         int                   stride_time,
                                                         int                   stride_freq) {
    if (stride_freq > 1) {
        y = ggml_reshape_4d(ctx, y, y->ne[0], y->ne[1], stride_freq, y->ne[2] / stride_freq);
        y = ggml_cont(ctx, ggml_permute(ctx, y, 1, 2, 0, 3));  // [slot, frequency, time, rest]
        y = ggml_reshape_3d(ctx, y, y->ne[0] * y->ne[1], y->ne[2], y->ne[3]);
    }
    if (stride_time > 1) {
        y = ggml_reshape_4d(ctx, y, y->ne[0], y->ne[1], stride_time, y->ne[2] / stride_time);
        y = ggml_cont(ctx, ggml_permute(ctx, y, 0, 2, 1, 3));  // [frequency, slot, time, channels]
        y = ggml_reshape_3d(ctx, y, y->ne[0], y->ne[1] * y->ne[2], y->ne[3]);
    }
    return y;
}

static struct ggml_tensor * audio_decoder_block(struct ggml_context *     ctx,
                                                const AudioDecoderBlock & b,
                                                struct ggml_tensor *      x) {
    const int64_t        frequency = x->ne[0] * b.stride_freq, time = x->ne[1] * b.stride_time;
    // Shortcut: the 1x1 projection, then nearest upsampling (the two commute).
    struct ggml_tensor * shortcut = audio_decoder_conv(ctx, b.shortcut_w, x, 0);
    if (b.stride_freq > 1 || b.stride_time > 1) {
        shortcut = ggml_interpolate(ctx, shortcut, frequency, time, shortcut->ne[2], 1, GGML_SCALE_MODE_NEAREST);
    }
    struct ggml_tensor * h = audio_decoder_snake(ctx, x, b.alpha, b.inverse_beta);
    h                      = audio_decoder_bias(ctx, audio_decoder_conv(ctx, b.conv1_w, h, 1), b.conv1_b);
    h                      = audio_decoder_snake(ctx, h, b.alpha, b.inverse_beta);
    // Upsampling: on a strided axis the kernel has 2 taps and the output one extra position.
    // After the interleave, output position u is at u + stride / 2 (see the converter).
    h                      = audio_decoder_conv(ctx, b.upsample_w, h, 1);
    h                      = audio_decoder_depth_to_space(ctx, h, b.stride_time, b.stride_freq);
    if (b.stride_freq > 1 || b.stride_time > 1) {
        const size_t offset = (b.stride_freq > 1 ? b.stride_freq / 2 : 0) * h->nb[0] +
                              (b.stride_time > 1 ? b.stride_time / 2 : 0) * h->nb[1];
        h = ggml_view_3d(ctx, h, frequency, time, h->ne[2], h->nb[1], h->nb[2], offset);
    }
    return audio_decoder_bias(ctx, ggml_add(ctx, h, shortcut), b.bias);
}

static void audio_decoder_build(AudioDecoder * m, int frames) {
    if (m->graph_ctx) {
        ggml_backend_sched_reset(m->sched);
        ggml_free(m->graph_ctx);
    }
    m->graph_memory.resize(ggml_tensor_overhead() * 1024 + ggml_graph_overhead_custom(4096, false));
    struct ggml_init_params params = { m->graph_memory.size(), m->graph_memory.data(), true };
    struct ggml_context *   ctx    = ggml_init(params);

    // Latent rows are frames: [channels, frames] with the channel fastest, as numpy stores it.
    m->input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m->latent_channels, frames);
    ggml_set_input(m->input);

    struct ggml_tensor * shortcut = ggml_add(ctx, ggml_mul_mat(ctx, m->shortcut_w, m->input), m->shortcut_b);
    struct ggml_tensor * z        = audio_decoder_snake(ctx, m->input, m->act_alpha, m->act_inverse_beta);
    z                             = ggml_add(ctx, ggml_mul_mat(ctx, m->conv1_w, z), m->conv1_b);
    z                             = audio_decoder_snake(ctx, z, m->act2_alpha, m->act2_inverse_beta);
    z                             = ggml_add(ctx, ggml_mul_mat(ctx, m->conv2_w, z), m->conv2_b);
    z                             = ggml_add(ctx, z, shortcut);  // [64 * width, frames]

    // Bottleneck channel c * 8 + f is frequency bin f of 2-D channel c.
    const int bins = 8;
    z              = ggml_reshape_3d(ctx, z, bins, z->ne[0] / bins, frames);
    z              = ggml_cont(ctx, ggml_permute(ctx, z, 0, 2, 1, 3));  // [frequency, time, channels]
    z              = audio_decoder_block(ctx, m->block[0], z);

    // The first half of the channels continues as the left stream, the second as the right.
    const int64_t        half      = z->ne[2] / 2;
    struct ggml_tensor * stream[2] = {
        ggml_cont(ctx, ggml_view_3d(ctx, z, z->ne[0], z->ne[1], half, z->nb[1], z->nb[2], 0)),
        ggml_cont(ctx, ggml_view_3d(ctx, z, z->ne[0], z->ne[1], half, z->nb[1], z->nb[2], (size_t) half * z->nb[2])),
    };
    for (int side = 0; side < 2; side++) {
        struct ggml_tensor * y = stream[side];
        for (int i = 1; i < 8; i++) {
            y = audio_decoder_block(ctx, m->block[i], y);
        }
        y = audio_decoder_bias(ctx, audio_decoder_conv(ctx, m->output_w, y, 3), m->output_b);
        ggml_set_output(y);
        stream[side] = y;  // [fft_size / 2, 4 * frames, 2]: real and imaginary
    }
    m->left  = stream[0];
    m->right = stream[1];

    m->graph = ggml_new_graph_custom(ctx, 4096, false);
    ggml_build_forward_expand(m->graph, m->left);
    ggml_build_forward_expand(m->graph, m->right);
    if (!ggml_backend_sched_alloc_graph(m->sched, m->graph)) {
        fprintf(stderr, "[AudioDecoder] FATAL: graph allocation failed for %d frames\n", frames);
        exit(1);
    }
    m->graph_ctx    = ctx;
    m->graph_frames = frames;
    fprintf(stderr, "[AudioDecoder] graph: %d nodes for %d frames\n", ggml_graph_n_nodes(m->graph), frames);
}

// One chunk: `frames` rows of latent to frames * samples_per_latent interleaved stereo samples.
static void audio_decoder_chunk(AudioDecoder * m, const float * latent, int frames, float * pcm) {
    using clock = std::chrono::steady_clock;
    if (m->graph_frames != frames) {
        audio_decoder_build(m, frames);
    }
    auto started = clock::now();
    ggml_backend_tensor_set(m->input, latent, 0, (size_t) frames * m->latent_channels * sizeof(float));
    if (!backend_compute_ok(ggml_backend_sched_graph_compute(m->sched, m->graph))) {
        fprintf(stderr, "[AudioDecoder] FATAL: compute failed for %d frames\n", frames);
        exit(1);
    }
    const int samples = frames * m->samples_per_latent;
    m->spectrum.resize(ggml_nelements(m->left));
    struct ggml_tensor * sides[2] = { m->left, m->right };
    for (int side = 0; side < 2; side++) {
        // Reading the output waits for the device to finish the graph.
        ggml_backend_tensor_get(sides[side], m->spectrum.data(), 0, ggml_nbytes(sides[side]));
        auto computed = clock::now();
        m->seconds_graph += std::chrono::duration<double>(computed - started).count();
        istft_run(m->istft, m->spectrum.data(), (int) sides[side]->ne[1], samples, pcm + side, 2);
        started = clock::now();
        m->seconds_istft += std::chrono::duration<double>(started - computed).count();
    }
}

// Decode the samples from `start_sample` on, as consecutive pieces. Chunks overlap by
// `overlap` frames; a chunk owns its samples up to the middle of the overlap with the next
// one, and the last chunk is aligned to the end of the input. `first_piece_only` stops after
// the first piece, which streaming publishes while the rest is still decoding.
static std::vector<float> audio_decoder_decode(AudioDecoder * m,
                                               const float *  latent,
                                               int            total,
                                               int64_t        start_sample,
                                               bool           first_piece_only) {
    const int64_t      spl      = m->samples_per_latent;
    const int          last     = total > m->chunk ? total - m->chunk : 0;
    const int          step     = m->chunk - m->overlap;
    int64_t            position = start_sample;
    std::vector<float> pcm, piece;
    if (start_sample == total * spl) {
        return pcm;
    }
    for (int start = 0;; start += step) {
        if (start > last) {
            start = last;
        }
        const int end        = start + m->chunk < total ? start + m->chunk : total;
        const int stable_end = start == last ? end : end - m->overlap / 2;
        if (stable_end * spl > position) {
            piece.resize((size_t) (end - start) * spl * 2);
            audio_decoder_chunk(m, latent + (size_t) start * m->latent_channels, end - start, piece.data());
            pcm.insert(pcm.end(), piece.begin() + (position - start * spl) * 2,
                       piece.begin() + (stable_end - start) * spl * 2);
            position = stable_end * spl;
            if (first_piece_only) {
                break;
            }
        }
        if (start == last) {
            break;
        }
    }
    return pcm;
}

static void audio_decoder_free(AudioDecoder * m) {
    if (m->graph_ctx) {
        ggml_free(m->graph_ctx);
    }
    ggml_backend_sched_free(m->sched);
    wctx_free(&m->weights);
    backend_release(m->backends.backend, m->backends.cpu_backend);
}

}  // namespace flash
