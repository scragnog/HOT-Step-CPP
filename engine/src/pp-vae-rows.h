#pragma once
// pp-vae-rows.h: the PP-VAE round trip over the batch rows that asked for it
//
// The VAE calls come in as functions, so which rows are touched and what a
// failure does can be tested without models (tests/test-pp-vae-rows.cpp).
// ops_pp_vae_reencode is the caller.

#include "pipeline-synth.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

struct PpVaeLatents {
    std::vector<float> data;   // [T, 64]
    int                T = 0;  // 0 = this row is left alone
};

static void pp_vae_rms(const float * samples, int n_samples, float * rms_out, float * peak_out) {
    // Planar stereo: [L0..LN, R0..RN], n_samples per channel
    double sum_sq = 0.0;
    float  peak   = 0.0f;
    int    total  = n_samples * 2;  // both channels
    for (int i = 0; i < total; i++) {
        float v = samples[i];
        sum_sq += (double) v * v;
        float av = fabsf(v);
        if (av > peak) {
            peak = av;
        }
    }
    *rms_out  = (float) sqrt(sum_sq / (double) total);
    *peak_out = peak;
}

// Runs the whole pass. Its scratch buffers throw when host memory runs out, and the
// worker thread that runs the job would end the engine on that.
template <class Pass> static int pp_vae_guard(Pass pass) {
    try {
        return pass();
    } catch (const std::bad_alloc &) {
        fprintf(stderr, "[PP-VAE] ERROR: out of host memory\n");
        return -1;
    }
}

// encode(pcm interleaved, T_audio, latents, max_T) returns the latent frames, <= 0 on failure.
// A row with no audio (its own decode failed earlier) is skipped.
template <class Encode>
static bool pp_vae_encode_rows(const std::vector<char> &   rows,
                               const AceAudio *            out,
                               std::vector<PpVaeLatents> & latents,
                               Encode                      encode) {
    latents.assign(rows.size(), {});
    for (size_t b = 0; b < rows.size(); b++) {
        if (!rows[b] || !out[b].samples || out[b].n_samples <= 0) {
            continue;
        }
        const int          T_audio = out[b].n_samples;
        const int          max_T   = (T_audio / 1920) + 64;
        std::vector<float> interleaved((size_t) T_audio * 2);
        for (int i = 0; i < T_audio; i++) {
            interleaved[(size_t) i * 2 + 0] = out[b].samples[i];
            interleaved[(size_t) i * 2 + 1] = out[b].samples[T_audio + i];
        }
        latents[b].data.resize((size_t) max_T * 64);
        latents[b].T = encode(interleaved.data(), T_audio, latents[b].data.data(), max_T);
        if (latents[b].T <= 0) {
            fprintf(stderr, "[PP-VAE Batch%d] ERROR: encode failed\n", (int) b);
            return false;
        }
    }
    return true;
}

// decode(latents, T, pcm planar, T_max) returns the samples per channel, <= 0 on failure.
// Each decoded row replaces its audio at the input's RMS, capped at the input's peak.
// On failure the row keeps the audio it had.
template <class Decode>
static bool pp_vae_decode_rows(const std::vector<PpVaeLatents> & latents,
                               AceAudio *                        out,
                               Decode                            decode,
                               void * (*alloc)(size_t) = malloc) {
    for (size_t b = 0; b < latents.size(); b++) {
        if (latents[b].T <= 0) {
            continue;
        }
        const int          T_max = latents[b].T * 1920;
        std::vector<float> audio((size_t) T_max * 2);
        const int          T_audio = decode(latents[b].data.data(), latents[b].T, audio.data(), T_max);
        if (T_audio <= 0) {
            fprintf(stderr, "[PP-VAE Batch%d] ERROR: decode failed\n", (int) b);
            return false;
        }

        float in_rms, in_peak, out_rms, out_peak;
        pp_vae_rms(out[b].samples, out[b].n_samples, &in_rms, &in_peak);
        pp_vae_rms(audio.data(), T_audio, &out_rms, &out_peak);
        float gain = 1.0f;
        if (out_rms > 1e-8f) {
            gain = in_rms / out_rms;
            if (out_peak * gain > in_peak + 0.01f) {
                gain = in_peak / (out_peak + 1e-8f);
            }
        }

        const size_t n_total = (size_t) T_audio * 2;
        float *      samples = (float *) alloc(n_total * sizeof(float));
        if (!samples) {
            fprintf(stderr, "[PP-VAE Batch%d] ERROR: OOM allocating output (%zu samples)\n", (int) b, n_total);
            return false;
        }
        for (size_t i = 0; i < n_total; i++) {
            samples[i] = audio[i] * gain;
        }
        free(out[b].samples);
        out[b].samples   = samples;
        out[b].n_samples = T_audio;
        fprintf(stderr, "[PP-VAE Batch%d] OK: gain=%.3f (in_rms=%.4f, out_rms=%.4f, in_peak=%.4f, out_peak=%.4f)\n",
                (int) b, gain, in_rms, out_rms, in_peak, out_peak);
    }
    return true;
}
