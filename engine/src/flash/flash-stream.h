#pragma once
// Streaming render for ACE Music v1 Flash. The Timeline is a port of acemusic/timeline.py
// (fixed windows) and StreamAudio of the window loop in acemusic/pipeline.py, from
// github.com/ACE-Music/ACE-Music-V1-Flash at dd00bae, Apache License 2.0.
//
// Each DiT window is 768 latent frames: the last 256 of the previous window (the last `redo`
// of them denoised again, the rest held) plus 512 new ones. Audio up to 256 frames before a
// window's end is final; the rest waits for the next window and is crossfaded into it.

#include "audio-decoder.h"
#include "dit-generate.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <vector>

namespace flash {

constexpr int stream_context = 256, stream_window = 768, stream_samples_per_frame = 1920;

struct StreamWindow {
    int  start = 0, end = 0, overlap = 0, redo = 0;
    bool final = false;

    // Absolute sample boundary safe to publish before the next window arrives.
    int64_t stable_end() const {
        return (int64_t) (final ? end : std::max(0, end - stream_context)) * stream_samples_per_frame;
    }
};

// Interleaved stereo PCM is published once, in order; the unstable tail of each window is kept
// and faded into the next one.
class Timeline {
public:
    explicit Timeline(int redo) : redo(redo) {}

    std::vector<float> latent;  // [frames, 128], every accepted frame
    int64_t            committed = 0;

    // The next window once its tokens exist, or the last one once the tokens are closed.
    bool next(int available, bool closed, StreamWindow & w) const {
        const int previous = (int) (latent.size() / 128);
        if (available <= previous) return false;
        const int overlap = std::min(previous, stream_context);
        const int target  = previous - overlap + stream_window;
        if (!closed && available < target) return false;
        w.start   = previous - overlap;
        w.end     = std::min(available, target);
        w.overlap = overlap;
        w.redo    = std::min(overlap, redo);
        w.final   = closed && w.end == available;
        return true;
    }

    std::vector<float> reference(const StreamWindow & w) const {
        return { latent.begin() + (size_t) w.start * 128, latent.begin() + (size_t) (w.start + w.overlap) * 128 };
    }

    // The window's first sample still to publish, counted from the window's first frame.
    int64_t pcm_start(const StreamWindow & w) const { return committed - (int64_t) w.start * stream_samples_per_frame; }

    // Take the window's latent, then feed its samples from pcm_start() on through publish().
    void begin(const StreamWindow & w, const std::vector<float> & window_latent) {
        const int64_t length = (int64_t) (w.end - w.start) * stream_samples_per_frame - pcm_start(w);
        window               = w;
        fade                 = std::min<int64_t>((int64_t) pending.size() / 2, length);
        position             = 0;
        latent.resize((size_t) w.start * 128);
        latent.insert(latent.end(), window_latent.begin(), window_latent.end());
        next_pending.clear();
    }

    // Blend the next decoded samples over the saved tail and return the part that is now final.
    std::vector<float> publish(const float * pcm, int64_t samples) {
        std::vector<float> out;
        const double       step = fade > 1 ? 1.0 / (double) (fade - 1) : 0.0;  // np.linspace(0, 1, fade)
        for (int64_t i = 0; i < samples; i++, position++) {
            float left = pcm[i * 2], right = pcm[i * 2 + 1];
            if (position < fade) {
                const float weight = position == fade - 1 && fade > 1 ? 1.0f : (float) ((double) position * step);
                left  = (1 - weight) * pending[position * 2] + weight * left;
                right = (1 - weight) * pending[position * 2 + 1] + weight * right;
            }
            auto & to = committed < window.stable_end() ? out : next_pending;
            to.push_back(left);
            to.push_back(right);
            if (&to == &out) committed++;
        }
        return out;
    }

    void end() {
        pending.swap(next_pending);
        next_pending.clear();
    }

    // Release the saved tail once no window follows.
    std::vector<float> finish() {
        committed += (int64_t) pending.size() / 2;
        return std::move(pending);
    }

private:
    int                redo;
    StreamWindow       window;
    int64_t            fade = 0, position = 0;
    std::vector<float> pending, next_pending;
};

// Renders the windows the music tokens allow, as the tokens arrive.
struct StreamAudio {
    Dit *          dit;
    AudioDecoder * decoder;
    DitRequest     base;  // conditions, seed and solver; every window uses the song's seed
    Timeline       timeline;
    std::function<void(const std::vector<float> &)>                         emit;  // final interleaved samples
    std::function<void()>                                                   check_cancel;
    std::function<void(const StreamWindow &, const std::vector<float> &)> on_window;  // optional

    // `closed`: no more tokens will come, so render the short last window and the saved tail.
    void feed(const std::vector<int32_t> & music, bool closed) {
        StreamWindow w;
        while (timeline.next((int) music.size(), closed, w)) {
            check_cancel();
            const auto started   = std::chrono::steady_clock::now();
            DitRequest request   = base;
            request.music_tokens.assign(music.begin() + w.start, music.begin() + w.end);
            request.reference    = timeline.reference(w);
            request.redo         = w.redo;
            request.full_context = false;
            request.check_cancel = check_cancel;  // a long solver can take hundreds of forwards
            const auto latent    = dit_generate(dit, request);
            if (!std::all_of(latent.begin(), latent.end(), [](float v) { return std::isfinite(v); })) {
                throw std::runtime_error("Flash DiT returned non-finite latents");
            }
            if (on_window) on_window(w, latent);
            const auto denoised = std::chrono::steady_clock::now();
            const int     frames = w.end - w.start;
            const int64_t total  = (int64_t) frames * decoder->samples_per_latent;
            int64_t       at     = timeline.pcm_start(w);
            timeline.begin(w, latent);
            while (at < total) {
                check_cancel();
                const auto piece = audio_decoder_decode(decoder, latent.data(), frames, at, true);
                if (piece.empty()) throw std::runtime_error("Flash decoder returned no audio");
                if (!std::all_of(piece.begin(), piece.end(), [](float v) { return std::isfinite(v); })) {
                    throw std::runtime_error("Flash decoder returned non-finite audio");
                }
                const auto out = timeline.publish(piece.data(), (int64_t) piece.size() / 2);
                if (!out.empty()) emit(out);
                at += (int64_t) piece.size() / 2;
            }
            timeline.end();
            using seconds = std::chrono::duration<double>;
            fprintf(stderr, "[Flash] window %d-%d: DiT %.2f s, decode %.2f s, %.2f s of audio final\n", w.start, w.end,
                    seconds(denoised - started).count(), seconds(std::chrono::steady_clock::now() - denoised).count(),
                    (double) timeline.committed / 48000);
        }
        if (closed) {
            const auto tail = timeline.finish();
            if (!tail.empty()) emit(tail);
        }
    }
};

}  // namespace flash
