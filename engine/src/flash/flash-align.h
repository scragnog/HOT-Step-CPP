#pragma once
// Lyric timing (request field get_lrc): when each lyric line is sung, read from the attention the LM paid
// to the lyric while it wrote the music. No second pass: flash_lm_track (lm.h) keeps one head's queries as
// the tokens are sampled, and the keys are in the cache already. The DiT was measured too and none of its
// 48 full-attention heads follows the lyric.
//
// The constants come from seven songs and were checked on seven others, against vocal-stem CTC and Whisper
// onsets where the two agree: median line error 0.07 s, worst song 0.16 s.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace flash {

constexpr float align_lead = 0.54f;   // seconds from the head reaching a line to its first sound
constexpr float align_voice = 0.4f;   // the head's attention on the lyric, averaged over align_window, while a line is sung
constexpr int align_window = 5;       // frames
constexpr int align_pause = 50;       // frames: a silence this long after a glance this short means the line had not begun

// `tokens`: the lyric's text, token by token. `attention`: [frames][tokens] at 25 frames a second, each row
// the head's softmax over everything before that frame, so its sum is the lyric's share. Returns LRC text
// with the [section] tags as lines, or "" when there is nothing to time. Lines the song does not sing are
// left out: those it ends without reaching, and those whose share never rises.
static std::string align_lrc(const std::vector<std::string> & tokens, const std::vector<float> & attention) {
    const int n = (int) tokens.size(), frames = n ? (int) (attention.size() / n) : 0;
    if (!n || !frames) return {};

    // The cheapest reading order: every frame stays on its token or moves on by one, ending anywhere.
    std::vector<double> cost(n, 1e30);
    std::vector<uint8_t> moved((size_t) frames * n);
    std::vector<float> share(frames);
    for (int f = 0; f < frames; ++f) {
        const float * row = attention.data() + (size_t) f * n;
        for (int t = 0; t < n; ++t) share[f] += row[t];
        if (!std::isfinite(share[f])) return {};
        for (int t = n - 1; t >= 0; --t) {
            if (f == 0) cost[t] = t ? 1e30 : 0;
            else if (t && cost[t - 1] < cost[t]) cost[t] = cost[t - 1], moved[(size_t) f * n + t] = 1;
            cost[t] -= std::log(row[t] / std::max(share[f], 1e-12f) + 1e-9);
        }
    }
    const int last = (int) (std::min_element(cost.begin(), cost.end()) - cost.begin());
    std::vector<int> onset(n, frames);
    for (int f = frames - 1, t = last; f >= 0; --f) {
        onset[t] = f;
        t -= moved[(size_t) f * n + t];
    }

    struct Line { int token; std::string text; };
    std::vector<Line> lines(1);
    for (int t = 0; t < n; ++t) {
        for (const char ch : tokens[t]) {
            if (ch == '\n') {
                if (!lines.back().text.empty()) lines.emplace_back();
                continue;
            }
            if (lines.back().text.empty()) lines.back().token = t;
            lines.back().text += ch;
        }
    }
    if (lines.back().text.empty()) lines.pop_back();

    std::string lrc;
    for (size_t i = 0; i < lines.size() && lines[i].token <= last; ++i) {
        const bool tag = lines[i].text.front() == '[' && lines[i].text.back() == ']';
        int frame = onset[lines[i].token];
        if (!tag) {
            // The path moves on to a line during the pause before it; the singing starts where the share rises.
            // Before a long instrumental the head may glance at the next line first, so while the path is still
            // on the line's first token, a rise after a long silence starts it afresh.
            const int next = i + 1 < lines.size() ? onset[lines[i + 1].token] : frames;
            const int leave = std::min(lines[i].token + 1 < n ? onset[lines[i].token + 1] : frames, next - align_window);
            int start = -1, heard = 0, quiet = 0;
            for (int f = frame; f < next && (start < 0 || f <= leave); ++f) {
                const int end = std::min(f + align_window, frames);
                float sum = 0;
                for (int k = f; k < end; ++k) sum += share[k];
                if (sum < align_voice * (end - f)) {
                    ++quiet;
                    continue;
                }
                if (start < 0 || (quiet >= align_pause && heard - start < align_pause)) start = f;
                heard = f;
                quiet = 0;
            }
            if (start < 0) continue;
            frame = start;
        }
        const float seconds = tag && !frame ? 0 : std::min(frame / 25.0f + align_lead, frames / 25.0f);
        const int cs = (int) std::lround(seconds * 100);
        char stamp[32];
        snprintf(stamp, sizeof stamp, "[%02d:%02d.%02d]", cs / 6000, cs / 100 % 60, cs % 100);
        lrc += stamp + lines[i].text + "\n";
    }
    return lrc;
}

}  // namespace flash
