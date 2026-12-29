// CPU-only check of the opt-in null-prompt uncond path in the SA3 orchestration
// (Sa3PluginParams::null_prompt_uncond). Runs the real sa3_refine_run_backend with
// a CPU graph double, so no weights or device are used.
// Link with ggml, ggml-base, yyjson and LuaJIT (same recipe as test-sa3-finite-error.cpp).
//
// What it proves:
//   OFF + native APG : one DiT forward per step, only the cond conditioning is
//                      seen, and the output equals the unguided run (the cond
//                      velocity is both preds, APG diff = 0, a pass-through).
//   ON  + native APG : two DiT forwards per step, the second with an EMPTY-prompt
//                      encode (n_tokens == 0) at the same x and t, the seconds
//                      row untouched, and an output that differs from OFF.
//   ON  without guidance : flag ignored, same call count and output as OFF.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <vector>
#include "sa3-refine.h"

static int g_fail = 0;
static void check(bool ok, const char * what, double got, double want) {
    std::printf("%s %-72s got %.7g want %.7g\n", ok ? "ok  " : "FAIL", what, got, want);
    if (!ok) g_fail++;
}

struct DitCall { float cross0, cross_sec, xsum, t; };

struct FakeSa3 final : Sa3Backend {
    std::vector<int>     encode_ntok;   // n_tokens of each text_encode call
    std::vector<DitCall> calls;
    const char * name() const override { return "CPU-double"; }
    bool text_encode(const int64_t *, int n_tokens, float * out) override {
        encode_ntok.push_back(n_tokens);
        // a real prompt -> +1, the empty prompt -> -1 (a distinct, known conditioning)
        std::fill(out, out + SA3_TOK_LEN * SA3_COND_DIM, n_tokens > 0 ? 1.0f : -1.0f);
        return true;
    }
    bool seconds_embed(float, float * out) override {
        std::fill(out, out + SA3_COND_DIM, 0.7f); return true;
    }
    bool same_encode_chunk(const float *, float * out) override {
        std::fill(out, out + SA3_LAT_CH * SA3_CHUNK_LAT, 0.0f); return true;
    }
    bool same_decode_chunk(const float * lat, float * out) override {
        const size_t n = (size_t) SA3_LAT_CH * SA3_CHUNK_LAT;
        for (size_t i = 0; i < (size_t) 2 * SA3_CHUNK_SAMPLES; i++) out[i] = 0.01f * lat[i % n];
        return true;
    }
    bool dit_forward(const float * x, float t, const float * cross, const float *,
                     const float *, const char *, int T, float * out) override {
        double xs = 0; for (int i = 0; i < SA3_LAT_CH * T; i++) xs += x[i];
        calls.push_back({ cross[0], cross[(size_t) SA3_TOK_LEN * SA3_COND_DIM], (float) xs, t });
        // velocity depends on the text conditioning in a direction that is NOT parallel
        // to the cond velocity itself, so APG's orthogonal projection keeps the difference
        for (int i = 0; i < SA3_LAT_CH * T; i++)
            out[i] = std::sin(0.37f * i) + cross[0] * std::cos(0.11f * i);
        return true;
    }
};

struct Result { std::vector<float> pcm; std::vector<int> ntok; std::vector<DitCall> calls; bool ok; };

static Result run(bool null_uncond, const char * guidance, int steps) {
    FakeSa3 be;
    Sa3PluginParams sp;
    sp.guidance_mode = guidance;
    sp.guidance_scale = 3.0f;
    sp.null_prompt_uncond = null_uncond;
    std::vector<float> input(882, 0.0f), out;
    int64_t tokens[SA3_TOK_LEN] = {};
    std::string err;
    Result r;
    r.ok = sa3_refine_run_backend(&be, input.data(), 441, tokens, 5, 1.0f, steps,
                                  false, 42, true, out, &sp, true, nullptr, nullptr, &err);
    r.pcm = out; r.ntok = be.encode_ntok; r.calls = be.calls;
    return r;
}

static double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    double m = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); i++) m = std::max(m, (double) std::fabs(a[i] - b[i]));
    return m;
}

int main() {
    const std::string fx = "tools/_probe_tmp/sa3nu-1219/plugins";
    std::filesystem::create_directories(fx);
    PluginRegistry::instance().init(fx, fx, fx);

    const int steps = 3;
    Result none = run(false, "", steps);      // no guidance at all
    Result off  = run(false, "apg", steps);   // guidance, flag off (today's behaviour)
    Result on   = run(true,  "apg", steps);   // guidance, flag on
    Result ong  = run(true,  "", steps);      // flag on, no guidance
    check(none.ok && off.ok && on.ok && ong.ok, "all four runs succeeded", 0, 0);

    // OFF: unchanged behaviour
    check((int) off.calls.size() == steps, "off: one DiT forward per step", (double) off.calls.size(), steps);
    bool all_cond = true;
    for (auto & c : off.calls) all_cond = all_cond && c.cross0 == 1.0f;
    check(all_cond, "off: every DiT forward saw the cond conditioning", all_cond, 1);
    check((int) off.ntok.size() == 1 && off.ntok[0] == 5, "off: exactly one text encode, of the real prompt",
          (double) off.ntok.size(), 1);
    check(max_abs_diff(off.pcm, none.pcm) == 0.0, "off: output identical to the unguided run (APG pass-through)",
          max_abs_diff(off.pcm, none.pcm), 0.0);

    // ON: uncond is a real second branch
    check((int) on.calls.size() == 2 * steps, "on: two DiT forwards per step", (double) on.calls.size(), 2 * steps);
    check(on.ntok.size() == 2 && on.ntok[0] == 5 && on.ntok[1] == 0,
          "on: second text encode is the EMPTY prompt (n_tokens 0)",
          on.ntok.size() == 2 ? on.ntok[1] : -1, 0);
    bool pair_ok = on.calls.size() == (size_t) 2 * steps;
    int uncond_seen = 0;
    for (size_t i = 0; pair_ok && i + 1 < on.calls.size(); i += 2) {
        const DitCall & c = on.calls[i]; const DitCall & u = on.calls[i + 1];
        if (c.cross0 != 1.0f || u.cross0 != -1.0f) pair_ok = false;
        if (u.xsum != c.xsum || u.t != c.t) pair_ok = false;          // same x, same t
        if (u.cross_sec != c.cross_sec) pair_ok = false;              // seconds row untouched
        uncond_seen += (u.cross0 == -1.0f);
    }
    check(pair_ok, "on: each cond/uncond pair shares x, t and the seconds row; cross differs",
          pair_ok, 1);
    check(uncond_seen == steps, "on: uncond conditioning seen once per step", uncond_seen, steps);
    const double d = max_abs_diff(on.pcm, off.pcm);
    check(d > 1e-3, "on vs off: output differs by more than 1e-3 (max abs, pcm)", d, 1e-3);

    // ON but no guidance plugin: the flag must not cost a forward or change anything
    check((int) ong.calls.size() == steps, "on, no guidance: still one DiT forward per step",
          (double) ong.calls.size(), steps);
    check(max_abs_diff(ong.pcm, none.pcm) == 0.0, "on, no guidance: output identical to the unguided run",
          max_abs_diff(ong.pcm, none.pcm), 0.0);

    std::puts(g_fail ? "FAILED" : "ALL PASS");
    return g_fail ? 1 : 0;
}
