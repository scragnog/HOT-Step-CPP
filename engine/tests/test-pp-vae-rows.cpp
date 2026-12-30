// pp_vae_reencode in a batch (pp-vae-rows.h): only the rows that asked for it change,
// and every encode, decode and output allocation failure is passed up. Fake VAE
// calls, no models.

#include "pp-vae-rows.h"

#include <cstdio>

static int failures = 0;

static void check(bool ok, const char * what) {
    printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    failures += !ok;
}

static const int N = 2 * 1920;

// Row b holds a constant 0.1 * (b + 1) on the left channel, minus that on the right.
struct Batch {
    AceAudio rows[3];

    Batch() {
        for (int b = 0; b < 3; b++) {
            rows[b] = { (float *) malloc(2 * N * sizeof(float)), N, 48000 };
            for (int i = 0; i < N; i++) {
                rows[b].samples[i]     = 0.1f * (float) (b + 1);
                rows[b].samples[N + i] = -0.1f * (float) (b + 1);
            }
        }
    }

    ~Batch() {
        for (AceAudio & a : rows) free(a.samples);
    }

    // The original audio, untouched.
    bool original(int b) const {
        for (int i = 0; i < N; i++) {
            if (rows[b].samples[i] != 0.1f * (float) (b + 1) || rows[b].samples[N + i] != -0.1f * (float) (b + 1)) {
                return false;
            }
        }
        return rows[b].n_samples == N;
    }
};

// Latent frame 0 keeps the row's level; the decode plays it at four times the
// level with the channels swapped, so a processed row is recognisable and the
// gain match has work to do.
static int encode_ok(const float * pcm, int T_audio, float * latents, int) {
    latents[0] = pcm[0];
    latents[1] = pcm[1];
    return T_audio / 1920;
}

static int decode_ok(const float * latents, int T, float * pcm, int) {
    const int n = T * 1920;
    for (int i = 0; i < n; i++) {
        pcm[i]     = 4.0f * latents[1];
        pcm[n + i] = 4.0f * latents[0];
    }
    return n;
}

static void * no_memory(size_t) {
    return nullptr;
}

int main() {
    std::vector<PpVaeLatents> latents;
    {
        Batch b;
        check(pp_vae_encode_rows({ 0, 1, 0 }, b.rows, latents, encode_ok) && pp_vae_decode_rows(latents, b.rows, decode_ok),
              "a mixed batch succeeds");
        check(b.original(0) && b.original(2), "the rows that did not ask are untouched");
        check(fabsf(b.rows[1].samples[0] + 0.2f) < 1e-6f && fabsf(b.rows[1].samples[N] - 0.2f) < 1e-6f,
              "the row that asked is replaced, at its own level");
    }
    {
        Batch b;
        check(pp_vae_encode_rows({ 1, 0, 1 }, b.rows, latents, encode_ok) && pp_vae_decode_rows(latents, b.rows, decode_ok),
              "first and last row");
        check(b.rows[0].samples[0] < 0 && b.original(1) && b.rows[2].samples[0] < 0, "only those two are replaced");
    }
    {
        Batch b;
        int   calls = 0;
        check(!pp_vae_encode_rows({ 1, 0, 1 }, b.rows, latents,
                                  [&](const float * pcm, int T, float * lat, int max_T) {
                                      return ++calls == 2 ? -1 : encode_ok(pcm, T, lat, max_T);
                                  }),
              "an encode failure on a later row is passed up");
    }
    {
        Batch b;
        pp_vae_encode_rows({ 0, 1, 1 }, b.rows, latents, encode_ok);
        check(!pp_vae_decode_rows(latents, b.rows, [](const float *, int, float *, int) { return 0; }),
              "a decode failure is passed up");
        check(b.original(1) && b.original(2), "and leaves the audio alone");
    }
    {
        Batch b;
        pp_vae_encode_rows({ 1, 0, 0 }, b.rows, latents, encode_ok);
        check(!pp_vae_decode_rows(latents, b.rows, decode_ok, no_memory), "an output allocation failure is passed up");
        check(b.original(0), "and keeps the row's audio");
    }
    {
        // The scratch buffers are vectors: out of host memory, they throw.
        Batch      b;
        const auto full = [](const float *, int, float *, int) -> int { throw std::bad_alloc(); };
        check(pp_vae_guard([&] { return pp_vae_encode_rows({ 0, 1, 0 }, b.rows, latents, full) ? 0 : -1; }) == -1,
              "running out of host memory in the encode is a failure, not an exception");
        pp_vae_encode_rows({ 0, 1, 0 }, b.rows, latents, encode_ok);
        check(pp_vae_guard([&] { return pp_vae_decode_rows(latents, b.rows, full) ? 0 : -1; }) == -1,
              "and in the decode");
        check(b.original(0) && b.original(1) && b.original(2), "and the audio is as it was");
        check(pp_vae_guard([] { return 0; }) == 0, "a pass that works keeps its result");
    }
    printf("%d failures\n", failures);
    return failures ? 1 : 0;
}
