// CPU-only proof for the null-prompt (zero valid token) text-encoder call used by
// Sa3PluginParams::null_prompt_uncond. No weights, no GPU, no downloads.
//
// A. ggml probe: the encoder builds its attention mask as `valid ? 0 : -INFINITY`
//    per key column (sa3-t5gemma-enc.h, mask_full). With ZERO valid tokens every
//    key is -inf in every row. This section feeds exactly that mask through
//    ggml_soft_max_ext on the CPU backend and prints how many outputs are non-finite.
//    It is evidence only: it documents what the graph would do, it is not asserted.
// B. sa3_t5gemma_forward() with an all-zero attention mask must return finite rows
//    that equal the learned padding embedding (what the SA3 conditioner emits for
//    padded rows) WITHOUT running the attention graph. Tested on a weightless encoder
//    struct: if the guard is missing the call dereferences the null scheduler and
//    crashes, which is the failing-first signal.
// Link: ggml, ggml-base, ggml-cpu (same recipe as the other test-sa3-*.cpp).
#include <cmath>
#include <cstdio>
#include <vector>
#include "ggml-cpu.h"
#include "sa3-t5gemma-enc.h"

static int g_fail = 0;
static void check(bool ok, const char * what, double got, double want) {
    std::printf("%s %-72s got %.7g want %.7g\n", ok ? "ok  " : "FAIL", what, got, want);
    std::fflush(stdout);
    if (!ok) g_fail++;
}

static int count_nonfinite(const float * p, size_t n) {
    int bad = 0;
    for (size_t i = 0; i < n; i++) if (!std::isfinite(p[i])) bad++;
    return bad;
}

int main() {
    // ---- A. softmax over an all -inf mask on the ggml CPU backend ----
    {
        const int S = 8;
        ggml_init_params gp = { 64 * 1024 * 1024, nullptr, false };
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * scores = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, S);
        ggml_tensor * mask   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, S);
        for (int i = 0; i < S * S; i++) {
            ((float *) scores->data)[i] = 0.25f * (float) (i % 5);
            ((float *) mask->data)[i]   = -INFINITY;        // zero valid tokens
        }
        ggml_tensor * sm = ggml_soft_max_ext(ctx, scores, mask, 1.0f, 0.0f);
        ggml_cgraph * g = ggml_new_graph(ctx);
        ggml_build_forward_expand(g, sm);
        ggml_graph_compute_with_ctx(ctx, g, 1);
        const int bad = count_nonfinite((const float *) sm->data, (size_t) S * S);
        std::printf("INFO ggml CPU soft_max_ext over an all -inf mask: %d of %d outputs non-finite\n", bad, S * S);
        std::fflush(stdout);
        ggml_free(ctx);
    }

    // ---- B. real sa3_t5gemma_forward with 0 valid tokens ----
    {
        SA3T5GemmaEnc * m = new SA3T5GemmaEnc();          // no weights, sched == nullptr
        m->cfg.hidden_size = 768;
        const int H = m->cfg.hidden_size;
        m->padding_embedding.resize(H);
        for (int h = 0; h < H; h++) m->padding_embedding[h] = 0.001f * (float) (h % 97) - 0.04f;

        const int S = 256;
        std::vector<int32_t> ids(S, 0);
        std::vector<uint8_t> mask(S, 0);                  // ZERO valid tokens
        std::vector<float>   out((size_t) S * H, 123.0f); // poison sentinel
        sa3_t5gemma_forward(m, ids.data(), mask.data(), S, out.data());

        check(count_nonfinite(out.data(), out.size()) == 0, "0 valid tokens: every output float finite",
              count_nonfinite(out.data(), out.size()), 0);
        double maxd = 0;
        for (int s = 0; s < S; s++)
            for (int h = 0; h < H; h++)
                maxd = std::fmax(maxd, std::fabs(out[(size_t) s * H + h] - m->padding_embedding[h]));
        check(maxd == 0.0, "0 valid tokens: every row equals the learned padding embedding (max abs diff)", maxd, 0.0);
        delete m;
    }

    std::puts(g_fail ? "FAILED" : "ALL PASS");
    return g_fail ? 1 : 0;
}
