// A text encode whose graph cannot be allocated returns false, so does one that
// cannot make the scheduler that replaces the lost one, and the next one works
// (sa3-t5gemma-enc.h). CPU only, a made-up one-layer encoder, no models.

#include "sa3-t5gemma-enc.h"

#include "ggml/src/ggml-backend-impl.h"  // the buffer type's allocator, to make it fail

#include <cstdio>
#include <vector>

static int failures = 0;

static void check(bool ok, const char * what) {
    printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    failures += !ok;
}

static ggml_backend_buffer_t no_memory(ggml_backend_buffer_type_t, size_t) {
    return nullptr;
}

static void * no_host_memory(size_t) {
    return nullptr;
}

int main() {
    const int H = 8, FFN = 16, VOCAB = 10, S = 6;

    SA3T5GemmaEnc     enc = {};
    const BackendPair bp  = backend_init("sa3-t5gemma-alloc-test");
    enc.backend           = bp.backend;
    enc.cpu_backend       = bp.cpu_backend;
    enc.sched             = backend_sched_new(bp, 4096);

    SA3T5GemmaConfig & c = enc.cfg;
    c.hidden_size        = H;
    c.intermediate_size  = FFN;
    c.n_heads = c.n_kv_heads = 2;
    c.head_dim               = 4;
    c.n_layers               = 1;
    c.rope_theta             = 10000.0f;
    c.rms_norm_eps           = 1e-6f;
    c.attn_softcap           = 50.0f;
    c.query_scale            = 0.5f;
    c.sliding_window         = 4096;

    ggml_init_params p = { 32 * ggml_tensor_overhead(), nullptr, true };
    enc.wctx.ctx       = ggml_init(p);
    auto weight        = [&](int64_t a, int64_t b) { return ggml_new_tensor_2d(enc.wctx.ctx, GGML_TYPE_F32, a, b); };
    enc.embed_tokens   = weight(H, VOCAB);
    enc.final_norm     = weight(H, 1);
    SA3T5GemmaLayer & l = enc.layers[0];
    l.pre_self_attn_ln = weight(H, 1);
    l.post_self_attn_ln = weight(H, 1);
    l.pre_ff_ln        = weight(H, 1);
    l.post_ff_ln       = weight(H, 1);
    l.q_proj           = weight(H, H);
    l.k_proj           = weight(H, H);
    l.v_proj           = weight(H, H);
    l.o_proj           = weight(H, H);
    l.gate_proj        = weight(H, FFN);
    l.up_proj          = weight(H, FFN);
    l.down_proj        = weight(FFN, H);
    enc.wctx.buffer    = ggml_backend_alloc_ctx_tensors(enc.wctx.ctx, enc.backend);
    int seed           = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(enc.wctx.ctx); t; t = ggml_get_next_tensor(enc.wctx.ctx, t)) {
        std::vector<float> v((size_t) ggml_nelements(t));
        for (float & x : v) x = 0.1f * (float) ((seed++ * 7) % 11 - 5);
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
    }
    enc.padding_embedding.assign(H, 0.25f);

    const int32_t      ids[S]  = { 1, 2, 3, 4, 0, 0 };
    const uint8_t      mask[S] = { 1, 1, 1, 1, 0, 0 };
    std::vector<float> failed(S * H, 123.0f), first(S * H), second(S * H);

    // The graph allocator asks this buffer type for memory: refuse it once.
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(enc.backend);
    auto const                 real = buft->iface.alloc_buffer;
    buft->iface.alloc_buffer        = no_memory;
    const bool ok                   = sa3_t5gemma_forward(&enc, ids, mask, S, failed.data());
    buft->iface.alloc_buffer        = real;
    check(!ok, "an encode without memory fails instead of ending the process");
    check(failed == std::vector<float>(S * H, 123.0f), "the failed encode leaves the output alone");

    // That failure dropped the scheduler. Now there is no memory for a new one.
    backend_host_alloc = no_host_memory;
    check(!sa3_t5gemma_forward(&enc, ids, mask, S, failed.data()), "an encode without a scheduler fails too");
    backend_host_alloc = malloc;
    check(failed == std::vector<float>(S * H, 123.0f), "and leaves the output alone");

    check(sa3_t5gemma_forward(&enc, ids, mask, S, first.data()), "the next encode succeeds");
    check(sa3_t5gemma_forward(&enc, ids, mask, S, second.data()), "and the one after it");
    check(first == second, "both give the same embeddings");
    bool finite = true;
    for (float x : first) finite = finite && std::isfinite(x);
    check(finite && first[0] != 0.0f, "the embeddings are real numbers");
    check(first[(size_t) (S - 1) * H] == 0.25f, "padded rows hold the padding embedding");

    sa3_t5gemma_free(&enc);
    printf("%d failures\n", failures);
    return failures ? 1 : 0;
}
