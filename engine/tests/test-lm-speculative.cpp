// Speculative decode (run_phase2_speculative) against regular decode
// (run_phase2_batch), on two one-layer LMs with random weights written here.
// The target samples every code, so the same seed must give the same song
// whatever the draft proposes. Target passes run one token at a time: a backend
// rounds a block of tokens differently from single ones, and one rounded logit
// is enough to fork a song.
// Usage: lm-speculative-test [dir for temp files]

#include "qwen3-lm.h"

static int g_blocks = 0;  // target passes of more than one token

static void verify_singly(Qwen3LM * m, const int * tokens, int n, int set, float * logits, int off = 0, int count = 0) {
    const size_t V = count > 0 && m->lm_head_phase2 ? count : m->cfg.vocab_size;
    g_blocks += n > 1;
    for (int i = 0; i < n; i++) {
        qw3lm_forward_verify(m, tokens + i, 1, set, logits + V * i, off, count);
    }
}

static void batch_singly(Qwen3LM * m, const int * tokens, const int * sets, int n, float * logits, int off = 0,
                         int count = 0) {
    const size_t V = count > 0 && m->lm_head_phase2 ? count : m->cfg.vocab_size;
    for (int i = 0; i < n; i++) {
        qw3lm_forward_verify(m, tokens + i, 1, sets[i], logits + V * i, off, count);
    }
}

#define qw3lm_forward_verify verify_singly
#define qw3lm_forward_batch  batch_singly
#include "pipeline-lm.cpp"

#include <filesystem>

static void write_lm(const std::string & path, uint32_t seed) {
    const int        H = 16, F = 32, V = 217204;
    ggml_context *   ctx = ggml_init({ (size_t) V * H * sizeof(float) + (1 << 20), NULL, false });
    gguf_context *   g   = gguf_init_empty();
    std::mt19937     rng(seed);
    std::normal_distribution<float> gauss;
    const auto add = [&](const std::string & name, int rows, float scale) {  // rows 0: a norm, all ones
        ggml_tensor * t = rows ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, rows) : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        for (int64_t i = 0; i < ggml_nelements(t); i++) {
            ((float *) t->data)[i] = rows ? scale * gauss(rng) : 1.0f;
        }
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(g, t);
        return t;
    };
    const std::string l = "model.layers.0.";
    float * embed = (float *) add("model.embed_tokens.weight", V, 1.0f)->data;
    for (int h = 0; h < H; h++) {
        embed[(size_t) TOKEN_IM_END * H + h] *= 2.0f;  // often enough the likeliest token to end some songs early
    }
    add("model.norm.weight", 0, 1);
    add(l + "input_layernorm.weight", 0, 1);
    add(l + "post_attention_layernorm.weight", 0, 1);
    for (const char * p : { "q_proj", "k_proj", "v_proj", "o_proj" }) {
        add(l + "self_attn." + p + ".weight", H, 0.5f);
    }
    for (const char * p : { "q_norm", "k_norm" }) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H / 2);
        std::fill_n((float *) t->data, H / 2, 1.0f);
        ggml_set_name(t, (l + "self_attn." + p + ".weight").c_str());
        gguf_add_tensor(g, t);
    }
    add(l + "mlp.gate_proj.weight", F, 0.5f);
    add(l + "mlp.up_proj.weight", F, 0.5f);
    ggml_tensor * down = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, F, H);
    for (int i = 0; i < F * H; i++) {
        ((float *) down->data)[i] = 0.5f * gauss(rng);
    }
    ggml_set_name(down, (l + "mlp.down_proj.weight").c_str());
    gguf_add_tensor(g, down);
    gguf_set_val_str(g, "acestep.config_json",
                     "{\"vocab_size\": 217204, \"hidden_size\": 16, \"intermediate_size\": 32, "
                     "\"num_attention_heads\": 2, \"num_key_value_heads\": 2, \"head_dim\": 8, "
                     "\"num_hidden_layers\": 1, \"max_seq_len\": 1024}");
    gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    const std::string dir = std::string(argc > 1 ? argv[1] : ".") + "/tmp-lm-speculative";
    std::filesystem::create_directories(dir);
    write_lm(dir + "/target.gguf", 1);
    write_lm(dir + "/draft.gguf", 2);

    static Qwen3LM target, other;
    if (!qw3lm_load(&target, (dir + "/target.gguf").c_str(), 0, 2) ||
        !qw3lm_load(&other, (dir + "/draft.gguf").c_str(), 0, 1)) {
        return 1;
    }
    static Qwen3LM same;  // a draft that agrees with the target
    if (!qw3lm_load(&same, (dir + "/target.gguf").c_str(), 0, 1)) {
        return 1;
    }
    std::filesystem::remove_all(dir);
    qw3lm_build_partial_head(&target, TOKEN_IM_END);

    BPETokenizer bpe;  // one token a byte
    build_byte_encoder(bpe.byte2str);
    for (int i = 0; i < 256; i++) {
        bpe.vocab[bpe.byte2str[i]] = i;
    }

    AcePrompt song      = {};
    song.caption        = "folk";
    song.lyrics         = "[Verse]\nla la la";
    song.duration       = 4;
    song.bpm            = 100;
    song.keyscale       = "G major";
    song.timesignature  = "4";
    song.vocal_language = "en";

    // The CFG prompt is shorter than the song's, and longer with this negative.
    const std::string long_negative(400, 'x');
    const struct {
        const char * what;
        Qwen3LM *    draft;
        int          top_k;
        float        cfg, cutoff;
        const char * negative;
    } cases[] = {
        { "drafts all accepted", &same, 1, 1.0f, 1.0f, nullptr },
        { "drafts rejected", &other, 0, 1.0f, 1.0f, nullptr },
        { "CFG", &other, 0, 2.0f, 1.0f, nullptr },
        { "CFG, drafts partly accepted", &same, 1, 1.1f, 1.0f, nullptr },
        { "CFG prompt longer than the song's", &same, 1, 1.1f, 1.0f, long_negative.c_str() },
        { "CFG for the first six codes", &same, 1, 1.1f, 0.05f, nullptr },
        { "CFG for the first two codes", &other, 0, 2.0f, 0.02f, nullptr },
    };
    int fail = 0, ended_early = 0;
    for (const auto & c : cases) {
        for (uint32_t seed = 1; seed <= (c.top_k == 1 ? 1u : 3u); seed++) {  // top_k 1 draws nothing
            const auto regular = run_phase2_batch(&target, bpe, { song }, 0.85f, 0.9f, c.top_k, seed, 1, c.cfg, c.cutoff,
                                                  c.negative, true, 5, nullptr, nullptr);
            const auto spec = run_phase2_speculative(&target, c.draft, bpe, song, 0.85f, 0.9f, c.top_k, seed, c.cfg,
                                                     c.cutoff, c.negative, 5, nullptr, nullptr);
            const bool ok = !regular.empty() && !regular[0].empty() && regular == spec;
            const int  n  = regular.empty() ? 0 : 1 + (int) std::count(regular[0].begin(), regular[0].end(), ',');
            printf("  [%s] %-36s seed %u, %d codes\n", ok ? "PASS" : "FAIL", c.what, seed, n);
            fail += !ok;
            ended_early += n < lm_duration_token_budget(song.duration, 5);
        }
    }
    // The cases mean nothing if no block was verified or no song met its end token.
    printf("%d blocks verified, %d songs ended early\n", g_blocks, ended_early);
    fail += g_blocks == 0 || ended_early == 0;
    printf("[test-lm-speculative] %d failed\n", fail);
    return fail != 0;
}
