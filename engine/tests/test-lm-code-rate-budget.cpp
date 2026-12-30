// The LM's audio-code rate, song budget and KV length (config-json.h, qwen3-lm.h).
// No model and no GPU:
//   1. 5 Hz configs keep the numbers they always had (max_seq 8192, budget =
//      duration * 5 + 100, the loader keeps the requested KV length);
//   2. a 25 Hz config is read with its own rate and larger KV length;
//   3. a budget never passes the KV room its prompt leaves, 0 when there is none,
//      row by row in a batch;
//   4. the loader refuses an LM that is not 5 Hz, from config.json and from GGUF.
// Usage: lm-code-rate-budget-test [dir for temp files]

#include "qwen3-lm.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>

static int g_pass = 0, g_fail = 0;

static void check_int(const char * what, long long got, long long want) {
    bool ok = got == want;
    (ok ? g_pass : g_fail)++;
    printf("  [%s] %-58s got=%lld want=%lld\n", ok ? "PASS" : "FAIL", what, got, want);
}

static void write_file(const std::string & path, const char * body) {
    FILE * f = fopen(path.c_str(), "wb");
    if (f) {
        fwrite(body, 1, strlen(body), f);
        fclose(f);
    }
}

static Qwen3LMConfig load_lm(const std::string & dir, const char * body) {
    Qwen3LMConfig     c;
    const std::string path = dir + "/config.json";
    write_file(path, body);
    check_int("config_json_load_lm reads the file", config_json_load_lm(&c, path.c_str()), 1);
    return c;
}

static void check_refused(const char * what, const std::string & path) {
    static Qwen3LM m;
    lm_last_error.clear();
    check_int(what, qw3lm_load(&m, path.c_str(), 8192, 2), 0);
    check_int("  and says which rate", lm_last_error.find("25 audio codes per second") != std::string::npos, 1);
}

int main(int argc, char ** argv) {
    const std::string dir = std::string(argc > 1 ? argv[1] : ".") + "/tmp-lm-code-rate";
    std::filesystem::create_directories(dir);

    printf("== 5 Hz LM (no audio_code_hz key, mpe 32768) ==\n");
    Qwen3LMConfig lm5 = load_lm(dir,
                                "{\"vocab_size\":217204,\"hidden_size\":1024,\"num_hidden_layers\":28,"
                                "\"tie_word_embeddings\":true,\"max_position_embeddings\":32768}");
    check_int("5Hz audio_code_hz", lm5.audio_code_hz, 5);
    check_int("5Hz max_seq_len stays 8192 despite mpe 32768", lm5.max_seq_len, 8192);
    for (float d : { 10.0f, 30.0f, 120.0f, 240.0f, 600.0f }) {
        char what[96];
        snprintf(what, sizeof what, "5Hz budget(%.0fs) == (int)(d*5)+100", d);
        check_int(what, lm_duration_token_budget(d, lm5.audio_code_hz), (int) (d * 5) + 100);
        snprintf(what, sizeof what, "5Hz budget(%.0fs) unclamped at 8192/prompt 1500", d);
        check_int(what, lm_duration_token_budget(d, lm5.audio_code_hz, lm5.max_seq_len, 1500), (int) (d * 5) + 100);
    }
    check_int("5Hz loader keeps requested max_seq 8192", lm_effective_max_seq(8192, lm5.max_seq_len, 5), 8192);
    check_int("5Hz loader keeps requested max_seq 4096", lm_effective_max_seq(4096, lm5.max_seq_len, 5), 4096);
    check_int("loader with no request keeps config", lm_effective_max_seq(0, lm5.max_seq_len, 5), 8192);
    check_int("rate <= 0 falls back to 5 Hz", lm_duration_token_budget(120.0f, 0), 700);

    printf("== 25Hz-LM-4B-DPO (audio_code_hz 25, mpe 16384) ==\n");
    Qwen3LMConfig lm25 = load_lm(dir,
                                 "{\"vocab_size\":217204,\"hidden_size\":2560,\"num_hidden_layers\":36,"
                                 "\"tie_word_embeddings\":true,\"audio_code_hz\":25,"
                                 "\"max_position_embeddings\":16384}");
    check_int("25Hz audio_code_hz", lm25.audio_code_hz, 25);
    check_int("25Hz max_seq_len from mpe", lm25.max_seq_len, 16384);
    check_int("25Hz budget(240s) = 240*25+100", lm_duration_token_budget(240.0f, lm25.audio_code_hz), 6100);
    check_int("25Hz budget(700s) clamped to 16384-1024",
              lm_duration_token_budget(700.0f, lm25.audio_code_hz, lm25.max_seq_len, 1024), 15360);
    check_int("25Hz loader raises requested 8192 to 16384", lm_effective_max_seq(8192, lm25.max_seq_len, 25), 16384);
    check_int("25Hz loader keeps a larger request 20000", lm_effective_max_seq(20000, lm25.max_seq_len, 25), 20000);
    check_refused("the loader refuses a 25 Hz config.json", dir);

    printf("== alias key, explicit max_seq_len, ceiling, odd values ==\n");
    Qwen3LMConfig alias =
        load_lm(dir, "{\"lm_code_hz\":25,\"max_seq_len\":65536,\"max_position_embeddings\":16384}");
    check_int("lm_code_hz alias read", alias.audio_code_hz, 25);
    check_int("explicit max_seq_len capped at 32768", alias.max_seq_len, LM_MAX_SEQ_CEILING);
    Qwen3LMConfig bad = load_lm(dir, "{\"audio_code_hz\":0,\"max_seq_len\":-5}");
    check_int("audio_code_hz 0 ignored -> 5", bad.audio_code_hz, 5);
    check_int("max_seq_len -5 ignored -> 8192", bad.max_seq_len, 8192);
    check_int("25.0 is a rate too", load_lm(dir, "{\"audio_code_hz\":25.0}").audio_code_hz, 25);

    printf("== full cache ==\n");
    check_int("prompt one short of the cache: one code", lm_duration_token_budget(120.0f, 5, 8192, 8191), 1);
    check_int("prompt fills the cache: 0", lm_duration_token_budget(120.0f, 5, 8192, 8192), 0);
    check_int("prompt past the cache: 0", lm_duration_token_budget(120.0f, 5, 8192, 9000), 0);

    printf("== batches ==\n");
    // Two songs of one request share a length; the first has the longer prompt.
    std::vector<int> b = lm_row_budgets({ 240.0f, 240.0f }, { 7500, 1500 }, 5, 8192);
    check_int("long prompt held to its own room", b[0], 692);
    check_int("short prompt keeps the whole budget", b[1], 1300);
    // Songs from different requests: fits, held to its room, no room.
    b = lm_row_budgets({ 120.0f, 30.0f, 240.0f }, { 500, 8000, 8192 }, 5, 8192);
    check_int("mixed batch: fits", b[0], 700);
    check_int("mixed batch: held to its room", b[1], 192);
    check_int("mixed batch: no room", b[2], 0);

    printf("== GGUF ==\n");
    const std::string gguf = dir + "/lm.gguf";
    gguf_context *    g    = gguf_init_empty();
    gguf_set_val_str(g, "acestep.config_json", "{\"audio_code_hz\": 25, \"max_position_embeddings\": 16384}");
    gguf_write_to_file(g, gguf.c_str(), true);
    gguf_free(g);
    check_refused("the loader refuses a 25 Hz GGUF", gguf);

    std::filesystem::remove_all(dir);
    printf("[test-lm-code-rate-budget] %d pass, %d fail\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
