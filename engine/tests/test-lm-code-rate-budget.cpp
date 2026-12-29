// test-lm-code-rate-budget.cpp: 25 Hz Slice 1, LM duration budget + max_seq_len.
//
// The LM token budget was hardcoded as duration * 5 + 100 at four sites in
// pipeline-lm.cpp, and qw3lm_load overwrote the config's max_seq_len with the
// engine's 8192. A 25 Hz LM (ACE-Step 1.5 25Hz-LM-4B-DPO) emits 25 codes/s, so
// it got a fifth of the codes it needs and a KV cache too small for long songs.
//
// This checks, with no model and no GPU:
//   1. legacy 5 Hz configs keep the exact old numbers (rate 5, max_seq 8192,
//      budget = duration * 5 + 100, loader keeps the requested KV length);
//   2. a 25 Hz config gives rate 25, its own larger KV length, a 25 codes/s
//      budget, and a budget clamped to the KV headroom for very long songs.

#include "config-json.h"

#include <cstdio>
#include <cstring>
#include <string>

static int g_pass = 0, g_fail = 0;

static void check_int(const char * what, long long got, long long want) {
    bool ok = got == want;
    (ok ? g_pass : g_fail)++;
    printf("  [%s] %-58s got=%lld want=%lld\n", ok ? "PASS" : "FAIL", what, got, want);
}

static bool write_tmp(const std::string & path, const char * body) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) {
        return false;
    }
    fwrite(body, 1, strlen(body), f);
    fclose(f);
    return true;
}

static Qwen3LMConfig load_lm(const std::string & path, const char * body) {
    Qwen3LMConfig c;
    bool          wrote = write_tmp(path, body);
    bool          read  = wrote && config_json_load_lm(&c, path.c_str());
    check_int((std::string("config_json_load_lm reads ") + path).c_str(), read ? 1 : 0, 1);
    remove(path.c_str());
    return c;
}

int main(int argc, char ** argv) {
    // Temp files go next to the exe (or argv[1]) so nothing lands in the repo root.
    std::string dir = argc > 1 ? std::string(argv[1]) + "/" : std::string();

    printf("== legacy 5 Hz LM (no audio_code_hz key, mpe 32768) ==\n");
    Qwen3LMConfig lm5 = load_lm(dir + "tmp_lm5.json",
                                "{\"vocab_size\":217204,\"hidden_size\":1024,\"num_hidden_layers\":28,"
                                "\"tie_word_embeddings\":true,\"max_position_embeddings\":32768}");
    check_int("5Hz audio_code_hz", lm5.audio_code_hz, 5);
    check_int("5Hz max_seq_len stays 8192 despite mpe 32768", lm5.max_seq_len, 8192);
    for (float d : { 10.0f, 30.0f, 120.0f, 240.0f, 600.0f }) {
        char what[96];
        snprintf(what, sizeof what, "5Hz budget(%.0fs) == old (int)(d*5)+100", d);
        check_int(what, lm_duration_token_budget(d, lm5.audio_code_hz), (int) (d * 5) + 100);
        snprintf(what, sizeof what, "5Hz budget(%.0fs) unclamped at 8192/prompt 1500", d);
        check_int(what, lm_duration_token_budget(d, lm5.audio_code_hz, lm5.max_seq_len, 1500), (int) (d * 5) + 100);
    }
    check_int("5Hz loader keeps requested max_seq 8192", lm_effective_max_seq(8192, lm5.max_seq_len, 5), 8192);
    check_int("5Hz loader keeps requested max_seq 4096", lm_effective_max_seq(4096, lm5.max_seq_len, 5), 4096);
    check_int("loader with no request keeps config", lm_effective_max_seq(0, lm5.max_seq_len, 5), 8192);
    check_int("rate <= 0 falls back to 5 Hz", lm_duration_token_budget(120.0f, 0), 700);

    printf("== 25Hz-LM-4B-DPO (audio_code_hz 25, mpe 16384) ==\n");
    Qwen3LMConfig lm25 = load_lm(dir + "tmp_lm25.json",
                                 "{\"vocab_size\":217204,\"hidden_size\":2560,\"num_hidden_layers\":36,"
                                 "\"tie_word_embeddings\":true,\"audio_code_hz\":25,"
                                 "\"max_position_embeddings\":16384}");
    check_int("25Hz audio_code_hz", lm25.audio_code_hz, 25);
    check_int("25Hz max_seq_len from mpe", lm25.max_seq_len, 16384);
    check_int("25Hz budget(240s) = 240*25+100", lm_duration_token_budget(240.0f, lm25.audio_code_hz), 6100);
    check_int("25Hz budget(240s) fits 16384 with prompt 1024",
              lm_duration_token_budget(240.0f, lm25.audio_code_hz, lm25.max_seq_len, 1024), 6100);
    check_int("25Hz budget(700s) clamped to 16384-1024",
              lm_duration_token_budget(700.0f, lm25.audio_code_hz, lm25.max_seq_len, 1024), 15360);
    check_int("25Hz loader raises requested 8192 to 16384", lm_effective_max_seq(8192, lm25.max_seq_len, 25), 16384);
    check_int("25Hz loader keeps a larger request 20000", lm_effective_max_seq(20000, lm25.max_seq_len, 25), 20000);

    printf("== alias key + explicit max_seq_len + ceiling ==\n");
    Qwen3LMConfig alias = load_lm(dir + "tmp_lm_alias.json",
                                  "{\"lm_code_hz\":25,\"max_seq_len\":65536,\"max_position_embeddings\":16384}");
    check_int("lm_code_hz alias read", alias.audio_code_hz, 25);
    check_int("explicit max_seq_len capped at 32768", alias.max_seq_len, LM_MAX_SEQ_CEILING);
    Qwen3LMConfig bad = load_lm(dir + "tmp_lm_bad.json", "{\"audio_code_hz\":0,\"max_seq_len\":-5}");
    check_int("audio_code_hz 0 ignored -> 5", bad.audio_code_hz, 5);
    check_int("max_seq_len -5 ignored -> 8192", bad.max_seq_len, 8192);

    printf("[test-lm-code-rate-budget] %d pass, %d fail\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
