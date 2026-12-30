// A raw TensorRT LM reads at most LM_TRT_MAX_INPUT tokens in one forward (lm-trt.h).
// A longer prompt must fail the job, with a reason, before anything is copied. The
// engine here is empty, so a prompt that gets past the checks ends the test.
// Usage: lm-trt-input-test [dir for temp files]

#include "pipeline-lm.cpp"

#include <filesystem>

static int fail = 0;

static void check(bool ok, const char * what) {
    printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what);
    fail += !ok;
}

// A tokenizer of one token a byte, so a text of n bytes takes n tokens.
static void write_tokenizer(const std::string & dir) {
    std::string byte2str[256];
    build_byte_encoder(byte2str);
    FILE * f = fopen((dir + "/vocab.json").c_str(), "wb");
    for (int i = 0; i < 256; i++) {
        const bool escape = byte2str[i] == "\"" || byte2str[i] == "\\";
        fprintf(f, "%s\"%s%s\":%d", i ? "," : "{", escape ? "\\" : "", byte2str[i].c_str(), i);
    }
    fprintf(f, "}");
    fclose(f);
    fclose(fopen((dir + "/merges.txt").c_str(), "wb"));
}

int main(int argc, char ** argv) {
    const std::string dir = std::string(argc > 1 ? argv[1] : ".") + "/tmp-lm-trt-input";
    std::filesystem::create_directories(dir);
    write_tokenizer(dir);

    static AceLm lm = {};
    lm.store        = store_create(EVICT_STRICT);
    ace_lm_default_params(&lm.params);
    lm.params.model_path = dir.c_str();
    lm.params.use_fsm    = false;
    lm.use_trt           = true;
    lm.lm_trt.n_kv_sets  = 2;

    const std::vector<int> tokens(LM_TRT_MAX_INPUT + 1, 1);
    check(!lm_trt_forward(&lm.lm_trt, tokens.data(), (int) tokens.size(), 0, nullptr) && lm.lm_trt.kv_pos[0] == 0,
          "a forward past the input limit returns false and leaves the cache alone");

    AceRequest song;
    request_init(&song);
    song.caption         = "folk";
    song.lyrics          = "[Verse]\nla la la";
    song.duration        = 30;
    song.bpm             = 100;
    song.keyscale        = "G major";
    song.timesignature   = "4";
    song.use_cot_caption = false;
    song.lm_cfg_scale    = 2.0f;

    const std::string input_limit = "reads " + std::to_string(LM_TRT_MAX_INPUT) + " at most";
    const std::string dump        = dir + "/logits.bin";
    const std::string text(LM_TRT_MAX_INPUT, 'a');
    const auto fails = [&](const char * what, const AceRequest & q, const std::string & reason, const char * logits) {
        AceRequest out;
        const int  rc = ace_lm_generate(&lm, &q, 1, &out, logits, nullptr, nullptr, nullptr, LM_MODE_GENERATE);
        check(rc != 0 && ace_lm_last_error().find(reason) != std::string::npos, what);
    };

    AceRequest q = song;
    q.lyrics     = text;
    fails("codes: a long song prompt", q, input_limit, nullptr);
    fails("logit dump: a long song prompt", q, input_limit, dump.c_str());
    check(!std::filesystem::exists(dump), "and no dump is written");
    q.bpm = 0;
    fails("missing metadata: a long song prompt", q, input_limit, nullptr);
    q                    = song;
    q.lm_negative_prompt = text;
    fails("codes: a long negative prompt", q, input_limit, nullptr);
    q        = song;
    q.lyrics = std::string(lm.lm_trt.max_seq_len, 'a');
    fails("a prompt past the context names the context", q, "context holds 8192", nullptr);

    check(lm_prompt_fits(nullptr, LM_TRT_MAX_INPUT), "a prompt of exactly the limit is taken");
    check(!lm_prompt_fits(nullptr, LM_TRT_MAX_INPUT + 1), "one more token is not");

    std::filesystem::remove_all(dir);
    printf("[test-lm-trt-input] %d failed\n", fail);
    return fail != 0;
}
