#pragma once
// ace-train flash-lm-train: LoRA on the ACE Music v1 Flash LM over corpus songs with exact
// music tokens (flash-corpus: manifest.jsonl plus tokens/<id>.npy).
//
// Each step takes one song and one window of --window music tokens at a random offset. The
// song's context before the window (prompt, plan, score and earlier music) runs forward only,
// in chunks of --chunk tokens, as the window's detached prefix (flash-lm-train-stack.h). The
// window trains on mean cross-entropy over the rows the music stage samples from: the
// 32,768 music rows and the two stop tokens. A song that ended before its limit ends on
// <|im_end|>, so the loss also sees when songs stop. AdamW, linear warm-up, then a constant
// rate.
//
// --soft trains on the token head's top-k guesses instead of its single pick: each manifest
// line names topk_ids (int32 [tokens, k], music ids) and topk_probs (float32 [tokens, k]), and
// a target's label row is those probabilities over their sum. The window's input tokens stay
// the hard tokens (the head's top pick) either way; the stop token's row stays one-hot.
//
// Held-out loss: before the first step and at every save, the held-out songs run forward
// only, every music token once in --window windows after their prefix, against the same
// labels as training (soft with --soft). Printed and logged beside the training loss.
//
// The music prefix is rebuilt from the manifest as compose() in flash-pipeline.h lays it out:
// chat prompt, plan, "\n<abc>\n", score, "</abc>\n\n". The corpus keeps the plan's fields, not
// its text, so the plan is written back in the model's field order, one line per field; the
// model's own wrapping or quoting of a long caption may differ.
//
// Adapter files: blk.<block>.<tensor>.lora_a (r, in) and .lora_b (out, r), F32, plus
// lora.scale (alpha / rank). flash_train_adapter_read and flash_lm_load_lora (lm.h) read them.
// ponytail: no resume; a run restarts from step 0. Add one if runs outgrow an evening.

#include "../flash/flash-contract.h"
#include "../flash/flash-lm-train-stack.h"
#include "../timer.h"

#include <yyjson.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

struct FlashTrainSong {
    std::string          id;
    std::vector<int32_t> seq;      // music prefix then music ids
    int                  n_prefix = 0;  // music starts here
    std::vector<int32_t> soft_id;  // --soft: k vocabulary ids per music token and stop, [M, k]
    std::vector<float>   soft_p;
};

// The data bytes of a .npy file whose dtype is `descr` ("'<i4'" or "'<f4'"), as flash-corpus
// writes them. The shape is the caller's to check against the byte count, or against `header`
// (the dictionary text) when given.
static bool flash_train_read_npy(const std::string & path, const char * descr, std::vector<char> * data,
                                 std::string * header = nullptr) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        return false;
    }
    std::vector<char> raw;
    char              buf[65536];
    for (size_t n; (n = fread(buf, 1, sizeof(buf), f)) > 0;) {
        raw.insert(raw.end(), buf, buf + n);
    }
    fclose(f);
    if (raw.size() < 10 || memcmp(raw.data(), "\x93NUMPY", 6) || raw[6] < 1 || raw[6] > 3 ||
        (raw[6] > 1 && raw.size() < 12)) {
        return false;
    }
    const bool   v1  = raw[6] == 1;
    const size_t len = v1 ? (uint8_t) raw[8] | (size_t) (uint8_t) raw[9] << 8 :
                            (uint8_t) raw[8] | (size_t) (uint8_t) raw[9] << 8 | (size_t) (uint8_t) raw[10] << 16 |
                                (size_t) (uint8_t) raw[11] << 24;
    const size_t off = (v1 ? 10 : 12) + len;
    if (off > raw.size() || std::string(raw.data(), off).find(descr) == std::string::npos) {
        return false;
    }
    data->assign(raw.begin() + off, raw.end());
    if (header) {
        header->assign(raw.data(), off);
    }
    return true;
}

// int32 1-D .npy as flash-corpus writes it.
static bool flash_train_read_npy_i32(const std::string & path, std::vector<int32_t> * out) {
    std::vector<char> raw;
    if (!flash_train_read_npy(path, "'<i4'", &raw) || raw.size() % 4) {
        return false;
    }
    out->resize(raw.size() / 4);
    memcpy(out->data(), raw.data(), raw.size());
    return true;
}

static std::string flash_train_str(yyjson_val * o, const char * k) {
    const char * s = yyjson_get_str(yyjson_obj_get(o, k));
    return s ? s : "";
}

// --soft labels of one song: topk_ids (int32) and topk_probs (float32), both C-order [T, k],
// stored as vocabulary ids and weights, plus a one-hot row for the stop token when the song
// ends on one (weight 0 on the padding). *k is the run's k, 0 until the first song sets it.
static bool flash_train_read_topk(const std::string & corpus, yyjson_val * o, size_t T, int music_first,
                                  int music_count, int stop_id, int * k, FlashTrainSong * s) {
    std::vector<char> ids, ps;
    std::string       hi, hp;
    if (!T || !flash_train_read_npy(corpus + "/" + flash_train_str(o, "topk_ids"), "'<i4'", &ids, &hi) ||
        !flash_train_read_npy(corpus + "/" + flash_train_str(o, "topk_probs"), "'<f4'", &ps, &hp) ||
        ids.size() != ps.size() || ids.size() % (4 * T)) {
        return false;
    }
    const int         kk    = (int) (ids.size() / (4 * T));
    const std::string shape = "'shape': (" + std::to_string(T) + ", " + std::to_string(kk) + ")";
    for (const std::string * h : { &hi, &hp }) {
        if (h->find("'fortran_order': False") == std::string::npos || h->find(shape) == std::string::npos) {
            return false;
        }
    }
    if (kk < 1 || (*k && kk != *k)) {
        return false;
    }
    s->soft_id.resize(ids.size() / 4);
    s->soft_p.resize(ps.size() / 4);
    memcpy(s->soft_id.data(), ids.data(), ids.size());
    memcpy(s->soft_p.data(), ps.data(), ps.size());
    for (int32_t & t : s->soft_id) {
        if (t < 0 || t >= music_count) {
            return false;
        }
        t += music_first;
    }
    if (stop_id >= 0) {
        s->soft_id.insert(s->soft_id.end(), kk, stop_id);
        s->soft_p.push_back(1.0f);
        s->soft_p.insert(s->soft_p.end(), kk - 1, 0.0f);
    }
    *k = kk;
    return true;
}

// The text the music stage continued from, rebuilt from one manifest line.
static std::string flash_train_music_prefix(yyjson_val * o) {
    const std::string caption = flash_train_str(o, "caption"), lyrics = flash_train_str(o, "lyrics");
    const std::string abc     = flash_train_str(o, "abc");
    std::string       plan    = "<think>\n";
    auto              field   = [&](const char * k, const std::string & v) {
        if (!v.empty()) {
            plan += std::string(k) + ": " + v + "\n";
        }
    };
    field("bpm", flash_train_str(o, "plan_bpm"));
    field("caption", flash_train_str(o, "plan_caption"));
    field("duration", flash::duration_text(yyjson_get_num(yyjson_obj_get(o, "plan_duration"))));
    field("keyscale", flash_train_str(o, "plan_key"));
    field("language", flash_train_str(o, "plan_language"));
    field("timesignature", flash_train_str(o, "plan_timesig"));
    plan += "</think>";
    if (abc.empty()) {
        return flash::chat_prompt(caption, lyrics, false) + plan + "\n\n";
    }
    // A score the model closed itself ends in a newline before </abc> (every corpus song so
    // far); one recover_score() cut at a bar line does not, and compose() closed it with
    // "\n</abc>".
    return flash::chat_prompt(caption, lyrics, true) + plan + "\n<abc>\n" + abc +
           (abc.back() == '\n' ? "</abc>\n\n" : "\n</abc>\n\n");
}

struct FlashTrainArgs {
    std::string lm, corpus, out, match;
    int         holdout = 3, rank = 16, steps = 2000, save_every = 250, warmup = 50, window = 512, chunk = 1024;
    int         depth = 2;
    bool        soft  = false;
    float       alpha = 16.0f, lr = 1e-4f, wd = 0.0f;
    uint64_t    seed  = 1;
};

static void flash_train_usage() {
    fprintf(stderr,
            "usage: ace-train flash-lm-train --lm <lm.gguf> --corpus <dir> --out <dir> [--match <text>]\n"
            "         [--holdout 3] [--rank 16] [--alpha 16] [--lr 1e-4] [--wd 0] [--steps 2000]\n"
            "         [--save-every 250] [--warmup 50] [--window 512] [--chunk 1024] [--depth 2] [--seed 1]\n"
            "         [--soft]\n"
            "  --match keeps the songs whose caption contains the text; the last --holdout of them\n"
            "  by id stay out of training and are listed in <out>/songs.json for the listening test;\n"
            "  their cross-entropy prints at the start and at every save.\n"
            "  --soft trains on the manifest's topk_ids / topk_probs (the token head's top-k) as labels.\n");
}

static int cmd_flash_lm_train(int argc, char ** argv) {
    FlashTrainArgs g;
    for (int i = 1; i < argc; i++) {
        auto next = [&](const char * flag) -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "flash-lm-train: %s needs a value\n", flag);
                exit(2);
            }
            return argv[++i];
        };
        const char * k = argv[i];
        if (!strcmp(k, "--lm")) g.lm = next(k);
        else if (!strcmp(k, "--corpus")) g.corpus = next(k);
        else if (!strcmp(k, "--out")) g.out = next(k);
        else if (!strcmp(k, "--match")) g.match = next(k);
        else if (!strcmp(k, "--holdout")) g.holdout = atoi(next(k));
        else if (!strcmp(k, "--rank")) g.rank = atoi(next(k));
        else if (!strcmp(k, "--alpha")) g.alpha = (float) atof(next(k));
        else if (!strcmp(k, "--lr")) g.lr = (float) atof(next(k));
        else if (!strcmp(k, "--wd")) g.wd = (float) atof(next(k));
        else if (!strcmp(k, "--steps")) g.steps = atoi(next(k));
        else if (!strcmp(k, "--save-every")) g.save_every = atoi(next(k));
        else if (!strcmp(k, "--warmup")) g.warmup = atoi(next(k));
        else if (!strcmp(k, "--window")) g.window = atoi(next(k));
        else if (!strcmp(k, "--chunk")) g.chunk = atoi(next(k));
        else if (!strcmp(k, "--depth")) g.depth = atoi(next(k));
        else if (!strcmp(k, "--seed")) g.seed = strtoull(next(k), nullptr, 10);
        else if (!strcmp(k, "--soft")) g.soft = true;
        else {
            fprintf(stderr, "flash-lm-train: unknown argument %s\n", k);
            flash_train_usage();
            return 2;
        }
    }
    if (g.lm.empty() || g.corpus.empty() || g.out.empty() || g.rank < 1 || g.steps < 1 || g.save_every < 1 ||
        g.window < 2 || g.chunk < 1 || g.holdout < 0) {
        flash_train_usage();
        return 2;
    }
    {
        // Claim the run folder: create_directory is one mkdir, so of two runs started on the
        // same --out only one creates it; the other stops before writing anything.
        // Trailing separators off first: the parent of "run/" is "run" itself, which would be
        // created here and then fail the claim.
        while (g.out.size() > 1 && (g.out.back() == '/' || g.out.back() == '\\') && g.out[g.out.size() - 2] != ':') {
            g.out.pop_back();
        }
        std::error_code             ec;
        const std::filesystem::path out(g.out);
        if (out.has_parent_path()) {
            std::filesystem::create_directories(out.parent_path(), ec);
        }
        if (!std::filesystem::create_directory(out, ec)) {
            fprintf(stderr, "flash-lm-train: %s already exists or cannot be created; give each run a new --out\n",
                    g.out.c_str());
            return 1;
        }
    }

    // ── data ──
    FlashTokenizer tok;
    if (!flash_tokenizer_load(&tok, g.lm.c_str())) {
        fprintf(stderr, "flash-lm-train: cannot read the tokenizer from %s\n", g.lm.c_str());
        return 1;
    }
    const auto first_it = tok.bpe.vocab.find("<|00000|>"), last_it = tok.bpe.vocab.find("<|32767|>");
    if (first_it == tok.bpe.vocab.end() || last_it == tok.bpe.vocab.end()) {
        fprintf(stderr, "flash-lm-train: the tokenizer has no music tokens\n");
        return 1;
    }
    const int music_first = first_it->second, music_count = last_it->second - first_it->second + 1;
    const auto eos_it = tok.bpe.vocab.find("<|endoftext|>"), end_it = tok.bpe.vocab.find("<|im_end|>");
    if (eos_it == tok.bpe.vocab.end() || end_it == tok.bpe.vocab.end()) {
        fprintf(stderr, "flash-lm-train: the tokenizer has no stop tokens\n");
        return 1;
    }
    const int im_end = end_it->second;
    int       n_stopped = 0, n_unsure = 0, soft_k = 0, soft_bad = 0;

    std::vector<FlashTrainSong> songs;
    {
        FILE * f = fopen((g.corpus + "/manifest.jsonl").c_str(), "rb");
        if (!f) {
            fprintf(stderr, "flash-lm-train: no manifest.jsonl in %s\n", g.corpus.c_str());
            return 1;
        }
        std::string line;
        for (int ch; (ch = fgetc(f)) != EOF || !line.empty();) {
            if (ch != '\n' && ch != EOF) {
                line += (char) ch;
                continue;
            }
            yyjson_doc * doc = yyjson_read(line.data(), line.size(), 0);
            line.clear();
            if (!doc) {
                continue;
            }
            yyjson_val * o = yyjson_doc_get_root(doc);
            if (g.match.empty() || flash_train_str(o, "caption").find(g.match) != std::string::npos) {
                FlashTrainSong       s;
                std::vector<int32_t> music;
                s.id = flash_train_str(o, "id");
                // How the music ended. Newer rows say (music_end: the stop token, "length" or
                // "context"). For older rows, a song shorter than its limit (compose: floor(seconds
                // * 25), else the 600 s cap) ended on a stop token unless the LM's context ran out
                // first; the context left is known only roughly, since the prefix is rebuilt, so a
                // song within 512 tokens of it gets no stop label. The stop is <|im_end|>: the base
                // model gives it about -0.3 log-probability there and <|endoftext|> about -25.
                const double      secs     = yyjson_get_num(yyjson_obj_get(o, "seconds_requested"));
                const int         limit    = secs > 0 ? (int) std::floor(secs * flash::token_rate) : flash::max_music_tokens;
                const int         capacity = std::min((int) GGML_PAD(limit + flash::plan_limit + flash::score_limit + 4608, 256), 24576);
                const std::string ended    = flash_train_str(o, "music_end");
                int               stop_id  = -1;  // -1: no stop, -2: unknown, so no label
                if (!flash_train_read_npy_i32(g.corpus + "/" + flash_train_str(o, "tokens"), &music) ||
                    (int) music.size() + 1 < g.window) {
                    fprintf(stderr, "flash-lm-train: %s: tokens unreadable or shorter than the window, skipped\n",
                            s.id.c_str());
                } else {
                    for (int id : flash_tokenizer_encode(&tok, flash_train_music_prefix(o))) {
                        s.seq.push_back(id);
                    }
                    s.n_prefix = (int) s.seq.size();
                    bool ok    = true;
                    for (int32_t t : music) {
                        ok = ok && t >= 0 && t < music_count;
                        s.seq.push_back(music_first + t);
                    }
                    if (!ended.empty()) {
                        const auto it = tok.bpe.vocab.find(ended);
                        stop_id       = ended == "length" || ended == "context" ? -1 :
                                        it != tok.bpe.vocab.end() && (it->second == im_end || it->second == eos_it->second) ? it->second : -2;
                    } else if ((int) music.size() < limit) {
                        stop_id = (int) music.size() + 512 < capacity - s.n_prefix ? im_end : -2;
                    }
                    if (stop_id >= 0) {
                        s.seq.push_back(stop_id);
                    }
                    if (ok && (int) s.seq.size() - s.n_prefix >= g.window) {
                        // A song the hard arm trains on must have valid top-k, or the run stops:
                        // skipping it would move the held-out split, which is by id.
                        if (g.soft && !flash_train_read_topk(g.corpus, o, music.size(), music_first, music_count, stop_id,
                                                             &soft_k, &s)) {
                            fprintf(stderr, "flash-lm-train: %s: topk_ids / topk_probs missing, unreadable, not C-order "
                                            "[%zu, k] with one k for every song, or an id outside the music tokens\n",
                                    s.id.c_str(), music.size());
                            soft_bad++;
                        } else {
                            n_stopped += stop_id >= 0;
                            n_unsure += stop_id == -2;
                            songs.push_back(std::move(s));
                        }
                    } else {
                        fprintf(stderr, "flash-lm-train: %s: a music token is outside the vocabulary, skipped\n",
                                s.id.c_str());
                    }
                }
            }
            yyjson_doc_free(doc);
            if (ch == EOF) {
                break;
            }
        }
        fclose(f);
    }
    if (soft_bad) {
        fprintf(stderr, "flash-lm-train: %d songs have no valid top-k labels; stopping\n", soft_bad);
        return 1;
    }
    std::sort(songs.begin(), songs.end(), [](const FlashTrainSong & a, const FlashTrainSong & b) { return a.id < b.id; });
    if ((int) songs.size() <= g.holdout) {
        fprintf(stderr, "flash-lm-train: %zu songs match, need more than the %d held out\n", songs.size(), g.holdout);
        return 1;
    }
    const int n_train = (int) songs.size() - g.holdout;
    {
        FILE * f = fopen((g.out + "/songs.json").c_str(), "wb");
        if (f) {
            fprintf(f, "{\"match\": \"%s\", \"train\": [", g.match.c_str());
            for (int i = 0; i < (int) songs.size(); i++) {
                fprintf(f, "%s\"%s\"", i == n_train ? "], \"holdout\": [" : i ? ", " : "", songs[i].id.c_str());
            }
            fprintf(f, "%s]}\n", g.holdout ? "" : "], \"holdout\": [");
            fclose(f);
        }
    }
    size_t music_tokens = 0, longest = 0;
    for (int i = 0; i < n_train; i++) {
        music_tokens += songs[i].seq.size() - songs[i].n_prefix;
        longest = std::max(longest, songs[i].seq.size());
    }
    printf("flash-lm-train: %d training songs (%zu music tokens, longest sequence %zu), %d held out; of all %zu "
           "matching songs %d end on a stop token, %d have an unknown end and no stop label\n", n_train, music_tokens,
           longest, g.holdout, songs.size(), n_stopped, n_unsure);
    if (g.soft) {
        printf("flash-lm-train: soft labels, top-%d per token\n", soft_k);
    }

    // ── model, adapter, optimiser ──
    ggml_backend_load_all();
    ggml_backend_t be = ggml_backend_init_best();
    if (!be) {
        fprintf(stderr, "flash-lm-train: no backend\n");
        return 1;
    }
    FlashLM           m;
    FlashTrainAdapter a;
    if (!flash_train_load(&m, g.lm.c_str(), be, false, g.depth) || !flash_train_adapter_init(&a, &m, be, g.rank, g.alpha)) {
        ggml_backend_free(be);
        return 1;
    }
    if ((int) longest > m.n_ctx_train) {
        fprintf(stderr, "flash-lm-train: a song is longer than the model's %d-token context\n", m.n_ctx_train);
        return 1;
    }
    std::string err;
    if (!flash_train_probe(&m, &a, be, &err)) {
        fprintf(stderr, "flash-lm-train: supports_op probe failed: %s\n", err.c_str());
        return 1;
    }
    printf("flash-lm-train: %s, depth %d, rank %d, alpha %g; every node of a step runs on the backend\n",
           ggml_backend_name(be), g.depth, g.rank, g.alpha);
    // The music stage's softmax: the music rows and both stop tokens (sampler.h offers the
    // recipe's stops beside its range), so the loss sees when a song ends.
    FlashTrainHead   head;
    std::vector<int> head_ids;
    for (int i = 0; i < music_count; i++) {
        head_ids.push_back(music_first + i);
    }
    head_ids.push_back(eos_it->second);
    head_ids.push_back(im_end);
    if (!flash_train_head_init(&head, &m, be, head_ids)) {
        fprintf(stderr, "flash-lm-train: cannot build the head\n");
        return 1;
    }

    std::mt19937_64                     rng(g.seed);
    std::vector<ggml_tensor *>          params, grads;
    for (int il = 0; il < m.n_layer; il++) {
        for (int s = 0; s < FLASH_LORA_SLOTS; s++) {
            const FlashLoraPair & p = a.w[il].f[s];
            if (!p.a) {
                continue;
            }
            params.insert(params.end(), { p.a, p.b });
            grads.insert(grads.end(), { a.grad[il].f[s].a, a.grad[il].f[s].b });
            // A: PEFT's Kaiming-uniform bound 1 / sqrt(in); B stays zero
            std::uniform_real_distribution<float> u(-1.0f / sqrtf((float) p.a->ne[0]), 1.0f / sqrtf((float) p.a->ne[0]));
            std::vector<float>                    init(ggml_nelements(p.a));
            for (float & v : init) {
                v = u(rng);
            }
            ggml_backend_tensor_set(p.a, init.data(), 0, ggml_nbytes(p.a));
        }
    }
    ggml_init_params      oip = { (2 * params.size() + 1) * ggml_tensor_overhead() + 1024, nullptr, true };
    ggml_context *        octx = ggml_init(oip);
    std::vector<ggml_tensor *> mom_m, mom_v;
    for (ggml_tensor * p : params) {
        mom_m.push_back(ggml_dup_tensor(octx, p));
        mom_v.push_back(ggml_dup_tensor(octx, p));
    }
    ggml_tensor *         hyper = ggml_new_tensor_1d(octx, GGML_TYPE_F32, 7);
    ggml_backend_buffer_t obuf  = ggml_backend_alloc_ctx_tensors(octx, be);
    if (!obuf) {
        fprintf(stderr, "flash-lm-train: cannot allocate the optimiser state\n");
        return 1;
    }
    ggml_backend_buffer_clear(obuf, 0);

    // ── steps ──
    FILE *         logf = fopen((g.out + "/train_log.jsonl").c_str(), "ab");
    FlashTrainExec x;
    x.backend          = be;
    double ema         = 0;
    auto   fail        = [&](const char * what) {
        fprintf(stderr, "flash-lm-train: %s: %s\n", what, x.error.c_str());
        return 1;
    };
    // A window's labels: music token o onwards, hard or soft.
    auto set_window = [&](FlashTrainWindow * w, const FlashTrainSong & s, int o) {
        const int P = s.n_prefix - 1 + o;  // the window's first input predicts music token o
        return flash_train_window_set(w, &m, s.seq.data() + P, s.seq.data() + P + 1,
                                      g.soft ? s.soft_id.data() + (size_t) o * soft_k : nullptr,
                                      g.soft ? s.soft_p.data() + (size_t) o * soft_k : nullptr, soft_k);
    };
    // The detached prefix seq[0, P), chunk by chunk; each chunk leaves its state in the next
    // one's canvases and the last in win's.
    auto run_prefix = [&](const FlashTrainSong & s, int P, FlashTrainWindow * win) {
        FlashTrainWindow cur;
        bool             ok = P == 0 || flash_train_window_init(&cur, &m, be, std::min(g.chunk, P), 0, false, false);
        for (int pos = 0; ok && P > 0;) {
            const int        c = cur.n;
            FlashTrainWindow nw;
            const bool       last = pos + c >= P;
            ok = (last || flash_train_window_init(&nw, &m, be, std::min(g.chunk, P - pos - c), pos + c, false, false)) &&
                 flash_train_window_set(&cur, &m, s.seq.data() + pos, nullptr) &&
                 flash_train_forward(&x, &m, &a, &cur, last ? win : &nw);
            flash_train_window_free(&cur);
            pos += c;
            if (!ok) {
                flash_train_window_free(&nw);
                break;
            }
            if (last) {
                break;
            }
            cur = nw;  // takes ownership; nw is not freed
        }
        return ok;
    };
    // Mean cross-entropy over every music token of the held-out songs, forward only: each song's
    // prefix once, then its music in --window windows, each window's state the next one's prefix.
    auto holdout_loss = [&](int step, double train_avg) {
        if (g.holdout == 0) {
            return true;
        }
        Timer  t;
        double sum = 0;
        size_t n   = 0;
        for (int i = n_train; i < (int) songs.size(); i++) {
            const FlashTrainSong & s = songs[i];
            const int              M = (int) s.seq.size() - s.n_prefix;
            FlashTrainWindow       cur;
            bool ok = flash_train_window_init(&cur, &m, be, std::min(g.window, M), s.n_prefix - 1, false, false, &head) &&
                      run_prefix(s, s.n_prefix - 1, &cur);
            for (int o = 0; ok && o < M;) {
                const int        c = cur.n;
                FlashTrainWindow nw;
                const bool       last = o + c >= M;
                float            l    = 0;
                ok = (last || flash_train_window_init(&nw, &m, be, std::min(g.window, M - o - c), s.n_prefix - 1 + o + c,
                                                      false, false, &head)) &&
                     set_window(&cur, s, o) && flash_train_forward(&x, &m, &a, &cur, last ? nullptr : &nw) &&
                     flash_train_window_loss(&x, &m, &cur, &l);
                flash_train_window_free(&cur);
                if (!ok) {
                    flash_train_window_free(&nw);
                    break;
                }
                sum += (double) l * c;
                n += c;
                o += c;
                cur = nw;  // takes ownership (empty after the last window)
            }
            flash_train_window_free(&cur);
            if (!ok) {
                fprintf(stderr, "flash-lm-train: held-out song %s: %s\n", s.id.c_str(), x.error.c_str());
                return false;
            }
        }
        const double ce = sum / (double) n;
        printf("holdout step %d: cross-entropy %.4f over %zu tokens of %d songs (train avg %.4f) %.0f ms\n", step, ce, n,
               g.holdout, train_avg, t.ms());
        fflush(stdout);
        if (logf) {
            fprintf(logf, "{\"step\": %d, \"holdout_loss\": %.6f, \"holdout_tokens\": %zu, \"train_avg\": %.6f}\n", step, ce, n,
                    train_avg);
            fflush(logf);
        }
        return true;
    };
    if (!holdout_loss(0, 0.0)) {
        return 1;
    }
    for (int step = 1; step <= g.steps; step++) {
        Timer                  t;
        const FlashTrainSong & s = songs[rng() % n_train];
        const int              M = (int) s.seq.size() - s.n_prefix;
        const int              W = std::min(g.window, M);
        const int              o = (int) (rng() % (uint64_t) (M - W + 1));
        const int              P = s.n_prefix - 1 + o;  // the window's first input predicts music token o

        FlashTrainWindow win;
        if (!flash_train_window_init(&win, &m, be, W, P, true, true, &head) || !set_window(&win, s, o)) {
            return 1;
        }
        float loss = 0;
        if (!run_prefix(s, P, &win)) {
            return fail("prefix forward");
        }
        flash_train_adapter_zero_grad(&a);
        if (!flash_train_forward(&x, &m, &a, &win, nullptr) || !flash_train_backward(&x, &m, &a, &win, &loss)) {
            return fail("window");
        }
        flash_train_window_free(&win);
        if (!std::isfinite(loss)) {
            fprintf(stderr, "flash-lm-train: step %d loss is not finite; stopping\n", step);
            return 1;
        }

        const float lr     = g.lr * std::min(1.0f, (float) step / (float) std::max(1, g.warmup));
        const float b1 = 0.9f, b2 = 0.999f;
        const float h[7]   = { lr, b1, b2, 1e-8f, g.wd, 1.0f / (1.0f - powf(b1, (float) step)),
                               1.0f / (1.0f - powf(b2, (float) step)) };
        ggml_backend_tensor_set(hyper, h, 0, sizeof(h));
        {
            FlashTrainCtx c;
            ggml_cgraph * gf = ggml_new_graph_custom(c.ctx, 2048, false);
            for (size_t i = 0; i < params.size(); i++) {
                ggml_build_forward_expand(gf, ggml_opt_step_adamw(c.ctx, params[i], grads[i], mom_m[i], mom_v[i], hyper));
            }
            if (!flash_train_compute(&x, gf, false, "AdamW")) {
                return fail("optimiser");
            }
        }
        ggml_backend_synchronize(be);
        ema = step == 1 ? loss : 0.98 * ema + 0.02 * loss;
        const double ms = t.ms();
        printf("step %d/%d loss %.4f (avg %.4f) lr %.2e song %s prefix %d %.0f ms\n", step, g.steps, loss, ema, lr,
               s.id.c_str(), P, ms);
        fflush(stdout);
        if (logf) {
            fprintf(logf, "{\"step\": %d, \"loss\": %.6f, \"lr\": %.3e, \"song\": \"%s\", \"prefix\": %d, \"ms\": %.0f}\n",
                    step, loss, lr, s.id.c_str(), P, ms);
            fflush(logf);
        }
        if (step % g.save_every == 0 || step == g.steps) {
            char name[64];
            snprintf(name, sizeof(name), "/adapter-step%06d.safetensors", step);
            if (!flash_train_adapter_save(&a, &m, (g.out + name).c_str())) {
                fprintf(stderr, "flash-lm-train: cannot write %s\n", name + 1);
                return 1;
            }
            printf("saved %s\n", name + 1);
            if (!holdout_loss(step, ema)) {
                return 1;
            }
        }
    }
    if (logf) {
        fclose(logf);
    }
    flash_train_exec_free(&x);
    ggml_backend_buffer_free(obuf);
    ggml_free(octx);
    flash_train_adapter_free(&a);
    flash_train_head_free(&head);
    flash_train_unload(&m);
    ggml_backend_free(be);
    return 0;
}
