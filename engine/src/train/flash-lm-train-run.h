#pragma once
// ace-train flash-lm-train: an adapter (LoRA, DoRA or LoKr: --adapter-type) on the ACE Music v1
// Flash LM over corpus songs with exact music tokens (flash-corpus: manifest.jsonl plus
// tokens/<id>.npy).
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
// Scores: a manifest line with an `abc` score (flash-prepare copies the dataset's sidecar) trains
// both ways, as YuE2's --abc-dropout does. On a music step such a song goes without its score
// with --abc-dropout's chance, else with it in the prefix; a song without one always goes
// without. Every --score-every-th step is a score step instead: a song with a score, a window of
// --score-window score tokens at a random offset after the prefix through "<abc>\n" (tokenised
// apart from the score, as the score stage samples it), targets through the last token of
// </abc>, cross-entropy over the whole vocabulary. A score over the score stage's 8,192 tokens,
// or one that takes the sequence past the context, is dropped and the song trains without it.
// A corpus without scores draws and trains exactly as before, and its states stay resumable.
//
// Held-out loss: before the first step and at every save, the held-out songs run forward
// only, every music token once in --window windows after their prefix without a score,
// against the same labels as training (soft with --soft). Printed and logged beside the
// training loss. Held-out songs with a score also print their music without and with it, and
// their score's own cross-entropy.
//
// The music prefix is rebuilt from the manifest as compose() in flash-pipeline.h lays it out:
// chat prompt, plan, "\n<abc>\n", score, "</abc>\n\n". A manifest line with plan_text
// (flash-prepare --plan-lm: the plan the base LM wrote, verbatim) uses it as it is. Otherwise
// the plan is written back from its fields in the model's field order, one line per field; the
// model's own wrapping or quoting of a long caption may differ.
//
// Adapter files: blk.<block>.<tensor>.lora_a (r, in) and .lora_b (out, r), F32, plus
// lora.scale (alpha / rank); DoRA adds .lora_magnitude_vector (out), LoKr has the factor keys of
// flash/flash-adapter-sites.h instead. flash_train_adapter_read and flash_lm_load_lora (lm.h)
// read them. DoRA refreshes its detached norm after every step (the step time includes it).
// LoKr: --lokr-dim (default --rank) and --lokr-factor split each matrix as LyCORIS does, at
// scale alpha / dim (1 where w2 stays whole).
//
// Run control, with the YuE2 joint trainer's event names. Every save also writes
// state-stepNNNNNN.bin: the adapter, both AdamW moments, the step, the loss average and the
// draw generator, so --resume <state> continues the run exactly (the songs, offsets and
// losses an unbroken run would have had). The state names the recipe and songs it was
// trained on, and a resume with other ones is refused; --steps, --save-every and --pause-at
// may change. --pause-at N saves at step N and exits 0 with a paused event. A stop request
// (an <out>/STOP file, or Ctrl+C) finishes the current step, saves (or reuses a save just
// made), and exits 130 with a cancelled event. <out>/run.lock is held while a process runs,
// so two segments never share a folder. stdout carries one JSON object per event, beside the human lines:
//   {"stage":"load","step":start,"total":steps,"device":...,"songs":n,"holdout":n}
//   {"stage":"lm","step":n,"total":steps,"loss":l,"avg":ema,"lr":lr,"step_ms":ms}
//   {"stage":"score","step":n,"total":steps,"loss":l,"lr":lr,"step_ms":ms}   a score step
//   {"stage":"holdout","step":n,"ce":ce,"tokens":n[,"ce_abc_off","ce_abc_on","score_ce","score_tokens"]}
//   {"stage":"checkpoint","step":n,"adapter":path,"state":path}
//   {"stage":"paused","step":n,"resume":state path}     exit 0
//   {"stage":"cancelled","step":n,"resume":state path or null before any step}  exit 130
//   {"stage":"done","step":n}                           exit 0
// --stats-every N (0, the default, adds nothing) adds to every lm and score event the window's
// "prefix" (tokens before it) and to lm events "abc" (trained after its score), and every Nth
// step "grad_norm" (global L2 norm of the step's gradient) and "adapter_norm" (of every
// factor, after the update); the norms go to train_log.jsonl too. FLASH_TRAIN_PROFILE=1 prints
// a per-step profile (flash-lm-train-stack.h) at the end, the first step left out as warm-up.

#include "../flash/flash-contract.h"
#include "../flash/flash-lm-train-stack.h"
#include "../timer.h"

#include <yyjson.h>

#ifdef _WIN32
#    include <fcntl.h>
#    include <io.h>
#    include <share.h>
#    include <sys/stat.h>
#    include <windows.h>
#else
#    include <fcntl.h>
#    include <sys/file.h>
#    include <unistd.h>
#endif

#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static volatile std::sig_atomic_t g_flash_train_stop = 0;

struct FlashTrainSong {
    std::string          id;
    std::vector<int32_t> seq;      // music prefix without a score, then music ids
    int                  n_prefix = 0;  // music starts here
    std::vector<int32_t> soft_id;  // --soft: k vocabulary ids per music token and stop, [M, k]
    std::vector<float>   soft_p;
    // A song with a score: the music prefix with the score in it, then the same music ids; and the
    // score stage's sequence, the prompt and plan through "<abc>\n", then the score through
    // </abc>. Both empty for a song without one.
    std::vector<int32_t> seq_abc, score;
    int                  n_prefix_abc = 0, n_score_prefix = 0;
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

// One manifest line's plan: plan_text as the model wrote it, else written back from its fields.
static std::string flash_train_plan(yyjson_val * o) {
    std::string plan  = flash_train_str(o, "plan_text");
    auto        field = [&](const char * k, const std::string & v) {
        if (!v.empty()) {
            plan += std::string(k) + ": " + v + "\n";
        }
    };
    if (plan.empty()) {
        plan = "<think>\n";
        field("bpm", flash_train_str(o, "plan_bpm"));
        field("caption", flash_train_str(o, "plan_caption"));
        field("duration", flash::duration_text(yyjson_get_num(yyjson_obj_get(o, "plan_duration"))));
        field("keyscale", flash_train_str(o, "plan_key"));
        field("language", flash_train_str(o, "plan_language"));
        field("timesignature", flash_train_str(o, "plan_timesig"));
        plan += "</think>";
    }
    return plan;
}

// The score stage's prefix: what compose() samples the score after.
static std::string flash_train_score_prefix(yyjson_val * o) {
    return flash::chat_prompt(flash_train_str(o, "caption"), flash_train_str(o, "lyrics"), true) + flash_train_plan(o) +
           "\n<abc>\n";
}

// A score through its closing tag. A score the model closed itself ends in a newline before
// </abc> (every corpus song so far, and every prepared sidecar); one recover_score() cut at a bar
// line does not, and compose() closed it with "\n</abc>".
static std::string flash_train_score_text(const std::string & abc) {
    return abc + (abc.back() == '\n' ? "</abc>" : "\n</abc>");
}

// The text the music stage continued from, rebuilt from one manifest line: with the line's score
// (abc) when it has one and `with_score`, else the conversation without one (use_abc: false).
static std::string flash_train_music_prefix(yyjson_val * o, bool with_score) {
    const std::string abc = flash_train_str(o, "abc");
    if (abc.empty() || !with_score) {
        return flash::chat_prompt(flash_train_str(o, "caption"), flash_train_str(o, "lyrics"), false) +
               flash_train_plan(o) + "\n\n";
    }
    return flash_train_score_prefix(o) + flash_train_score_text(abc) + "\n\n";
}

// A draw that depends only on (seed, stream, i): splitmix64's finaliser over their mix.
static uint64_t flash_train_hash(uint64_t seed, uint64_t stream, uint64_t i) {
    uint64_t z = seed + 0x9E3779B97F4A7C15ull * (i * 8 + stream + 1);
    z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z          = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static std::string flash_train_json_str(const std::string & v) {
    std::string o = "\"";
    for (unsigned char c : v) {
        if (c == '"' || c == '\\') {
            o += '\\';
            o += (char) c;
        } else if (c < 0x20) {
            char b[8];
            snprintf(b, sizeof(b), "\\u%04x", c);
            o += b;
        } else {
            o += (char) c;
        }
    }
    return o + "\"";
}

// Hold <dir>/run.lock for the life of the process, so two segments never write one run
// folder. The OS drops the lock when the process ends, so a crash leaves nothing to clean.
static bool flash_train_lock(const std::string & dir) {
    const std::string path = dir + "/run.lock";
#ifdef _WIN32
    int fd = -1;
    return _sopen_s(&fd, path.c_str(), _O_CREAT | _O_RDWR, _SH_DENYRW, _S_IREAD | _S_IWRITE) == 0;
#else
    const int fd = open(path.c_str(), O_CREAT | O_RDWR, 0644);
    return fd >= 0 && flock(fd, LOCK_EX | LOCK_NB) == 0;
#endif
}

// A 64-bit digest of a file's bytes, a word at a time (multiply, xorshift; both bijective, so
// any one changed word changes it). Not cryptographic: it tells a resume that the weights
// changed, at about disk speed.
static bool flash_train_file_digest(const std::string & path, uint64_t * out) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        return false;
    }
    std::vector<uint64_t> buf(1 << 21);
    uint64_t              h = 1469598103934665603ull, total = 0;
    for (size_t n; (n = fread(buf.data(), 1, buf.size() * 8, f)) > 0;) {
        if (n % 8) {
            memset((char *) buf.data() + n, 0, 8 - n % 8);
        }
        for (size_t i = 0; i < (n + 7) / 8; i++) {
            h = (h ^ buf[i]) * 1099511628211ull;
            h ^= h >> 29;
        }
        total += n;
    }
    const bool ok = !ferror(f);
    fclose(f);
    *out = h ^ total;
    return ok;
}

// Resume state: the identity line, the step, the loss average, the draw generator (and a
// second one, flash-dit-train's flow-time draws, when given), then each tensor's bytes
// (adapter pairs, first moments, second moments). Written to .tmp and renamed, so a state file
// is either whole or absent.
static const char flash_train_state_magic[8] = { 'F', 'L', 'M', 'T', 'R', 'S', '1', '\0' };

static bool flash_train_state_save(const std::string & path, const std::string & ident, int step, double ema,
                                   const std::mt19937_64 & rng, const std::vector<ggml_tensor *> & ts,
                                   const std::mt19937 * rng2 = nullptr) {
    std::ostringstream r;
    r << rng;
    if (rng2) {
        r << ' ' << *rng2;
    }
    const std::string rs  = r.str();
    const std::string tmp = path + ".tmp";
    FILE *            f   = fopen(tmp.c_str(), "wb");
    if (!f) {
        return false;
    }
    auto put = [&](const void * p, size_t n) { return fwrite(p, 1, n, f) == n; };
    auto str = [&](const std::string & v) {
        const uint64_t n = v.size();
        return put(&n, 8) && put(v.data(), v.size());
    };
    const int32_t st = step;
    bool          ok = put(flash_train_state_magic, 8) && str(ident) && put(&st, 4) && put(&ema, 8) && str(rs);
    std::vector<char> buf;
    for (ggml_tensor * t : ts) {
        const uint64_t n = ggml_nbytes(t);
        buf.resize(n);
        ggml_backend_tensor_get(t, buf.data(), 0, n);
        ok = ok && put(&n, 8) && put(buf.data(), n);
    }
    ok = fclose(f) == 0 && ok;
    std::error_code ec;
    if (ok) {
        std::filesystem::rename(tmp, path, ec);
    }
    if (!ok || ec) {
        std::filesystem::remove(tmp, ec);
        return false;
    }
    return true;
}

static bool flash_train_state_load(const std::string & path, const std::string & ident, int * step, double * ema,
                                   std::mt19937_64 * rng, const std::vector<ggml_tensor *> & ts,
                                   std::mt19937 * rng2 = nullptr, const char * who = "flash-lm-train") {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "%s: cannot open %s\n", who, path.c_str());
        return false;
    }
    auto get = [&](void * p, size_t n) { return fread(p, 1, n, f) == n; };
    auto str = [&](std::string * v) {
        uint64_t n = 0;
        if (!get(&n, 8) || n > (1u << 20)) {
            return false;
        }
        v->resize(n);
        return get(v->data(), n);
    };
    char        magic[8];
    std::string id, rs;
    int32_t     st = 0;
    // States are saved after a step, so the step is at least 1.
    bool        ok = get(magic, 8) && !memcmp(magic, flash_train_state_magic, 8) && str(&id) && get(&st, 4) &&
              st >= 1 && get(ema, 8) && str(&rs);
    if (ok && id != ident) {
        fprintf(stderr, "%s: %s was trained with\n  %s\nand this run is\n  %s\n", who, path.c_str(), id.c_str(),
                ident.c_str());
        fclose(f);
        return false;
    }
    std::vector<char> buf;
    for (size_t i = 0; ok && i < ts.size(); i++) {
        uint64_t n = 0;
        ok         = get(&n, 8) && n == ggml_nbytes(ts[i]);
        if (ok) {
            buf.resize(n);
            ok = get(buf.data(), n);
            ggml_backend_tensor_set(ts[i], buf.data(), 0, n);
        }
    }
    char extra;
    ok = ok && fread(&extra, 1, 1, f) == 0;
    fclose(f);
    if (ok) {
        std::istringstream r(rs);
        r >> *rng;
        if (rng2) {
            r >> *rng2;
        }
        ok    = !r.fail();
        *step = st;
    }
    if (!ok) {
        fprintf(stderr, "%s: %s is not a whole %s state for this adapter\n", who, path.c_str(), who);
    }
    return ok;
}

struct FlashTrainArgs {
    std::string lm, corpus, out, match, resume, device, trigger;
    int         holdout = 3, rank = 16, steps = 2000, save_every = 250, warmup = 50, window = 512, chunk = 1024;
    int         depth = 2, pause_at = 0, score_every = 5, score_window = 256, stats_every = 0;
    int         lokr_dim = 0, lokr_factor = 8;  // lokr_dim 0: --rank
    std::string adapter_type = "lora";
    bool        soft  = false;
    float       alpha = 16.0f, lr = 1e-4f, wd = 0.0f, abc_dropout = 0.5f;
    uint64_t    seed  = 1;
};

static void flash_train_usage() {
    fprintf(stderr,
            "usage: ace-train flash-lm-train --lm <lm.gguf> --corpus <dir> --out <dir> [--match <text>]\n"
            "         [--holdout 3] [--rank 16] [--alpha 16] [--lr 1e-4] [--wd 0] [--steps 2000]\n"
            "         [--save-every 250] [--warmup 50] [--window 512] [--chunk 1024] [--depth 2] [--seed 1]\n"
            "         [--soft] [--abc-dropout 0.5] [--score-every 5] [--score-window 256]\n"
            "         [--device <name>] [--pause-at N] [--resume <state-stepN.bin>] [--stats-every N]\n"
            "         [--adapter-type lora|lokr|dora] [--lokr-dim N] [--lokr-factor 8] [--trigger <phrase>]\n"
            "  --match keeps the songs whose caption contains the text; the last --holdout of them\n"
            "  by id stay out of training and are listed in <out>/songs.json for the listening test;\n"
            "  their cross-entropy prints at the start and at every save.\n"
            "  --soft trains on the manifest's topk_ids / topk_probs (the token head's top-k) as labels.\n"
            "  Songs whose manifest line has a score (abc): --abc-dropout is the chance a music step\n"
            "  trains such a song without it (a song without one always does). Every --score-every-th\n"
            "  step (0 = never, else at least 2) trains the score instead: --score-window tokens of it over the whole\n"
            "  vocabulary, as the score stage samples it.\n"
            "  --device picks a ggml device (CUDA0, Vulkan0, MTL0, CPU); default the best one.\n"
            "  --pause-at N saves at step N and exits 0. --resume continues from a saved state with the\n"
            "  same recipe and songs; --out defaults to the state's folder. <out>/STOP or Ctrl+C saves\n"
            "  after the current step and exits 130.\n"
            "  --stats-every N adds prefix and abc to every step event, and the gradient and adapter\n"
            "  norms every N steps (0 = off).\n"
            "  --adapter-type: lora (default), dora (LoRA plus a trained magnitude per output row) or\n"
            "  lokr (Kronecker factors: --lokr-dim, default --rank, and --lokr-factor, -1 = no cap).\n");
}

// --adapter-type as a FlashAdapterKind, or -1.
static int flash_train_adapter_kind(const std::string & t) {
    return t == "lora" ? FLASH_ADAPTER_LORA : t == "lokr" ? FLASH_ADAPTER_LOKR : t == "dora" ? FLASH_ADAPTER_DORA : -1;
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
        else if (!strcmp(k, "--abc-dropout")) g.abc_dropout = (float) atof(next(k));
        else if (!strcmp(k, "--score-every")) g.score_every = atoi(next(k));
        else if (!strcmp(k, "--score-window")) g.score_window = atoi(next(k));
        else if (!strcmp(k, "--device")) g.device = next(k);
        else if (!strcmp(k, "--pause-at")) g.pause_at = atoi(next(k));
        else if (!strcmp(k, "--resume")) g.resume = next(k);
        else if (!strcmp(k, "--stats-every")) g.stats_every = atoi(next(k));
        else if (!strcmp(k, "--adapter-type")) g.adapter_type = next(k);
        else if (!strcmp(k, "--trigger")) g.trigger = next(k);
        else if (!strcmp(k, "--lokr-dim")) g.lokr_dim = atoi(next(k));
        else if (!strcmp(k, "--lokr-factor")) g.lokr_factor = atoi(next(k));
        else {
            fprintf(stderr, "flash-lm-train: unknown argument %s\n", k);
            flash_train_usage();
            return 2;
        }
    }
    if (!g.resume.empty() && g.out.empty()) {
        g.out = std::filesystem::path(g.resume).parent_path().string();
        if (g.out.empty()) {
            g.out = ".";
        }
    }
    if (g.lm.empty() || g.corpus.empty() || g.out.empty() || g.rank < 1 || g.steps < 1 || g.save_every < 1 ||
        g.window < 2 || g.chunk < 1 || g.holdout < 0 || g.pause_at < 0 || !(g.abc_dropout >= 0.0f && g.abc_dropout <= 1.0f) ||
        g.score_every < 0 || g.score_every == 1 || g.score_window < 2 || g.stats_every < 0 ||
        flash_train_adapter_kind(g.adapter_type) < 0 || g.lokr_dim < 0 || g.lokr_dim > 65536 ||
        g.lokr_factor == 0 || g.lokr_factor < -1 || g.lokr_factor > 65536) {
        flash_train_usage();
        return 2;
    }
    const int kind = flash_train_adapter_kind(g.adapter_type);
    const int dim  = kind == FLASH_ADAPTER_LOKR && g.lokr_dim > 0 ? g.lokr_dim : g.rank;  // rank, or the LoKr dim
    if (kind == FLASH_ADAPTER_DORA && !(g.alpha > 0.0f)) {
        // generation splits a DoRA site's strength by the file's alpha / rank
        fprintf(stderr, "flash-lm-train: --adapter-type dora needs --alpha above 0\n");
        return 2;
    }
    if (!g.resume.empty()) {
        // A resume continues in its folder (or a new one); nothing to claim.
        std::error_code ec;
        std::filesystem::create_directories(g.out, ec);
        if (!std::filesystem::is_directory(g.out, ec)) {
            fprintf(stderr, "flash-lm-train: cannot create %s\n", g.out.c_str());
            return 1;
        }
    } else {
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
    // Fresh or resumed, this process owns the folder until it exits.
    if (!flash_train_lock(g.out)) {
        fprintf(stderr, "flash-lm-train: another run holds %s\n", g.out.c_str());
        return 1;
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
    int       n_stopped = 0, n_unsure = 0, soft_k = 0, soft_bad = 0, n_score_long = 0;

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
                const std::string abc      = flash_train_str(o, "abc");
                int               stop_id  = -1;  // -1: no stop, -2: unknown, so no label
                if (!flash_train_read_npy_i32(g.corpus + "/" + flash_train_str(o, "tokens"), &music) ||
                    (int) music.size() + 1 < g.window) {
                    fprintf(stderr, "flash-lm-train: %s: tokens unreadable or shorter than the window, skipped\n",
                            s.id.c_str());
                } else {
                    for (int id : flash_tokenizer_encode(&tok, flash_train_music_prefix(o, false))) {
                        s.seq.push_back(id);
                    }
                    s.n_prefix = (int) s.seq.size();
                    std::vector<int32_t> pre_abc;
                    if (!abc.empty()) {
                        for (int id : flash_tokenizer_encode(&tok, flash_train_music_prefix(o, true))) {
                            pre_abc.push_back(id);
                        }
                    }
                    // The prefix the music was made after: with its score when the line has one.
                    const int n_made = abc.empty() ? s.n_prefix : (int) pre_abc.size();
                    bool      ok     = true;
                    for (int32_t t : music) {
                        ok = ok && t >= 0 && t < music_count;
                        s.seq.push_back(music_first + t);
                    }
                    if (!ended.empty()) {
                        const auto it = tok.bpe.vocab.find(ended);
                        stop_id       = ended == "length" || ended == "context" ? -1 :
                                        it != tok.bpe.vocab.end() && (it->second == im_end || it->second == eos_it->second) ? it->second : -2;
                    } else if ((int) music.size() < limit) {
                        stop_id = (int) music.size() + 512 < capacity - n_made ? im_end : -2;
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
                            if (!abc.empty()) {
                                // The score stage tokenises its prefix, then samples the score.
                                const std::vector<int> pre = flash_tokenizer_encode(&tok, flash_train_score_prefix(o));
                                const std::vector<int> txt = flash_tokenizer_encode(&tok, flash_train_score_text(abc));
                                if ((int) txt.size() > flash::score_limit) {
                                    n_score_long++;  // longer than the score stage samples: no score
                                } else {
                                    s.seq_abc = std::move(pre_abc);
                                    s.n_prefix_abc = (int) s.seq_abc.size();
                                    s.seq_abc.insert(s.seq_abc.end(), s.seq.begin() + s.n_prefix, s.seq.end());
                                    s.score.assign(pre.begin(), pre.end());
                                    s.n_score_prefix = (int) s.score.size();
                                    s.score.insert(s.score.end(), txt.begin(), txt.end());
                                }
                            }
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
    ggml_backend_t be = nullptr;
    if (g.device.empty()) {
        be = ggml_backend_init_best();
    } else if (ggml_backend_dev_t dev = ggml_backend_dev_by_name(g.device.c_str())) {
        be = ggml_backend_dev_init(dev, nullptr);
    } else {
        fprintf(stderr, "flash-lm-train: no device named %s; this build has:", g.device.c_str());
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            fprintf(stderr, " %s", ggml_backend_dev_name(ggml_backend_dev_get(i)));
        }
        fprintf(stderr, "\n");
        return 1;
    }
    if (!be) {
        fprintf(stderr, "flash-lm-train: no backend\n");
        return 1;
    }
    FlashLM           m;
    FlashTrainAdapter a;
    if (!flash_train_load(&m, g.lm.c_str(), be, false, g.depth) ||
        !flash_train_adapter_init(&a, &m, be, dim, g.alpha, kind, g.lokr_factor)) {
        ggml_backend_free(be);
        return 1;
    }
    if ((int) longest > m.n_ctx_train) {
        fprintf(stderr, "flash-lm-train: a song is longer than the model's %d-token context\n", m.n_ctx_train);
        return 1;
    }
    // Scores: a song whose sequence with its score passes the context trains without it. The
    // train songs with one are what score steps and the coin on music steps draw from.
    int              n_abc_any = 0, n_abc_holdout = 0;
    size_t           score_tokens = 0;
    std::vector<int> scored;
    for (int i = 0; i < (int) songs.size(); i++) {
        FlashTrainSong & s = songs[i];
        if (!s.seq_abc.empty() && (int) s.seq_abc.size() > m.n_ctx_train) {
            s.seq_abc.clear();
            s.score.clear();
            s.n_prefix_abc = s.n_score_prefix = 0;
            n_score_long++;
        }
        if (s.seq_abc.empty()) {
            continue;
        }
        n_abc_any++;
        if (i < n_train) {
            scored.push_back(i);
            score_tokens += s.score.size() - s.n_score_prefix;
        } else {
            n_abc_holdout++;
        }
    }
    if (n_abc_any || n_score_long) {
        printf("flash-lm-train: %zu of %d training songs have a score (%zu score tokens), %d held out; %d train without "
               "theirs (over %d tokens, or past the context with it); abc dropout %g, a score step every %d (0 = none) of "
               "%d tokens\n", scored.size(), n_train, score_tokens, n_abc_holdout, n_score_long, flash::score_limit,
               g.abc_dropout, g.score_every, g.score_window);
    }
    std::string err;
    if (!flash_train_probe(&m, &a, be, &err)) {
        fprintf(stderr, "flash-lm-train: supports_op probe failed: %s\n", err.c_str());
        return 1;
    }
    printf("flash-lm-train: %s, depth %d, %s %s %d%s, alpha %g; every node of a step runs on the backend\n",
           ggml_backend_name(be), g.depth, flash_adapter_kind_name(kind), kind == FLASH_ADAPTER_LOKR ? "dim" : "rank", dim,
           kind == FLASH_ADAPTER_LOKR ? (" factor " + std::to_string(g.lokr_factor)).c_str() : "", g.alpha);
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

    std::mt19937_64                   rng(g.seed);
    const std::vector<FlashTrainSite> sites = flash_train_sites(&a, &m);
    std::vector<ggml_tensor *>        params, grads;
    std::vector<bool>                 kaiming;
    flash_train_site_lists(sites, &params, &grads, &kaiming);
    for (size_t i = 0; i < params.size(); i++) {
        // A (LoKr: w1, w2_a): PEFT's Kaiming-uniform bound 1 / sqrt(fan in); B (w2, w2_b) stays zero
        if (!kaiming[i]) {
            continue;
        }
        ggml_tensor *                         p = params[i];
        std::uniform_real_distribution<float> u(-1.0f / sqrtf((float) p->ne[0]), 1.0f / sqrtf((float) p->ne[0]));
        std::vector<float>                    init(ggml_nelements(p));
        for (float & v : init) {
            v = u(rng);
        }
        ggml_backend_tensor_set(p, init.data(), 0, ggml_nbytes(p));
    }
    FlashTrainExec x;
    x.backend = be;
    if (kind == FLASH_ADAPTER_DORA && !flash_train_dora_init(&x, sites, a.scale)) {
        fprintf(stderr, "flash-lm-train: DoRA init: %s\n", x.error.c_str());
        return 1;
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

    // What a state must match: the recipe and the songs (ids, tokens, labels, split).
    std::string ident;
    {
        uint64_t h    = 1469598103934665603ull;
        auto     hash = [&](const void * p, size_t n) {
            for (size_t i = 0; i < n; i++) {
                h = (h ^ ((const uint8_t *) p)[i]) * 1099511628211ull;
            }
        };
        for (const FlashTrainSong & s : songs) {
            hash(s.id.data(), s.id.size() + 1);
            hash(s.seq.data(), s.seq.size() * 4);
            hash(&s.n_prefix, 4);
            hash(s.soft_id.data(), s.soft_id.size() * 4);
            hash(s.soft_p.data(), s.soft_p.size() * 4);
            if (!s.seq_abc.empty()) {
                hash(s.seq_abc.data(), s.seq_abc.size() * 4);
                hash(&s.n_prefix_abc, 4);
                hash(s.score.data(), s.score.size() * 4);
                hash(&s.n_score_prefix, 4);
            }
        }
        Timer    t;
        uint64_t lm_digest = 0;
        if (!flash_train_file_digest(g.lm, &lm_digest)) {
            fprintf(stderr, "flash-lm-train: cannot read %s\n", g.lm.c_str());
            return 1;
        }
        printf("flash-lm-train: LM digest %016llx (%.0f ms)\n", (unsigned long long) lm_digest, t.ms());
        // %a: the floats exactly, so two learning rates that print alike under %g still differ.
        char b[512];
        snprintf(b, sizeof(b),
                 "flash-lm-train v2 lm=%016llx songs=%zu/%016llx holdout=%d rank=%d alpha=%a lr=%a wd=%a warmup=%d "
                 "window=%d chunk=%d depth=%d soft=%d seed=%llu",
                 (unsigned long long) lm_digest, songs.size(), (unsigned long long) h, g.holdout, g.rank,
                 (double) g.alpha, (double) g.lr, (double) g.wd, g.warmup, g.window, g.chunk, g.depth, (int) g.soft,
                 (unsigned long long) g.seed);
        ident = b;
        // LoRA states keep their old identity line, so they stay resumable.
        if (kind != FLASH_ADAPTER_LORA) {
            snprintf(b, sizeof(b), " adapter=%s lokr_dim=%d lokr_factor=%d", flash_adapter_kind_name(kind),
                     kind == FLASH_ADAPTER_LOKR ? dim : 0, kind == FLASH_ADAPTER_LOKR ? g.lokr_factor : 0);
            ident += b;
        }
        // Only a corpus with scores reads these, so one without keeps its older states resumable.
        if (n_abc_any) {
            snprintf(b, sizeof(b), " abc_dropout=%a score_every=%d score_window=%d", (double) g.abc_dropout, g.score_every,
                     g.score_window);
            ident += b;
        }
    }
    std::vector<ggml_tensor *> state_ts = params;
    state_ts.insert(state_ts.end(), mom_m.begin(), mom_m.end());
    state_ts.insert(state_ts.end(), mom_v.begin(), mom_v.end());
    int    start = 0;
    double ema   = 0;
    if (!g.resume.empty()) {
        if (!flash_train_state_load(g.resume, ident, &start, &ema, &rng, state_ts)) {
            return 1;
        }
        if (kind == FLASH_ADAPTER_DORA && !flash_train_dora_refresh(&x, sites, a.scale)) {
            fprintf(stderr, "flash-lm-train: DoRA refresh: %s\n", x.error.c_str());
            return 1;
        }
        printf("flash-lm-train: resumed %s at step %d\n", g.resume.c_str(), start);
    }
    if (start >= g.steps || (g.pause_at && (g.pause_at <= start || g.pause_at >= g.steps))) {
        fprintf(stderr, "flash-lm-train: --steps %d and --pause-at %d must lie after the start step %d (pause before the last step)\n",
                g.steps, g.pause_at, start);
        return 1;
    }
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
    const std::string stop_file = g.out + "/STOP";
    {
        std::error_code ec;
        std::filesystem::remove(stop_file, ec);  // a stale request from an earlier segment
    }
    g_flash_train_stop = 0;
    std::signal(SIGINT, [](int) { g_flash_train_stop = 1; });
#ifdef _WIN32
    // A process can start with Ctrl+C ignored, inherited from its parent (a new process
    // group sets that), and then the handler above never runs. Take Ctrl+C back.
    SetConsoleCtrlHandler(nullptr, FALSE);
#endif
    printf("{\"stage\":\"load\",\"step\":%d,\"total\":%d,\"device\":%s,\"songs\":%d,\"holdout\":%d}\n", start, g.steps,
           flash_train_json_str(ggml_backend_name(be)).c_str(), n_train, g.holdout);
    fflush(stdout);

    // ── steps ──
    FILE *         logf = fopen((g.out + "/train_log.jsonl").c_str(), "ab");
    auto   fail        = [&](const char * what) {
        fprintf(stderr, "flash-lm-train: %s: %s\n", what, x.error.c_str());
        return 1;
    };
    // A window's labels: token n_pre + o of seq onwards (music token o, or score token o), hard,
    // or soft from the song's music labels.
    auto set_window = [&](FlashTrainWindow * w, const FlashTrainSong & s, const int32_t * seq, int n_pre, int o,
                          bool soft) {
        const int P = n_pre - 1 + o;  // the window's first input predicts token o
        return flash_train_window_set(w, &m, seq + P, seq + P + 1, soft ? s.soft_id.data() + (size_t) o * soft_k : nullptr,
                                      soft ? s.soft_p.data() + (size_t) o * soft_k : nullptr, soft_k);
    };
    // The detached prefix seq[0, P), chunk by chunk; each chunk leaves its state in the next
    // one's canvases and the last in win's.
    auto run_prefix = [&](const int32_t * seq, int P, FlashTrainWindow * win) {
        FlashTrainWindow cur;
        bool             ok = P == 0 || flash_train_window_init(&cur, &m, be, std::min(g.chunk, P), 0, false, false);
        for (int pos = 0; ok && P > 0;) {
            const int        c = cur.n;
            FlashTrainWindow nw;
            const bool       last = pos + c >= P;
            ok = (last || flash_train_window_init(&nw, &m, be, std::min(g.chunk, P - pos - c), pos + c, false, false)) &&
                 flash_train_window_set(&cur, &m, seq + pos, nullptr) &&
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
    // Cross-entropy summed over tokens [n_pre, n_pre + M) of seq, forward only: the prefix once,
    // then windows of `window` tokens, each window's state the next one's prefix. A music pass
    // scores the head's rows (soft labels with --soft); a score pass (hd null) every row, and its
    // windows need gradient buffers to get labels.
    auto pass_ce = [&](const FlashTrainSong & s, const int32_t * seq, int n_pre, int M, int window,
                       const FlashTrainHead * hd, double * sum, size_t * n) {
        FlashTrainWindow cur;
        bool ok = flash_train_window_init(&cur, &m, be, std::min(window, M), n_pre - 1, false, !hd, hd) &&
                  run_prefix(seq, n_pre - 1, &cur);
        for (int o = 0; ok && o < M;) {
            const int        c = cur.n;
            FlashTrainWindow nw;
            const bool       last = o + c >= M;
            float            l    = 0;
            ok = (last || flash_train_window_init(&nw, &m, be, std::min(window, M - o - c), n_pre - 1 + o + c, false, !hd,
                                                  hd)) &&
                 set_window(&cur, s, seq, n_pre, o, hd && g.soft) &&
                 flash_train_forward(&x, &m, &a, &cur, last ? nullptr : &nw) && flash_train_window_loss(&x, &m, &cur, &l);
            flash_train_window_free(&cur);
            if (!ok) {
                flash_train_window_free(&nw);
                break;
            }
            *sum += (double) l * c;
            *n += c;
            o += c;
            cur = nw;  // takes ownership (empty after the last window)
        }
        flash_train_window_free(&cur);
        if (!ok) {
            fprintf(stderr, "flash-lm-train: held-out song %s: %s\n", s.id.c_str(), x.error.c_str());
        }
        return ok;
    };
    // Mean cross-entropy over every music token of the held-out songs without a score in the
    // prefix (comparable with runs before scores). For the held-out songs with a score, also
    // their music without and with it, and their score's tokens.
    auto holdout_loss = [&](int step, double train_avg) {
        if (g.holdout == 0) {
            return true;
        }
        Timer  t;
        double sum = 0, off = 0, on = 0, sc = 0;
        size_t n = 0, n_off = 0, n_on = 0, n_sc = 0;
        for (int i = n_train; i < (int) songs.size(); i++) {
            const FlashTrainSong & s = songs[i];
            const int              M = (int) s.seq.size() - s.n_prefix;
            const double           before = sum;
            const size_t           n_before = n;
            if (!pass_ce(s, s.seq.data(), s.n_prefix, M, g.window, &head, &sum, &n)) {
                return false;
            }
            if (!s.seq_abc.empty()) {
                off += sum - before;
                n_off += n - n_before;
                if (!pass_ce(s, s.seq_abc.data(), s.n_prefix_abc, M, g.window, &head, &on, &n_on) ||
                    !pass_ce(s, s.score.data(), s.n_score_prefix, (int) s.score.size() - s.n_score_prefix,
                             g.score_window, nullptr, &sc, &n_sc)) {
                    return false;
                }
            }
        }
        const double ce = sum / (double) n;
        printf("holdout step %d: cross-entropy %.4f over %zu tokens of %d songs (train avg %.4f) %.0f ms\n", step, ce, n,
               g.holdout, train_avg, t.ms());
        char extra[160] = "";
        if (n_abc_holdout) {
            printf("holdout step %d: the %d with a score: music %.4f without it, %.4f with it; score %.4f over %zu tokens\n",
                   step, n_abc_holdout, off / (double) n_off, on / (double) n_on, sc / (double) n_sc, n_sc);
            snprintf(extra, sizeof(extra), ",\"ce_abc_off\":%.6f,\"ce_abc_on\":%.6f,\"score_ce\":%.6f,\"score_tokens\":%zu",
                     off / (double) n_off, on / (double) n_on, sc / (double) n_sc, n_sc);
        }
        printf("{\"stage\":\"holdout\",\"step\":%d,\"ce\":%.6f,\"tokens\":%zu%s}\n", step, ce, n, extra);
        fflush(stdout);
        if (logf) {
            fprintf(logf, "{\"step\": %d, \"holdout_loss\": %.6f, \"holdout_tokens\": %zu, \"train_avg\": %.6f%s}\n", step, ce,
                    n, train_avg, extra);
            fflush(logf);
        }
        return true;
    };
    // A resumed run read its held-out loss at the step it was saved.
    if (start == 0 && !holdout_loss(0, 0.0)) {
        return 1;
    }
    auto finish = [&](int code) {
        flash_train_prof_print();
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
        return code;
    };
    // The newest saved state: what a stopped run continues from.
    int         last_saved = start;
    std::string last_state = g.resume;
    auto        save       = [&](int step) {
        char name[64], sname[64];
        snprintf(name, sizeof(name), "/adapter-step%06d.safetensors", step);
        snprintf(sname, sizeof(sname), "/state-step%06d.bin", step);
        if (!flash_train_adapter_save(&a, &m, (g.out + name).c_str(), g.trigger) ||
            !flash_train_state_save(g.out + sname, ident, step, ema, rng, state_ts)) {
            fprintf(stderr, "flash-lm-train: cannot write %s or %s\n", name + 1, sname + 1);
            return false;
        }
        last_saved = step;
        last_state = g.out + sname;
        printf("saved %s\n", name + 1);
        printf("{\"stage\":\"checkpoint\",\"step\":%d,\"adapter\":%s,\"state\":%s}\n", step,
               flash_train_json_str(g.out + name).c_str(), flash_train_json_str(last_state).c_str());
        fflush(stdout);
        return true;
    };
    auto stop_requested = [&] {
        std::error_code ec;
        return g_flash_train_stop || std::filesystem::exists(stop_file, ec);
    };
    // End on a stop request after `done` steps: save unless that step was just saved.
    auto cancel = [&](int done) {
        if (last_saved != done && !save(done)) {
            return 1;
        }
        std::error_code ec;
        std::filesystem::remove(stop_file, ec);
        printf("{\"stage\":\"cancelled\",\"step\":%d,\"resume\":%s}\n", done,
               last_state.empty() ? "null" : flash_train_json_str(last_state).c_str());
        fflush(stdout);
        return finish(130);
    };
    for (int step = start + 1; step <= g.steps; step++) {
        // A stop request, checked before each step's draws so the state saved here is the
        // one the step before left; one that arrived during a save or held-out pass reuses
        // that save.
        if (stop_requested()) {
            return cancel(step - 1);
        }
        flash_train_prof().step.clear();  // the save and held-out pass before it are not the step's
        Timer t;
        // A score step trains a window of a song's score over every row, as the score stage
        // samples it; a music step a window of its music, after the score on the coin's say.
        // The run's generator draws only music windows (song, then offset), as it always has.
        // The coin and the score steps' draws are hashes of the seed and the music or score
        // step's own count, so runs that differ only in --abc-dropout or --score-every train
        // the same music windows in the same order, and a resume needs no more state.
        const bool             score_on   = g.score_every > 0 && !scored.empty();
        const bool             score_step = score_on && step % g.score_every == 0;
        const uint64_t         nth        = score_step ? step / g.score_every : step - (score_on ? step / g.score_every : 0);
        const FlashTrainSong & s = score_step ? songs[scored[flash_train_hash(g.seed, 1, nth) % scored.size()]] :
                                                songs[rng() % n_train];
        const bool with_abc = !score_step && !s.seq_abc.empty() &&
                              (double) (flash_train_hash(g.seed, 2, nth) >> 11) * 0x1.0p-53 >= g.abc_dropout;
        const int32_t * seq   = score_step ? s.score.data() : with_abc ? s.seq_abc.data() : s.seq.data();
        const int       n_pre = score_step ? s.n_score_prefix : with_abc ? s.n_prefix_abc : s.n_prefix;
        const int       M     = score_step ? (int) s.score.size() - n_pre : (int) s.seq.size() - s.n_prefix;
        const int       W     = std::min(score_step ? g.score_window : g.window, M);
        const int       o     = (int) ((score_step ? flash_train_hash(g.seed, 3, nth) : rng()) % (uint64_t) (M - W + 1));
        const int       P     = n_pre - 1 + o;  // the window's first input predicts token o

        FlashTrainWindow win;
        if (!flash_train_window_init(&win, &m, be, W, P, true, true, score_step ? nullptr : &head) ||
            !set_window(&win, s, seq, n_pre, o, !score_step && g.soft)) {
            return 1;
        }
        float loss = 0;
        if (!run_prefix(seq, P, &win)) {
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
        if (kind == FLASH_ADAPTER_DORA && !flash_train_dora_refresh(&x, sites, a.scale)) {
            return fail("DoRA refresh");
        }
        ggml_backend_synchronize(be);
        // --stats-every: the event's extra keys (ev) and the log line's (norms; it has the rest)
        char ev[160] = "", norms[96] = "";
        if (g.stats_every > 0) {
            if (step % g.stats_every == 0) {
                float gn = 0, an = 0;
                if (!flash_train_norms(&x, params, grads, &gn, &an)) {
                    return fail("stats");
                }
                snprintf(norms, sizeof(norms), ",\"grad_norm\":%s,\"adapter_norm\":%s", flash_train_json_num(gn).c_str(),
                         flash_train_json_num(an).c_str());
            }
            snprintf(ev, sizeof(ev), ",\"prefix\":%d%s%s", P, score_step ? "" : with_abc ? ",\"abc\":true" : ",\"abc\":false",
                     norms);
        }
        const double ms = t.ms();
        flash_train_prof_step(score_step ? "score" : "music", ms, step > start + 1);
        if (score_step) {
            // Its own event and log key: the loss average and the app's loss chart stay music only.
            printf("score step %d/%d loss %.4f lr %.2e song %s prefix %d %.0f ms\n", step, g.steps, loss, lr, s.id.c_str(), P,
                   ms);
            printf("{\"stage\":\"score\",\"step\":%d,\"total\":%d,\"loss\":%.6f,\"lr\":%.3e,\"step_ms\":%.0f%s}\n", step,
                   g.steps, loss, lr, ms, ev);
            if (logf) {
                fprintf(logf, "{\"step\": %d, \"score_loss\": %.6f, \"lr\": %.3e, \"song\": \"%s\", \"prefix\": %d, \"ms\": %.0f%s}\n",
                        step, loss, lr, s.id.c_str(), P, ms, norms);
            }
        } else {
            // Step 1 is always a music step (--score-every is 0 or at least 2).
            ema = step == 1 ? loss : 0.98 * ema + 0.02 * loss;
            printf("step %d/%d loss %.4f (avg %.4f) lr %.2e song %s%s prefix %d %.0f ms\n", step, g.steps, loss, ema, lr,
                   s.id.c_str(), with_abc ? " with its score" : "", P, ms);
            printf("{\"stage\":\"lm\",\"step\":%d,\"total\":%d,\"loss\":%.6f,\"avg\":%.6f,\"lr\":%.3e,\"step_ms\":%.0f%s}\n",
                   step, g.steps, loss, ema, lr, ms, ev);
            if (logf) {
                fprintf(logf, "{\"step\": %d, \"loss\": %.6f, \"lr\": %.3e, \"song\": \"%s\", \"prefix\": %d, \"ms\": %.0f%s%s}\n",
                        step, loss, lr, s.id.c_str(), P, ms, with_abc ? ", \"abc\": true" : "", norms);
            }
        }
        fflush(stdout);
        if (logf) {
            fflush(logf);
        }
        const bool cadence = step % g.save_every == 0 || step == g.steps;
        const bool pause   = step == g.pause_at;  // before --steps, checked at start
        if (cadence || pause) {
            if (!save(step) || (cadence && !holdout_loss(step, ema))) {
                return 1;
            }
            // A stop that came during this step, its save or its held-out pass outranks the
            // pause (the caller asked to end the run, not to preview and go on) and the last
            // step's done: a later step would catch it at the loop top, these two never get there.
            if ((pause || step == g.steps) && stop_requested()) {
                return cancel(step);
            }
            if (pause) {
                printf("{\"stage\":\"paused\",\"step\":%d,\"resume\":%s}\n", step, flash_train_json_str(last_state).c_str());
                fflush(stdout);
                return finish(0);
            }
        }
    }
    printf("{\"stage\":\"done\",\"step\":%d}\n", g.steps);
    fflush(stdout);
    return finish(0);
}
