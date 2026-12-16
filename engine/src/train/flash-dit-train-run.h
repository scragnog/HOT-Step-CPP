#pragma once
// ace-train flash-dit-train: an adapter (LoRA, DoRA or LoKr: --adapter-type, as flash-lm-train)
// on the ACE Music v1 Flash DiT over songs that carry exact
// music tokens and DiT latents: flash-corpus renders, or a real album prepared by
// engine/tools/flash-encoder/prepare_album.py (same manifest.jsonl layout: tokens/<id>.npy,
// latents/<id>.npy, caption, lyrics and the plan_* fields).
//
// Each step takes one song and one window of --window frames at a random offset, a flow time t
// drawn uniformly, and the seeded noise inference uses, and trains the flow loss of
// flash-dit-train-graph.h: x_t = (1 - t) x0 + t eps, target eps - x0, one conditional
// evaluation. The conditions are the code inference runs (flash::dit_frame_condition,
// flash::dit_encode_condition); the text is encoded once per song before training and kept.
// --accum windows add their gradients into one AdamW step (linear warm-up, then constant).
//
// Adapter files: backbone.layer.<i>.<tensor>.lora_a (r, in) and .lora_b (out, r), F32, plus
// lora.scale (alpha / rank), with DoRA's and LoKr's keys as flash/flash-adapter-sites.h lists:
// flash::dit_load_lora (dit.h) reads them.
//
// Run control is flash-lm-train's (flash-lm-train-run.h), with its helpers: every save also
// writes state-stepNNNNNN.bin (adapter, AdamW moments, step, loss average, the song/offset/noise
// generator and the flow-time generator), and --resume <state> continues exactly. A state
// names the recipe, the DiT weights and the songs (ids, tokens, text encodings, latents bytes);
// a resume with other ones is refused. The text encodings are hashed as the device computed
// them, so a resume on another backend (CPU after CUDA, say) may be refused even with the same
// inputs: resume on the device that wrote the state. --steps, --save-every, --pause-at and
// --device may change. --pause-at N saves at N and exits 0; <out>/STOP or Ctrl+C saves after the current
// step (or reuses a save just made) and exits 130; <out>/run.lock is held while a process runs.
// stdout events, beside the human lines:
//   {"stage":"load","step":start,"total":steps,"device":...,"songs":n,"holdout":0}
//   {"stage":"dit","step":n,"total":steps,"loss":l,"avg":ema,"lr":lr,"step_ms":ms}
//   {"stage":"checkpoint","step":n,"adapter":path,"state":path}
//   {"stage":"paused","step":n,"resume":state path}     exit 0
//   {"stage":"cancelled","step":n,"resume":state path or null before any step}  exit 130
//   {"stage":"done","step":n}                           exit 0
// --stats-every N (0, the default, adds nothing) adds to every dit event the flow time "t" (the
// mean over --accum windows), and every Nth step "grad_norm" (global L2 norm of the step's
// summed gradient) and "adapter_norm" (of every factor, after the update); the norms go to
// train_log.jsonl too. FLASH_TRAIN_PROFILE=1 prints a per-step profile at the end
// (flash-lm-train-stack.h), the first step left out as warm-up.
// ponytail: every song's text encoding stays in memory (fine for an album, a few MB a song);
// stream them if a run ever covers thousands of songs.

#include "../flash/dit-generate.h"
#include "../flash/flash-dit-train-graph.h"
#include "../timer.h"
#include "flash-lm-train-run.h"

#include <yyjson.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

struct FlashDitSong {
    std::string          id, latents;
    std::vector<int32_t> tokens;
    std::vector<float>   prompt, lyric;  // text tower outputs, [n, text hidden] row-major
};

struct FlashDitArgs {
    std::string dit, lm, corpus, out, match, device, resume, trigger;  // device empty: the best one
    int         rank = 16, steps = 2000, save_every = 250, warmup = 50, window = 768, accum = 1, pause_at = 0;
    int         stats_every = 0, lokr_dim = 0, lokr_factor = 8;  // lokr_dim 0: --rank
    std::string adapter_type = "lora";
    float       alpha = 16.0f, lr = 1e-4f, wd = 0.0f;
    uint64_t    seed = 1;
};

static void flash_dit_usage() {
    fprintf(stderr,
            "usage: ace-train flash-dit-train --dit <dit.gguf> --lm <lm.gguf> --corpus <dir> --out <dir> [--match <text>]\n"
            "         [--rank 16] [--alpha 16] [--lr 1e-4] [--wd 0] [--steps 2000] [--save-every 250]\n"
            "         [--warmup 50] [--window 768] [--accum 1] [--seed 1]\n"
            "         [--device <name>] [--pause-at N] [--resume <state-stepN.bin>] [--stats-every N]\n"
            "         [--adapter-type lora|lokr|dora] [--lokr-dim N] [--lokr-factor 8] [--trigger <phrase>]\n"
            "  --lm gives the tokenizer. --match keeps the songs whose caption contains the text.\n"
            "  --device picks a ggml device (CUDA0, Vulkan0, MTL0, CPU; --backend is the old name);\n"
            "  default the best one. --pause-at N saves at step N and exits 0. --resume continues from a\n"
            "  saved state with the same recipe, weights and songs; --out defaults to the state's folder.\n"
            "  <out>/STOP or Ctrl+C saves after the current step and exits 130.\n"
            "  --stats-every N adds the flow time to every step event, and the gradient and adapter\n"
            "  norms every N steps (0 = off).\n"
            "  --adapter-type: lora (default), dora or lokr (--lokr-dim, default --rank; --lokr-factor).\n");
}

// Float32 [frames, 128] .npy in C order: a transposed or Fortran-order file of the same size
// would read as scrambled frames, so the header's shape and order are checked too.
static bool flash_dit_read_latents(const std::string & path, size_t frames, std::vector<float> * out) {
    std::vector<char> raw;
    std::string       header;
    if (!flash_train_read_npy(path, "'<f4'", &raw, &header) || raw.size() != frames * 128 * sizeof(float)) {
        return false;
    }
    header.erase(std::remove(header.begin(), header.end(), ' '), header.end());
    if (header.find("'fortran_order':False") == std::string::npos ||
        header.find("'shape':(" + std::to_string(frames) + ",128)") == std::string::npos) {
        return false;
    }
    out->resize(frames * 128);
    memcpy(out->data(), raw.data(), raw.size());
    return true;
}

static int cmd_flash_dit_train(int argc, char ** argv) {
    FlashDitArgs g;
    for (int i = 1; i < argc; i++) {
        auto next = [&](const char * flag) -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "flash-dit-train: %s needs a value\n", flag);
                exit(2);
            }
            return argv[++i];
        };
        const char * k = argv[i];
        if (!strcmp(k, "--dit")) g.dit = next(k);
        else if (!strcmp(k, "--lm")) g.lm = next(k);
        else if (!strcmp(k, "--corpus")) g.corpus = next(k);
        else if (!strcmp(k, "--out")) g.out = next(k);
        else if (!strcmp(k, "--match")) g.match = next(k);
        else if (!strcmp(k, "--rank")) g.rank = atoi(next(k));
        else if (!strcmp(k, "--alpha")) g.alpha = (float) atof(next(k));
        else if (!strcmp(k, "--lr")) g.lr = (float) atof(next(k));
        else if (!strcmp(k, "--wd")) g.wd = (float) atof(next(k));
        else if (!strcmp(k, "--steps")) g.steps = atoi(next(k));
        else if (!strcmp(k, "--save-every")) g.save_every = atoi(next(k));
        else if (!strcmp(k, "--warmup")) g.warmup = atoi(next(k));
        else if (!strcmp(k, "--window")) g.window = atoi(next(k));
        else if (!strcmp(k, "--accum")) g.accum = atoi(next(k));
        else if (!strcmp(k, "--seed")) g.seed = strtoull(next(k), nullptr, 10);
        else if (!strcmp(k, "--device") || !strcmp(k, "--backend")) g.device = next(k);
        else if (!strcmp(k, "--pause-at")) g.pause_at = atoi(next(k));
        else if (!strcmp(k, "--resume")) g.resume = next(k);
        else if (!strcmp(k, "--stats-every")) g.stats_every = atoi(next(k));
        else if (!strcmp(k, "--adapter-type")) g.adapter_type = next(k);
        else if (!strcmp(k, "--trigger")) g.trigger = next(k);
        else if (!strcmp(k, "--lokr-dim")) g.lokr_dim = atoi(next(k));
        else if (!strcmp(k, "--lokr-factor")) g.lokr_factor = atoi(next(k));
        else {
            fprintf(stderr, "flash-dit-train: unknown argument %s\n", k);
            flash_dit_usage();
            return 2;
        }
    }
    if (!g.resume.empty() && g.out.empty()) {
        g.out = std::filesystem::path(g.resume).parent_path().string();
        if (g.out.empty()) {
            g.out = ".";
        }
    }
    if (g.dit.empty() || g.lm.empty() || g.corpus.empty() || g.out.empty() || g.rank < 1 || g.steps < 1 ||
        g.save_every < 1 || g.window < 8 || g.accum < 1 || g.alpha <= 0.0f || g.pause_at < 0 ||
        g.stats_every < 0 || flash_train_adapter_kind(g.adapter_type) < 0 || g.lokr_dim < 0 || g.lokr_dim > 65536 ||
        g.lokr_factor == 0 || g.lokr_factor < -1 || g.lokr_factor > 65536) {
        flash_dit_usage();
        return 2;
    }
    const int kind = flash_train_adapter_kind(g.adapter_type);
    const int dim  = kind == FLASH_ADAPTER_LOKR && g.lokr_dim > 0 ? g.lokr_dim : g.rank;  // rank, or the LoKr dim
    if (!g.resume.empty()) {
        // A resume continues in its folder (or a new one); nothing to claim.
        std::error_code ec;
        std::filesystem::create_directories(g.out, ec);
        if (!std::filesystem::is_directory(g.out, ec)) {
            fprintf(stderr, "flash-dit-train: cannot create %s\n", g.out.c_str());
            return 1;
        }
    } else {
        // Claim the run folder with one mkdir, as flash-lm-train does: of two runs started on
        // the same --out only one creates it, and the other stops before writing anything.
        while (g.out.size() > 1 && (g.out.back() == '/' || g.out.back() == '\\') && g.out[g.out.size() - 2] != ':') {
            g.out.pop_back();
        }
        std::error_code             ec;
        const std::filesystem::path out(g.out);
        if (out.has_parent_path()) {
            std::filesystem::create_directories(out.parent_path(), ec);
        }
        if (!std::filesystem::create_directory(out, ec)) {
            fprintf(stderr, "flash-dit-train: %s already exists or cannot be created; give each run a new --out\n",
                    g.out.c_str());
            return 1;
        }
    }
    // Fresh or resumed, this process owns the folder until it exits.
    if (!flash_train_lock(g.out)) {
        fprintf(stderr, "flash-dit-train: another run holds %s\n", g.out.c_str());
        return 1;
    }
    // The device first, so a wrong name stops the run before the text towers load.
    ggml_backend_load_all();
    ggml_backend_t be = nullptr;
    if (g.device.empty()) {
        be = ggml_backend_init_best();
    } else if (g.device == "CPU") {
        be = cpu_backend_new(backend_cpu_n_threads());
    } else if (ggml_backend_dev_t dev = ggml_backend_dev_by_name(g.device.c_str())) {
        be = ggml_backend_dev_init(dev, nullptr);
    } else {
        fprintf(stderr, "flash-dit-train: no device named %s; this build has:", g.device.c_str());
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            fprintf(stderr, " %s", ggml_backend_dev_name(ggml_backend_dev_get(i)));
        }
        fprintf(stderr, "\n");
        return 1;
    }
    if (!be) {
        fprintf(stderr, "flash-dit-train: no backend\n");
        return 1;
    }

    // ── songs: the manifest, tokens and the text conditions ──
    FlashTokenizer tok;
    if (!flash_tokenizer_load(&tok, g.lm.c_str())) {
        fprintf(stderr, "flash-dit-train: cannot read the tokenizer from %s\n", g.lm.c_str());
        return 1;
    }
    std::vector<FlashDitSong> songs;
    std::vector<flash::Plan>  plans;
    std::vector<std::string>  texts;
    {
        FILE * f = fopen((g.corpus + "/manifest.jsonl").c_str(), "rb");
        if (!f) {
            fprintf(stderr, "flash-dit-train: no manifest.jsonl in %s\n", g.corpus.c_str());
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
            if (doc) {
                yyjson_val * o = yyjson_doc_get_root(doc);
                if (g.match.empty() || flash_train_str(o, "caption").find(g.match) != std::string::npos) {
                    FlashDitSong s;
                    s.id      = flash_train_str(o, "id");
                    s.latents = g.corpus + "/" + flash_train_str(o, "latents");
                    std::error_code ec;
                    const auto      bytes = std::filesystem::file_size(s.latents, ec);
                    if (!flash_train_read_npy_i32(g.corpus + "/" + flash_train_str(o, "tokens"), &s.tokens) ||
                        (int) s.tokens.size() < 8) {
                        fprintf(stderr, "flash-dit-train: %s: tokens unreadable or fewer than 8, skipped\n", s.id.c_str());
                    } else if (ec || bytes < s.tokens.size() * 512 || bytes > s.tokens.size() * 512 + 1024) {
                        // the exact size is checked when a window is read; this catches a missing or wrong file early
                        fprintf(stderr, "flash-dit-train: %s: latents missing or not [%zu, 128] float32, skipped\n",
                                s.id.c_str(), s.tokens.size());
                    } else {
                        flash::Plan plan;
                        plan.caption  = flash_train_str(o, "plan_caption");
                        plan.caption  = plan.caption.empty() ? flash_train_str(o, "caption") : plan.caption;
                        plan.bpm      = flash_train_str(o, "plan_bpm");
                        plan.key      = flash_train_str(o, "plan_key");
                        plan.metre    = flash_train_str(o, "plan_timesig");
                        plan.language = flash_train_str(o, "plan_language");
                        plan.duration = yyjson_get_num(yyjson_obj_get(o, "plan_duration"));
                        if (plan.duration <= 0) {
                            plan.duration = (double) s.tokens.size() / flash::token_rate;
                        }
                        plans.push_back(plan);
                        texts.push_back(flash_train_str(o, "lyrics"));
                        songs.push_back(std::move(s));
                    }
                }
                yyjson_doc_free(doc);
            }
            if (ch == EOF) {
                break;
            }
        }
        fclose(f);
    }
    if (songs.empty()) {
        fprintf(stderr, "flash-dit-train: no usable songs in %s\n", g.corpus.c_str());
        return 1;
    }
    {
        // The text towers run once per song, then the model that held them goes: the trainer's
        // own copy of the backbone follows on this GPU.
        // dit_load picks its device from GGML_BACKEND: follow --device, so --device CPU keeps the GPU out of it
        if (!g.device.empty()) {
#ifdef _WIN32
            _putenv_s("GGML_BACKEND", g.device.c_str());
#else
            setenv("GGML_BACKEND", g.device.c_str(), 1);
#endif
        }
        flash::Dit dit{};
        flash::dit_load(&dit, g.dit.c_str());
        const int vocab = (int) dit.music_embed->ne[1];
        for (size_t i = 0; i < songs.size(); i++) {
            for (int32_t t : songs[i].tokens) {
                if (t < 0 || t >= vocab) {
                    fprintf(stderr, "flash-dit-train: %s: a music token is outside the vocabulary\n", songs[i].id.c_str());
                    flash::dit_free(&dit);
                    return 1;
                }
            }
            flash::dit_encode_condition(&dit, tok, plans[i], texts[i], &songs[i].prompt, &songs[i].lyric);
        }
        flash::dit_free(&dit);
    }
    size_t frames_total = 0;
    for (const FlashDitSong & s : songs) {
        frames_total += s.tokens.size();
    }
    printf("flash-dit-train: %zu songs, %zu frames (%.1f minutes of music)\n", songs.size(), frames_total,
           (double) frames_total / flash::token_rate / 60.0);

    // ── model, adapter, optimiser ──
    FlashDitTrain   m;
    FlashDitAdapter a;
    if (!flash_dit_train_load(&m, g.dit.c_str(), be, false) ||
        !flash_dit_adapter_init(&a, &m, be, dim, g.alpha, kind, g.lokr_factor)) {
        ggml_backend_free(be);
        return 1;
    }
    std::string err;
    if (!flash_dit_train_probe(&m, &a, be, &err)) {
        fprintf(stderr, "flash-dit-train: supports_op probe failed: %s\n", err.c_str());
        return 1;
    }
    printf("flash-dit-train: %s, %s %s %d%s, alpha %g, window %d, accumulate %d; every node of a step runs on the backend\n",
           ggml_backend_name(be), flash_adapter_kind_name(kind), kind == FLASH_ADAPTER_LOKR ? "dim" : "rank", dim,
           kind == FLASH_ADAPTER_LOKR ? (" factor " + std::to_string(g.lokr_factor)).c_str() : "", g.alpha, g.window, g.accum);

    std::mt19937_64                   rng(g.seed);
    const std::vector<FlashTrainSite> sites = flash_dit_sites(&a, &m);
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
    if (kind == FLASH_ADAPTER_DORA && !flash_train_dora_init(&x, sites, a.scale, flash_dit_strict_f32())) {
        fprintf(stderr, "flash-dit-train: DoRA init: %s\n", x.error.c_str());
        return 1;
    }
    ggml_init_params           oip  = { (2 * params.size() + 1) * ggml_tensor_overhead() + 1024, nullptr, true };
    ggml_context *             octx = ggml_init(oip);
    std::vector<ggml_tensor *> mom_m, mom_v;
    for (ggml_tensor * p : params) {
        mom_m.push_back(ggml_dup_tensor(octx, p));
        mom_v.push_back(ggml_dup_tensor(octx, p));
    }
    ggml_tensor *         hyper = ggml_new_tensor_1d(octx, GGML_TYPE_F32, 7);
    ggml_backend_buffer_t obuf  = ggml_backend_alloc_ctx_tensors(octx, be);
    if (!obuf) {
        fprintf(stderr, "flash-dit-train: cannot allocate the optimiser state\n");
        return 1;
    }
    ggml_backend_buffer_clear(obuf, 0);
    std::mt19937 time_rng((uint32_t) g.seed);

    // What a state must match: the recipe, the DiT weights and the songs.
    std::string ident;
    {
        uint64_t h    = 1469598103934665603ull;
        auto     hash = [&](const void * p, size_t n) {
            for (size_t i = 0; i < n; i++) {
                h = (h ^ ((const uint8_t *) p)[i]) * 1099511628211ull;
            }
        };
        Timer    t;
        uint64_t dit_digest = 0;
        for (const FlashDitSong & s : songs) {
            uint64_t lat = 0;
            if (!flash_train_file_digest(s.latents, &lat)) {
                fprintf(stderr, "flash-dit-train: cannot read %s\n", s.latents.c_str());
                return 1;
            }
            hash(s.id.data(), s.id.size() + 1);
            hash(s.tokens.data(), s.tokens.size() * 4);
            hash(s.prompt.data(), s.prompt.size() * 4);
            hash(s.lyric.data(), s.lyric.size() * 4);
            hash(&lat, 8);
        }
        if (!flash_train_file_digest(g.dit, &dit_digest)) {
            fprintf(stderr, "flash-dit-train: cannot read %s\n", g.dit.c_str());
            return 1;
        }
        printf("flash-dit-train: DiT digest %016llx, songs %016llx (%.0f ms)\n", (unsigned long long) dit_digest,
               (unsigned long long) h, t.ms());
        // %a: the floats exactly, so two learning rates that print alike under %g still differ.
        char b[512];
        snprintf(b, sizeof(b),
                 "flash-dit-train v1 dit=%016llx songs=%zu/%016llx rank=%d alpha=%a lr=%a wd=%a warmup=%d window=%d "
                 "accum=%d seed=%llu",
                 (unsigned long long) dit_digest, songs.size(), (unsigned long long) h, g.rank, (double) g.alpha,
                 (double) g.lr, (double) g.wd, g.warmup, g.window, g.accum, (unsigned long long) g.seed);
        ident = b;
        // LoRA states keep their old identity line, so they stay resumable.
        if (kind != FLASH_ADAPTER_LORA) {
            snprintf(b, sizeof(b), " adapter=%s lokr_dim=%d lokr_factor=%d", flash_adapter_kind_name(kind),
                     kind == FLASH_ADAPTER_LOKR ? dim : 0, kind == FLASH_ADAPTER_LOKR ? g.lokr_factor : 0);
            ident += b;
        }
    }
    std::vector<ggml_tensor *> state_ts = params;
    state_ts.insert(state_ts.end(), mom_m.begin(), mom_m.end());
    state_ts.insert(state_ts.end(), mom_v.begin(), mom_v.end());
    int    start = 0;
    double ema   = 0;
    if (!g.resume.empty()) {
        if (!flash_train_state_load(g.resume, ident, &start, &ema, &rng, state_ts, &time_rng, "flash-dit-train")) {
            return 1;
        }
        if (kind == FLASH_ADAPTER_DORA && !flash_train_dora_refresh(&x, sites, a.scale, flash_dit_strict_f32())) {
            fprintf(stderr, "flash-dit-train: DoRA refresh: %s\n", x.error.c_str());
            return 1;
        }
        printf("flash-dit-train: resumed %s at step %d\n", g.resume.c_str(), start);
    }
    if (start >= g.steps || (g.pause_at && (g.pause_at <= start || g.pause_at >= g.steps))) {
        fprintf(stderr, "flash-dit-train: --steps %d and --pause-at %d must lie after the start step %d (pause before the last step)\n",
                g.steps, g.pause_at, start);
        return 1;
    }
    {
        FILE * f = fopen((g.out + "/songs.json").c_str(), "wb");
        if (f) {
            fprintf(f, "{\"match\": \"%s\", \"songs\": [", g.match.c_str());
            for (size_t i = 0; i < songs.size(); i++) {
                fprintf(f, "%s\"%s\"", i ? ", " : "", songs[i].id.c_str());
            }
            fprintf(f, "]}\n");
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
    // A process can start with Ctrl+C ignored, inherited from a new process group; take it back.
    SetConsoleCtrlHandler(nullptr, FALSE);
#endif
    printf("{\"stage\":\"load\",\"step\":%d,\"total\":%d,\"device\":%s,\"songs\":%zu,\"holdout\":0}\n", start,
           g.steps, flash_train_json_str(ggml_backend_name(be)).c_str(), songs.size());
    fflush(stdout);

    // ── steps ──
    FILE * logf = fopen((g.out + "/train_log.jsonl").c_str(), "ab");
    auto   fail = [&](const char * what) {
        fprintf(stderr, "flash-dit-train: %s: %s\n", what, x.error.c_str());
        return 1;
    };
    auto finish = [&](int code) {
        flash_train_prof_print();
        if (logf) {
            fclose(logf);
        }
        flash_train_exec_free(&x);
        ggml_backend_buffer_free(obuf);
        ggml_free(octx);
        flash_dit_adapter_free(&a);
        flash_dit_train_unload(&m);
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
        if (!flash_dit_adapter_save(&a, &m, (g.out + name).c_str(), g.trigger) ||
            !flash_train_state_save(g.out + sname, ident, step, ema, rng, state_ts, &time_rng)) {
            fprintf(stderr, "flash-dit-train: cannot write %s or %s\n", name + 1, sname + 1);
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
        // Checked before the step's draws, so the state saved here is the one the step before
        // left; a stop that arrived during a save reuses that save.
        if (stop_requested()) {
            return cancel(step - 1);
        }
        flash_train_prof().step.clear();  // the save before it is not the step's
        Timer t;
        flash_dit_adapter_zero_grad(&a);
        double loss_sum = 0, time_sum = 0;
        char   which[96] = "";
        for (int k = 0; k < g.accum; k++) {
            const FlashDitSong & s = songs[rng() % songs.size()];
            const int            n = (int) s.tokens.size(), A = std::min(g.window, n);
            const int            o = (int) (rng() % (uint64_t) (n - A + 1));
            std::vector<float>   latents;
            bool                 read_ok;
            {
                FlashProfScope ps("latents read");
                read_ok = flash_dit_read_latents(s.latents, (size_t) n, &latents);
            }
            if (!read_ok) {
                fprintf(stderr, "flash-dit-train: %s: latents are not [%d, 128] float32\n", s.id.c_str(), n);
                return 1;
            }
            const float        time  = flash_dit_sample_time(time_rng, FlashDitTimeLaw::uniform);
            const std::vector<float> noise = flash::dit_seeded_noise(A, rng());
            FlashDitWindow     w;
            float              loss = 0;
            if (!flash_dit_window_init(&w, &m, be, (int) (s.prompt.size() / m.text_hidden),
                                       (int) (s.lyric.size() / m.text_hidden), A) ||
                !flash_dit_window_set(&w, &m, s.prompt.data(), s.lyric.data(), s.tokens.data() + o,
                                      latents.data() + (size_t) o * 128, noise.data(), time)) {
                return 1;
            }
            const bool ok = flash_dit_forward(&x, &m, &a, &w) && flash_dit_backward(&x, &m, &a, &w, &loss);
            flash_dit_window_free(&w);
            if (!ok) {
                return fail("window");
            }
            if (!std::isfinite(loss)) {
                fprintf(stderr, "flash-dit-train: step %d loss is not finite; stopping\n", step);
                return 1;
            }
            loss_sum += loss;
            time_sum += time;
            snprintf(which, sizeof(which), "%s@%d t=%.2f", s.id.c_str(), o, time);
        }
        const float loss = (float) (loss_sum / g.accum);

        const float lr   = g.lr * std::min(1.0f, (float) step / (float) std::max(1, g.warmup));
        const float b1 = 0.9f, b2 = 0.999f;
        const float h[7] = { lr, b1, b2, 1e-8f, g.wd, 1.0f / (1.0f - powf(b1, (float) step)),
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
        if (kind == FLASH_ADAPTER_DORA && !flash_train_dora_refresh(&x, sites, a.scale, flash_dit_strict_f32())) {
            return fail("DoRA refresh");
        }
        ggml_backend_synchronize(be);
        ema = step == 1 ? loss : 0.98 * ema + 0.02 * loss;
        // --stats-every: the event's extra keys (ev) and the log line's (norms; "last" has t)
        char ev[128] = "", norms[96] = "";
        if (g.stats_every > 0) {
            if (step % g.stats_every == 0) {
                float gn = 0, an = 0;
                if (!flash_train_norms(&x, params, grads, &gn, &an)) {
                    return fail("stats");
                }
                snprintf(norms, sizeof(norms), ",\"grad_norm\":%s,\"adapter_norm\":%s", flash_train_json_num(gn).c_str(),
                         flash_train_json_num(an).c_str());
            }
            snprintf(ev, sizeof(ev), ",\"t\":%.4f%s", time_sum / g.accum, norms);
        }
        const double ms = t.ms();
        flash_train_prof_step("dit", ms, step > start + 1);
        printf("step %d/%d loss %.4f (avg %.4f) lr %.2e last %s %.0f ms\n", step, g.steps, loss, ema, lr, which, ms);
        printf("{\"stage\":\"dit\",\"step\":%d,\"total\":%d,\"loss\":%.6f,\"avg\":%.6f,\"lr\":%.3e,\"step_ms\":%.0f%s}\n",
               step, g.steps, loss, ema, lr, ms, ev);
        fflush(stdout);
        if (logf) {
            fprintf(logf, "{\"step\": %d, \"loss\": %.6f, \"lr\": %.3e, \"last\": \"%s\", \"ms\": %.0f%s}\n", step, loss, lr,
                    which, ms, norms);
            fflush(logf);
        }
        const bool cadence = step % g.save_every == 0 || step == g.steps;
        const bool pause   = step == g.pause_at;  // before --steps, checked at start
        if (cadence || pause) {
            if (!save(step)) {
                return 1;
            }
            // A stop that came during this step or its save outranks the pause (the caller
            // asked to end the run, not to preview and go on) and the last step's done: a
            // later step would catch it at the loop top, these two never get there.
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
