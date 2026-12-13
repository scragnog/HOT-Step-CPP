#pragma once
// ace-train flash-dit-train: LoRA on the ACE Music v1 Flash DiT over songs that carry exact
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
// lora.scale (alpha / rank): flash::dit_load_lora (dit.h) reads them.
// ponytail: no resume, and every song's text encoding stays in memory (fine for an album, a
// few MB a song); stream them if a run ever covers thousands of songs.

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
    std::string dit, lm, corpus, out, match, backend;  // backend empty: the best one
    int         rank = 16, steps = 2000, save_every = 250, warmup = 50, window = 768, accum = 1;
    float       alpha = 16.0f, lr = 1e-4f, wd = 0.0f;
    uint64_t    seed = 1;
};

static void flash_dit_usage() {
    fprintf(stderr,
            "usage: ace-train flash-dit-train --dit <dit.gguf> --lm <lm.gguf> --corpus <dir> --out <dir> [--match <text>]\n"
            "         [--rank 16] [--alpha 16] [--lr 1e-4] [--wd 0] [--steps 2000] [--save-every 250]\n"
            "         [--warmup 50] [--window 768] [--accum 1] [--seed 1]\n"
            "  --lm gives the tokenizer. --match keeps the songs whose caption contains the text.\n");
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
        else if (!strcmp(k, "--backend")) g.backend = next(k);
        else {
            fprintf(stderr, "flash-dit-train: unknown argument %s\n", k);
            flash_dit_usage();
            return 2;
        }
    }
    if (g.dit.empty() || g.lm.empty() || g.corpus.empty() || g.out.empty() || g.rank < 1 || g.steps < 1 ||
        g.save_every < 1 || g.window < 8 || g.accum < 1 || g.alpha <= 0.0f) {
        flash_dit_usage();
        return 2;
    }
    {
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
        // dit_load picks its device from GGML_BACKEND: follow --backend, so --backend CPU keeps the GPU out of it
        if (!g.backend.empty()) {
#ifdef _WIN32
            _putenv_s("GGML_BACKEND", g.backend.c_str());
#else
            setenv("GGML_BACKEND", g.backend.c_str(), 1);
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
    printf("flash-dit-train: %zu songs, %zu frames (%.1f minutes of music)\n", songs.size(), frames_total,
           (double) frames_total / flash::token_rate / 60.0);

    // ── model, adapter, optimiser ──
    ggml_backend_load_all();
    ggml_backend_t be = g.backend.empty() ? ggml_backend_init_best() :
                        g.backend == "CPU" ? cpu_backend_new(backend_cpu_n_threads()) :
                                             ggml_backend_init_by_name(g.backend.c_str(), nullptr);
    if (!be) {
        fprintf(stderr, "flash-dit-train: no backend\n");
        return 1;
    }
    FlashDitTrain   m;
    FlashDitAdapter a;
    if (!flash_dit_train_load(&m, g.dit.c_str(), be, false) || !flash_dit_adapter_init(&a, &m, be, g.rank, g.alpha)) {
        ggml_backend_free(be);
        return 1;
    }
    std::string err;
    if (!flash_dit_train_probe(&m, &a, be, &err)) {
        fprintf(stderr, "flash-dit-train: supports_op probe failed: %s\n", err.c_str());
        return 1;
    }
    printf("flash-dit-train: %s, rank %d, alpha %g, window %d, accumulate %d; every node of a step runs on the backend\n",
           ggml_backend_name(be), g.rank, g.alpha, g.window, g.accum);

    std::mt19937_64            rng(g.seed);
    std::vector<ggml_tensor *> params, grads;
    for (size_t il = 0; il < m.t.layers.size(); il++) {
        for (int s = 0; s < FLASH_DIT_LORA_SLOTS; s++) {
            const FlashLoraPair & p = a.w[il][s];
            if (!p.a) {
                continue;
            }
            params.insert(params.end(), { p.a, p.b });
            grads.insert(grads.end(), { a.grad[il][s].a, a.grad[il][s].b });
            // A: PEFT's Kaiming-uniform bound 1 / sqrt(in); B stays zero
            std::uniform_real_distribution<float> u(-1.0f / sqrtf((float) p.a->ne[0]), 1.0f / sqrtf((float) p.a->ne[0]));
            std::vector<float>                    init(ggml_nelements(p.a));
            for (float & v : init) {
                v = u(rng);
            }
            ggml_backend_tensor_set(p.a, init.data(), 0, ggml_nbytes(p.a));
        }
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

    // ── steps ──
    FILE *         logf = fopen((g.out + "/train_log.jsonl").c_str(), "ab");
    FlashTrainExec x;
    x.backend = be;
    std::mt19937 time_rng((uint32_t) g.seed);
    double       ema  = 0;
    auto         fail = [&](const char * what) {
        fprintf(stderr, "flash-dit-train: %s: %s\n", what, x.error.c_str());
        return 1;
    };
    for (int step = 1; step <= g.steps; step++) {
        Timer t;
        flash_dit_adapter_zero_grad(&a);
        double loss_sum = 0;
        char   which[96] = "";
        for (int k = 0; k < g.accum; k++) {
            const FlashDitSong & s = songs[rng() % songs.size()];
            const int            n = (int) s.tokens.size(), A = std::min(g.window, n);
            const int            o = (int) (rng() % (uint64_t) (n - A + 1));
            std::vector<float>   latents;
            if (!flash_dit_read_latents(s.latents, (size_t) n, &latents)) {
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
        ggml_backend_synchronize(be);
        ema = step == 1 ? loss : 0.98 * ema + 0.02 * loss;
        const double ms = t.ms();
        printf("step %d/%d loss %.4f (avg %.4f) lr %.2e last %s %.0f ms\n", step, g.steps, loss, ema, lr, which, ms);
        fflush(stdout);
        if (logf) {
            fprintf(logf, "{\"step\": %d, \"loss\": %.6f, \"lr\": %.3e, \"last\": \"%s\", \"ms\": %.0f}\n", step, loss, lr,
                    which, ms);
            fflush(logf);
        }
        if (step % g.save_every == 0 || step == g.steps) {
            char name[64];
            snprintf(name, sizeof(name), "/adapter-step%06d.safetensors", step);
            if (!flash_dit_adapter_save(&a, (g.out + name).c_str())) {
                fprintf(stderr, "flash-dit-train: cannot write %s\n", name + 1);
                return 1;
            }
            printf("saved %s\n", name + 1);
        }
    }
    if (logf) {
        fclose(logf);
    }
    flash_train_exec_free(&x);
    ggml_backend_buffer_free(obuf);
    ggml_free(octx);
    flash_dit_adapter_free(&a);
    flash_dit_train_unload(&m);
    ggml_backend_free(be);
    return 0;
}
