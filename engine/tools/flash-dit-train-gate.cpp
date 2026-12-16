// flash-dit-train-gate: parity gates 2 and 3 of Flash DiT LoRA training against the PyTorch
// oracle's fixtures (engine/tools/flash-train-oracle, README "DiT" for the layouts).
//
//   flash-dit-train-gate <dit.gguf> <dit-oracle dir> --gate 2|3|4 [--backend NAME] [--native] [--tf32]
//                        [--adapter-type lora|dora|lokr] [--lokr-dim 8]
//                        [--lokr-factor 8] [--rank 8]
//
// Gate 2: backbone layers 16 (forward delta), 17 (reversed delta), 21 (reversed delta and the
//   refiner) and 23 (attention and the refiner), each alone on 256 rows (32 text, 224 audio),
//   loss sum(y * dY). Pass: y, dx and every factor gradient at cosine >= 0.9999, rel L2 <= 1e-3.
// Gate 3: the whole backbone on one corpus song's 768-frame window at t = 0.65, flow loss.
//   Pass: |loss - ref| / ref <= 1e-3 and every factor gradient at cosine >= 0.999.
// Gate 4: the inference DiT (dit.h, adapter through flash::dit_load_lora) against the training
//   graph, on gate 3's window and the fixture adapter written out by flash_dit_adapter_save and
//   read back. Pass: |v_inference - v_training| <= a tenth of |v_training - v_base|, the effect
//   of the adapter, so a rendered adapter does what the trainer trained. The inference model
//   runs on the GGML_BACKEND device (the best one by default).
// Weights load as F32 unless --native (the GGUF's own types, as training runs). Matmuls run
// strict F32, as training does, unless --tf32 (CUDA's default precision, for comparison).
// Gate 1 (the op at T = 2048) runs on the fork's test-gated-delta-net-back.
//
// --adapter-type dora|lokr, as flash-lm-train-gate (the oracle is LoRA only): DoRA reads the
// fixture's A and B with m at the norm (m / nrm exactly 1) and compares as LoRA does, its m
// gradients live; LoKr draws its factors and gate 3 checks a finite loss and live gradients.
// Gate 2 adds central differences per layer (DoRA with m moved off the norm); gate 4 runs with
// m moved off the norm or the drawn LoKr factors. --lokr-dim, --lokr-factor and --rank as
// flash-lm-train-gate.

#include "../src/flash/dit-generate.h"
#include "../src/flash/flash-dit-train-graph.h"
#include "../src/timer.h"
#include "flash-gate-adapters.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

static std::vector<char> read_file(const std::string & path) {
    std::vector<char> out;
    FILE *            f = fopen(path.c_str(), "rb");
    if (!f) {
        return out;
    }
    fseek(f, 0, SEEK_END);
    out.resize((size_t) ftell(f));
    fseek(f, 0, SEEK_SET);
    if (fread(out.data(), 1, out.size(), f) != out.size()) {
        out.clear();
    }
    fclose(f);
    return out;
}

template <typename T> static std::vector<T> read_vec(const std::string & path) {
    std::vector<char> raw = read_file(path);
    std::vector<T>    v(raw.size() / sizeof(T));
    memcpy(v.data(), raw.data(), v.size() * sizeof(T));
    return v;
}

static int g_kind = FLASH_ADAPTER_LORA, g_lokr_dim = 8;  // --lokr-dim: large enough keeps w2 whole
static int g_rank = 8, g_lokr_factor = 8;  // --rank other than the fixture's 8: A and B drawn (gate 4)

static std::vector<float> get(ggml_tensor * t) {
    std::vector<float> v(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    return v;
}

struct Cmp {
    double cos, rel;
};

static Cmp compare(const float * a, const float * ref, size_t n) {
    double ab = 0, aa = 0, rr = 0, dd = 0;
    for (size_t i = 0; i < n; i++) {
        ab += (double) a[i] * ref[i];
        aa += (double) a[i] * a[i];
        rr += (double) ref[i] * ref[i];
        dd += ((double) a[i] - ref[i]) * ((double) a[i] - ref[i]);
    }
    return { ab / (sqrt(aa * rr) + 1e-300), sqrt(dd / (rr + 1e-300)) };
}

// Every factor gradient of the given layer (or all, -1) against a safetensors file of the same keys.
static bool compare_grads(const FlashDitAdapter * a, const std::string & path, int only, double min_cos,
                          double max_rel) {
    STFile st = {};
    if (!st_open(&st, path.c_str())) {
        fprintf(stderr, "cannot open %s\n", path.c_str());
        return false;
    }
    double      worst_cos = 1, worst_rel = 0, ab = 0, aa = 0, rr = 0;
    std::string worst;
    int         count = 0, fails = 0, zero = 0;
    for (int i = 0; i < FLASH_DIT_MAX_LAYERS; i++) {
        if (only >= 0 && i != only) {
            continue;
        }
        for (int s = 0; s < FLASH_DIT_LORA_SLOTS; s++) {
            for (int k = 0; k < 2; k++) {
                ggml_tensor * t = k ? a->grad[i][s].b : a->grad[i][s].a;
                if (!t) {
                    continue;
                }
                const char *  name = ggml_get_name(k ? a->w[i][s].b : a->w[i][s].a);
                const float * ref  = flash_st_f32(st, name, { t->ne[1], t->ne[0] });
                if (!ref) {
                    fprintf(stderr, "  %s: missing in the fixture, not F32 or the wrong size\n", name);
                    fails++;
                    continue;
                }
                std::vector<float> ours = get(t);
                Cmp                c    = compare(ours.data(), ref, ours.size());
                bool               nz   = false;
                for (size_t j = 0; j < ours.size(); j++) {
                    ab += (double) ours[j] * ref[j], aa += (double) ours[j] * ours[j], rr += (double) ref[j] * ref[j];
                    nz = nz || ours[j] != 0.0f;
                }
                zero += !nz;
                const bool bad = !(c.cos >= min_cos) || !(c.rel <= max_rel) || !nz;
                fails += bad;
                if (c.cos < worst_cos) {
                    worst_cos = c.cos, worst = name;
                }
                worst_rel = c.rel > worst_rel ? c.rel : worst_rel;
                if (bad) {
                    fprintf(stderr, "  FAIL %s: cosine %.8f rel L2 %.3e%s\n", name, c.cos, c.rel, nz ? "" : " (all zero)");
                }
                count++;
            }
        }
    }
    st_close(&st);
    printf("grads: %d tensors, global cosine %.9f, min cosine %.9f (%s), max rel L2 %.3e, all-zero %d -> %s\n", count,
           ab / sqrt(aa * rr), worst_cos, worst.c_str(), worst_rel, zero, fails ? "FAIL" : "pass");
    return fails == 0 && count > 0;
}

static ggml_backend_t open_backend(const std::string & name) {
    ggml_backend_load_all();
    if (name == "CPU") {
        return cpu_backend_new(backend_cpu_n_threads());
    }
    return ggml_backend_init_by_name(name.c_str(), nullptr);
}

static bool gate2_layer(const FlashDitTrain * m, FlashDitAdapter * a, ggml_backend_t be, const std::string & dir,
                        int layer) {
    const int          n  = 256;
    const size_t       sz = (size_t) m->t.hidden * n;
    std::vector<float> x  = read_vec<float>(dir + "/x.f32"), dY = read_vec<float>(dir + "/dY.f32");
    std::vector<float> y  = read_vec<float>(dir + "/y.f32"), dx = read_vec<float>(dir + "/dx.f32");
    if (x.size() != sz || dY.size() != sz || y.size() != sz || dx.size() != sz) {
        fprintf(stderr, "gate 2 fixtures missing or the wrong size in %s\n", dir.c_str());
        return false;
    }
    FlashDitWindow w;  // 30 + 0 + 2 text and prefix rows, 224 audio rows: audio_start 32
    if (!flash_dit_window_init(&w, m, be, 30, 0, n - 32)) {
        return false;
    }
    // h[0] = x, h[1] = y, grad[0] = dY, grad[1] = dx
    ggml_backend_tensor_set(w.h[0], x.data(), 0, sz * sizeof(float));
    ggml_backend_tensor_set(w.grad[0], dY.data(), 0, sz * sizeof(float));
    std::vector<FlashTrainSite> sites;  // this layer's
    for (int s = 0; s < FLASH_DIT_LORA_SLOTS; s++) {
        if (flash_pair_on(a->w[layer][s])) {
            sites.push_back({ flash::dit_lora_weight(m->t.layers[layer], s), &a->w[layer][s], &a->grad[layer][s] });
        }
    }

    bool           ok = true;
    FlashTrainExec ex;
    ex.backend = be;
    {  // the guard and graphs end before the window is freed
        FlashParamGuard px(w.h[0]);
        // The layer's loss sum(y * dY); backward: y, dx and every factor gradient as well.
        auto run = [&](bool backward, float * loss) {
            FlashTrainCtx c;
            flash_site_backward() = backward;  // DoRA's rescale form; same bits either way
            ggml_tensor * out = flash_dt_layer(m, a, c.ctx, layer, w.h[0], &w);
            ggml_tensor * l   = ggml_sum(c.ctx, ggml_mul(c.ctx, out, w.grad[0]));
            ggml_cgraph * gf  = ggml_new_graph_custom(c.ctx, FLASH_TRAIN_NODES, backward);
            ggml_set_output(l);
            ggml_build_forward_expand(gf, l);
            if (backward) {
                ggml_set_loss(l);
                ggml_build_backward_expand(c.ctx, gf, nullptr);
                ggml_build_forward_expand(gf, ggml_cpy(c.ctx, out, w.h[1]));
                ggml_build_forward_expand(gf, ggml_cpy(c.ctx, ggml_graph_get_grad(gf, w.h[0]), w.grad[1]));
                for (const FlashTrainSite & t : sites) {
                    std::vector<FlashSiteParam> ps, gs;
                    flash_site_params(*t.p, &ps);
                    flash_site_params(*t.g, &gs);
                    for (size_t i = 0; i < ps.size(); i++) {
                        ggml_build_forward_expand(gf, ggml_cpy(c.ctx, ggml_graph_get_grad(gf, ps[i].t), gs[i].t));
                    }
                }
            }
            if (!flash_dt_compute(&ex, gf, backward, backward ? "gate 2 layer" : "gate 2 forward")) {
                fprintf(stderr, "%s\n", ex.error.c_str());
                return false;
            }
            ggml_backend_tensor_get(l, loss, 0, sizeof(float));
            return true;
        };
        if (g_kind == FLASH_ADAPTER_DORA) {
            ok = flash_train_dora_init(&ex, sites, a->scale, flash_dit_strict_f32());
        } else if (g_kind == FLASH_ADAPTER_LOKR) {
            perturb(sites, 20 + layer);
        }
        Timer t;
        float loss = 0;
        ok         = ok && run(true, &loss);
        if (ok) {
            printf("layer %d on %s: forward + backward %.0f ms, loss %.6f\n", layer, ggml_backend_name(be), t.ms(), loss);
        }
        if (ok && g_kind != FLASH_ADAPTER_LOKR) {
            std::vector<float> y_ours = get(w.h[1]), dx_ours = get(w.grad[1]);
            Cmp                cy = compare(y_ours.data(), y.data(), sz), cdx = compare(dx_ours.data(), dx.data(), sz);
            const bool         ok_y = cy.cos >= 0.9999 && cy.rel <= 1e-3, ok_dx = cdx.cos >= 0.9999 && cdx.rel <= 1e-3;
            printf("y:  cosine %.9f rel L2 %.3e -> %s\n", cy.cos, cy.rel, ok_y ? "pass" : "FAIL");
            printf("dx: cosine %.9f rel L2 %.3e -> %s\n", cdx.cos, cdx.rel, ok_dx ? "pass" : "FAIL");
            const bool ok_g = compare_grads(a, dir + "/grads.safetensors", layer, 0.9999, 1e-3);
            ok              = ok_y && ok_dx && ok_g;
        }
        if (ok && g_kind != FLASH_ADAPTER_LORA) {
            ok = grads_live(sites, g_kind == FLASH_ADAPTER_LOKR);
            if (g_kind == FLASH_ADAPTER_DORA) {  // off the identity, so A, B and m all matter
                perturb(sites, 20 + layer);
                ok = run(true, &loss) && ok;
            }
            ok = ok && fd_check(sites, [&] {
                     float l = 0;
                     return run(false, &l) ? (double) l : NAN;
                 });
        }
    }
    flash_train_exec_free(&ex);
    flash_dit_window_free(&w);
    return ok;
}

static bool gate2(const FlashDitTrain * m, FlashDitAdapter * a, ggml_backend_t be, const std::string & dir) {
    std::string err;  // also sets GGML_BACKWARD_MM before the first backward build
    if (!flash_dit_train_probe(m, a, be, &err)) {
        fprintf(stderr, "supports_op probe: %s\n", err.c_str());
        return false;
    }
    bool ok = true;
    for (int layer : { 16, 17, 21, 23 }) {
        char sub[32];
        snprintf(sub, sizeof(sub), "/gate2/layer%02d", layer);
        ok = gate2_layer(m, a, be, dir + sub, layer) && ok;
    }
    return ok;
}

static bool gate3(const FlashDitTrain * m, FlashDitAdapter * a, ggml_backend_t be, const std::string & dir) {
    const std::string    g = dir + "/gate3/";
    std::vector<float>   x0 = read_vec<float>(g + "x0.f32"), noise = read_vec<float>(g + "noise.f32");
    std::vector<float>   ph = read_vec<float>(g + "prompt_hidden.f32"), lh = read_vec<float>(g + "lyric_hidden.f32");
    std::vector<float>   vref = read_vec<float>(g + "velocity.f32");
    std::vector<int32_t> codes = read_vec<int32_t>(g + "codes.i32");
    std::vector<char>    meta  = read_file(g + "meta.json");
    meta.push_back(0);
    const char * key = strstr(meta.data(), "\"loss\":");
    const int    A = 768, P = (int) (ph.size() / m->text_hidden), Ly = (int) (lh.size() / m->text_hidden);
    if (!key || x0.size() != (size_t) A * 128 || noise.size() != x0.size() || vref.size() != x0.size() ||
        codes.size() != (size_t) A || !P || !Ly) {
        fprintf(stderr, "gate 3 fixtures missing or the wrong size in %s\n", g.c_str());
        return false;
    }
    const double ref = strtod(key + 7, nullptr);

    std::string err;
    if (!flash_dit_train_probe(m, a, be, &err)) {
        fprintf(stderr, "supports_op probe: %s\n", err.c_str());
        return false;
    }
    printf("supports_op probe: every node of a step runs on %s\n", ggml_backend_name(be));

    FlashDitWindow                    w;
    FlashTrainExec                    ex;
    const std::vector<FlashTrainSite> sites = flash_dit_sites(a, m);
    ex.backend = be;
    if (g_kind == FLASH_ADAPTER_DORA && !flash_train_dora_init(&ex, sites, a->scale, flash_dit_strict_f32())) {
        fprintf(stderr, "DoRA init: %s\n", ex.error.c_str());
        return false;
    }
    if (g_kind == FLASH_ADAPTER_LOKR) {
        perturb(sites, 3);
    }
    bool ok    = flash_dit_window_init(&w, m, be, P, Ly, A) &&
              flash_dit_window_set(&w, m, ph.data(), lh.data(), codes.data(), x0.data(), noise.data(), 0.65f);
    float loss = 0;
    if (ok) {
        flash_dit_adapter_zero_grad(a);
        Timer t;
        ok = flash_dit_forward(&ex, m, a, &w);
        ggml_backend_synchronize(be);
        const double fwd = t.ms();
        // [0] the packed input, [i] output of layer i - 1
        std::vector<float> hid = read_vec<float>(g + "hidden.f32");
        const size_t       sz  = (size_t) m->t.hidden * w.total;
        const int          L   = (int) m->t.layers.size();
        double             worst = 0;
        int                at    = -1;
        for (int i = 0; ok && i <= L && hid.size() >= (size_t) (L + 2) * sz; i++) {
            std::vector<float> h = get(w.h[i]);
            const double       r = compare(h.data(), hid.data() + i * sz, sz).rel;
            printf("  h[%2d] rel L2 %.3e\n", i, r);
            if (r > worst) {
                worst = r, at = i;
            }
        }
        printf("forward (%d rows): %.0f ms; backbone input and layer outputs vs oracle, worst rel L2 %.3e (index %d)\n",
               w.total, fwd, worst, at);
        t  = Timer();
        ok = ok && flash_dit_backward(&ex, m, a, &w, &loss);
        ggml_backend_synchronize(be);
        printf("backward: %.0f ms\n", t.ms());
    }
    if (!ok) {
        fprintf(stderr, "%s\n", ex.error.c_str());
        flash_train_exec_free(&ex);
        flash_dit_window_free(&w);
        return false;
    }
    std::vector<float> v  = get(w.velocity);
    const Cmp          cv = compare(v.data(), vref.data(), v.size());
    printf("velocity vs oracle: cosine %.9f rel L2 %.3e\n", cv.cos, cv.rel);
    bool ok_loss, ok_g;
    if (g_kind == FLASH_ADAPTER_LOKR) {  // no oracle: a finite loss and live gradients
        ok_loss = std::isfinite(loss);
        printf("flow loss %.7f (LoKr, no oracle) -> %s\n", loss, ok_loss ? "pass" : "FAIL");
        ok_g = grads_live(sites, true);
    } else {
        const double rel = fabs(loss - ref) / ref;
        ok_loss          = rel <= 1e-3;
        printf("flow loss %.7f, oracle %.7f, relative diff %.3e -> %s\n", loss, ref, rel, ok_loss ? "pass" : "FAIL");
        ok_g = compare_grads(a, g + "grads.safetensors", -1, 0.999, 1e30);
        ok_g = (g_kind != FLASH_ADAPTER_DORA || grads_live(sites, false)) && ok_g;
    }
    flash_train_exec_free(&ex);
    flash_dit_window_free(&w);
    return ok_loss && ok_g;
}

static double rel_gap(const std::vector<float> & a, const std::vector<float> & ref) {
    double d = 0, r = 0;
    for (size_t i = 0; i < a.size(); i++) {
        d += (double) (a[i] - ref[i]) * (a[i] - ref[i]);
        r += (double) ref[i] * ref[i];
    }
    return sqrt(d / r);
}

static bool gate4(const FlashDitTrain * m, FlashDitAdapter * a, ggml_backend_t be, const std::string & path,
                  const std::string & dir) {
    const std::string    g  = dir + "/gate3/";
    std::vector<float>   x0 = read_vec<float>(g + "x0.f32"), noise = read_vec<float>(g + "noise.f32");
    std::vector<float>   ph = read_vec<float>(g + "prompt_hidden.f32"), lh = read_vec<float>(g + "lyric_hidden.f32");
    std::vector<int32_t> codes = read_vec<int32_t>(g + "codes.i32");
    const int            A = 768, P = (int) (ph.size() / m->text_hidden), Ly = (int) (lh.size() / m->text_hidden);
    const float          time = 0.65f;
    if (x0.size() != (size_t) A * 128 || noise.size() != x0.size() || codes.size() != (size_t) A || !P || !Ly) {
        fprintf(stderr, "gate 4 needs gate 3's fixtures in %s\n", g.c_str());
        return false;
    }
    std::string err;
    if (!flash_dit_train_probe(m, a, be, &err)) {
        fprintf(stderr, "supports_op probe: %s\n", err.c_str());
        return false;
    }
    // the training graph's velocity with the adapter
    FlashDitWindow                    w;
    FlashTrainExec                    ex;
    const std::vector<FlashTrainSite> sites = flash_dit_sites(a, m);
    ex.backend = be;
    float loss = 0;
    if (g_kind == FLASH_ADAPTER_DORA && !flash_train_dora_init(&ex, sites, a->scale, flash_dit_strict_f32())) {
        fprintf(stderr, "DoRA init: %s\n", ex.error.c_str());
        return false;
    }
    if (g_kind != FLASH_ADAPTER_LORA) {
        perturb(sites, 4, 0.2f);  // a larger LoKr delta, so its effect stands well above the gate's floor
    }
    if (!flash_dit_window_init(&w, m, be, P, Ly, A) ||
        !flash_dit_window_set(&w, m, ph.data(), lh.data(), codes.data(), x0.data(), noise.data(), time)) {
        return false;
    }
    flash_dit_adapter_zero_grad(a);
    const bool               ok      = flash_dit_forward(&ex, m, a, &w) && flash_dit_backward(&ex, m, a, &w, &loss);
    const std::vector<float> trained = ok ? get(w.velocity) : std::vector<float>();
    flash_train_exec_free(&ex);
    flash_dit_window_free(&w);
    const std::string adapter = dir + "/gate4-roundtrip.safetensors";
    if (!ok || !flash_dit_adapter_save(a, m, adapter.c_str()) || !flash_dit_adapter_read(a, m, adapter.c_str())) {
        fprintf(stderr, "gate 4: the training graph or the adapter write failed: %s\n", ex.error.c_str());
        return false;
    }

    // the inference model, base and then with the adapter loaded from that file
    flash::Dit dit{};
    flash::dit_load(&dit, path.c_str());
    flash::DitCondition c;
    c.prompt = ph;
    c.lyric  = lh;
    flash::dit_frame_condition(&c, &dit, codes.data(), A, A);
    std::vector<float> value(x0.size()), base(x0.size()), adapted(x0.size());
    for (size_t i = 0; i < value.size(); i++) {
        value[i] = (1.0f - time) * x0[i] + time * noise[i];
    }
    flash::dit_velocity(&dit, c, value.data(), time, base.data());
    const bool loaded = flash::dit_load_lora(&dit, adapter.c_str(), 1.0f);
    if (loaded) {
        flash::dit_velocity(&dit, c, value.data(), time, adapted.data());
    }
    flash::dit_free(&dit);
    std::filesystem::remove(adapter);
    if (!loaded) {
        return false;
    }
    const double gap = rel_gap(adapted, trained), effect = rel_gap(base, trained);
    const bool   pass = effect > 0 && gap <= 0.1 * effect;
    printf("inference with adapter vs training graph: rel L2 %.3e; adapter effect (base vs training) %.3e; "
           "bound %.3e -> %s\n", gap, effect, 0.1 * effect, pass ? "pass" : "FAIL");
    return pass;
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <dit.gguf> <dit-oracle dir> --gate 2|3|4 [--backend NAME] [--native] [--tf32]\n",
                argv[0]);
        return 2;
    }
    const std::string path = argv[1], dir = argv[2];
    int               gate = 0;
    std::string       backend;
    bool              native = false, tf32 = false;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--gate") && i + 1 < argc) {
            gate = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--backend") && i + 1 < argc) {
            backend = argv[++i];
        } else if (!strcmp(argv[i], "--native")) {
            native = true;
        } else if (!strcmp(argv[i], "--tf32")) {
            tf32 = true;
        } else if (!strcmp(argv[i], "--rank") && i + 1 < argc) {
            g_rank = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--lokr-factor") && i + 1 < argc) {
            g_lokr_factor = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--lokr-dim") && i + 1 < argc) {
            g_lokr_dim = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--adapter-type") && i + 1 < argc) {
            const std::string t = argv[++i];
            g_kind = t == "dora" ? FLASH_ADAPTER_DORA : t == "lokr" ? FLASH_ADAPTER_LOKR : t == "lora" ? FLASH_ADAPTER_LORA : -1;
        }
    }
    if ((gate != 2 && gate != 3 && gate != 4) || g_kind < 0 || g_lokr_dim < 1 || g_rank < 1 || g_lokr_factor == 0 ||
        g_lokr_factor < -1 || (g_rank != 8 && gate != 4)) {
        fprintf(stderr, "--gate 2, 3 or 4; --adapter-type lora, dora or lokr; --rank other than 8 with gate 4 only\n");
        return 2;
    }
    if (backend.empty()) {
        backend = gate == 2 ? "CPU" : "CUDA0";
    }
    ggml_backend_t be = open_backend(backend);
    if (!be) {
        fprintf(stderr, "no backend %s\n", backend.c_str());
        return 1;
    }
    flash_dit_strict_f32() = !tf32;
    FlashDitTrain   m;
    FlashDitAdapter a;
    Timer           t;
    // the fixture's rank 8, alpha 16 (LoKr: dim 8, factor 8, its factors drawn by the gates)
    if (!flash_dit_train_load(&m, path.c_str(), be, !native) || !flash_dit_adapter_init(&a, &m, be, g_kind == FLASH_ADAPTER_LOKR ? g_lokr_dim : g_rank, 16.0f, g_kind, g_lokr_factor) ||
        (g_kind != FLASH_ADAPTER_LOKR && g_rank == 8 && !flash_dit_adapter_read(&a, &m, (dir + "/adapter.safetensors").c_str()))) {
        return 1;
    }
    if (g_kind != FLASH_ADAPTER_LOKR && g_rank != 8) {
        perturb(flash_dit_sites(&a, &m), 5, 0.2f, true);
    }
    printf("loaded %s on %s (%s weights, %s matmuls, %s adapter) in %.0f ms\n", path.c_str(), ggml_backend_name(be),
           native ? "native" : "F32", tf32 ? "TF32" : "strict F32", flash_adapter_kind_name(g_kind), t.ms());
    const bool ok = gate == 2 ? gate2(&m, &a, be, dir) :
                                                         gate == 3 ? gate3(&m, &a, be, dir) :
                                                                     gate4(&m, &a, be, path, dir);
    printf("GATE %d: %s\n", gate, ok ? "PASS" : "FAIL");
    flash_dit_adapter_free(&a);
    flash_dit_train_unload(&m);
    ggml_backend_free(be);
    return ok ? 0 : 1;
}
