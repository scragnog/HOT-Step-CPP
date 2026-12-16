// flash-lm-train-gate: parity gates 2 and 3 of Flash LM LoRA training against the PyTorch
// oracle's fixtures (engine/tools/flash-train-oracle, README there for the layouts).
//
//   flash-lm-train-gate <lm.gguf> <fixtures dir> --gate 2|3|4 [--backend NAME] [--native]
//                       [--fixture-prefix] [--adapter-type lora|dora|lokr] [--lokr-dim 8]
//                       [--lokr-factor 8] [--rank 8]
//
// Gate 2: GGUF block 0 (delta net plus MLP) alone, 256 tokens from a cold state, loss
//   sum(y * dY). Pass: y, dx and every factor gradient at cosine >= 0.9999, rel L2 <= 1e-3.
// Gate 3: the whole model at depth 2, a detached 1705-token prefix, then a 512-token window
//   with mean cross-entropy over the tied head. Pass: |loss - ref| <= 1e-3 and every factor
//   gradient at cosine >= 0.999. Then the same window again with soft labels whose rows are
//   one-hot (top-8, weight 1 on the target, 0 on seven other ids): loss and every factor
//   gradient must match the hard run bit for bit.
// Gate 4: the inference LM (lm.h) with the fixture adapter loaded against the training graph,
//   next-token logits after gate 3's window. Pass: cosine >= 0.999 and the gap at most a tenth
//   of the adapter's effect. Always native weights, as inference runs.
// Weights load as F32 unless --native (the GGUF's own types, as training runs).
// --fixture-prefix starts the window from the oracle's prefix states instead of our own.
//
// --adapter-type dora|lokr (the oracle is LoRA only):
//   DoRA reads the fixture's A and B and starts m at the norm, so m / nrm is exactly 1 and every
//   gate compares against the oracle as LoRA does, and m's gradients must be finite and nonzero.
//   LoKr fills every factor at random; gate 3 checks the loss is finite and every factor
//   gradient finite and nonzero. --lokr-dim (factor 8) picks the dim; 128 keeps w2 whole on
//   the sites LyCORIS's rule allows, 8 factorizes every one.
//   Gate 2 adds a central-difference check of the gradients, one direction per factor kind (each
//   kind's own gradient), DoRA with m moved off the norm: |fd - g.d| <= 1e-2 |g.d|.
//   Gate 4 runs the same with m moved off the norm (DoRA) or random factors (LoKr), and reads the
//   written file back with the trainer's reader as well as the inference loader. --rank other than
//   the fixture's 8 (gate 4 only) draws A and B; --rank 1, and LoKr --lokr-dim 1 --lokr-factor 1,
//   are the round trip of factors with a side of 1.

#include "../src/flash/flash-lm-train-stack.h"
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

// Compare every factor gradient of the given blocks with a safetensors file of the same keys.
static bool compare_grads(const FlashLM * m, const FlashTrainAdapter * a, const std::string & path, int only_block,
                          double min_cos, double max_rel) {
    STFile st = {};
    if (!st_open(&st, path.c_str())) {
        fprintf(stderr, "cannot open %s\n", path.c_str());
        return false;
    }
    double worst_cos = 1, worst_rel = 0, ab = 0, aa = 0, rr = 0;
    std::string worst;
    int    count = 0, fails = 0, zero = 0;
    for (int il = 0; il < m->n_layer; il++) {
        if (only_block >= 0 && il != only_block) {
            continue;
        }
        for (int s = 0; s < FLASH_LORA_SLOTS; s++) {
            const FlashLoraPair & g = a->grad[il].f[s];
            const FlashLoraPair & w = a->w[il].f[s];
            for (int k = 0; k < 2; k++) {
                ggml_tensor * t = k ? g.b : g.a;
                if (!t) {
                    continue;
                }
                const char *    name = ggml_get_name(k ? w.b : w.a);
                const float *   ref  = flash_st_f32(st, name, { t->ne[1], t->ne[0] });
                if (!ref) {
                    fprintf(stderr, "  %s: missing in the fixture, not F32 or the wrong size\n", name);
                    fails++;
                    continue;
                }
                std::vector<float> ours = get(t);
                Cmp                c    = compare(ours.data(), ref, ours.size());
                for (size_t i = 0; i < ours.size(); i++) {
                    ab += (double) ours[i] * ref[i], aa += (double) ours[i] * ours[i], rr += (double) ref[i] * ref[i];
                }
                bool nz = false;
                for (float f : ours) {
                    nz = nz || f != 0.0f;
                }
                zero += !nz;
                const bool bad = !(c.cos >= min_cos) || !(c.rel <= max_rel) || !nz;
                fails += bad;
                if (bad || c.cos < worst_cos) {
                    if (c.cos < worst_cos) {
                        worst_cos = c.cos, worst = name;
                    }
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

static bool gate2(const FlashLM * m, FlashTrainAdapter * a, ggml_backend_t be, const std::string & dir) {
    const int          n  = 256;
    std::vector<float> x  = read_vec<float>(dir + "/gate2/x.f32");
    std::vector<float> dY = read_vec<float>(dir + "/gate2/dY.f32");
    std::vector<float> y  = read_vec<float>(dir + "/gate2/y.f32");
    std::vector<float> dx = read_vec<float>(dir + "/gate2/dx.f32");
    const size_t       sz = (size_t) m->n_embd * n;
    if (x.size() != sz || dY.size() != sz || y.size() != sz || dx.size() != sz) {
        fprintf(stderr, "gate 2 fixtures missing or the wrong size in %s/gate2\n", dir.c_str());
        return false;
    }
    FlashTrainWindow w;  // h[0] = x, h[1] = y, grad[0] = dY, grad[1] = dx; cold state
    if (!flash_train_window_init(&w, m, be, n, 0, true, false)) {
        return false;
    }
    ggml_backend_tensor_set(w.h[0], x.data(), 0, sz * sizeof(float));
    ggml_backend_tensor_set(w.h[2], dY.data(), 0, sz * sizeof(float));
    std::vector<FlashTrainSite> sites;  // block 0's
    for (int s = 0; s < FLASH_LORA_SLOTS; s++) {
        if (flash_pair_on(a->w[0].f[s])) {
            sites.push_back({ flash_lm_lora_base(m->layers[0], s), &a->w[0].f[s], &a->grad[0].f[s] });
        }
    }

    FlashTrainExec x_;
    x_.backend = be;
    // A plain set, not a FlashParamGuard: a guard's destructor would run after the
    // window_free below and write into the freed context (a segfault on macOS).
    ggml_set_param(w.h[0]);
    // The layer's loss sum(y * dY); backward: y, dx and every factor gradient as well.
    auto run = [&](bool backward, float * loss) {
        FlashTrainCtx c;
        flash_site_backward() = backward;  // DoRA's rescale form; same bits either way
        ggml_tensor * out = flash_lt_layer(m, c.ctx, 0, a->w[0], a->scale, w.h[0], w.in, w.pre[0], nullptr);
        ggml_tensor * l   = ggml_sum(c.ctx, ggml_mul(c.ctx, out, w.h[2]));
        ggml_cgraph * gf  = ggml_new_graph_custom(c.ctx, FLASH_TRAIN_NODES, backward);
        ggml_set_output(l);
        ggml_build_forward_expand(gf, l);
        if (backward) {
            ggml_set_loss(l);
            ggml_build_backward_expand(c.ctx, gf, nullptr);
            ggml_build_forward_expand(gf, ggml_cpy(c.ctx, out, w.h[1]));
            ggml_build_forward_expand(gf, ggml_cpy(c.ctx, ggml_graph_get_grad(gf, w.h[0]), w.h[3]));
            for (const FlashTrainSite & t : sites) {
                std::vector<FlashSiteParam> ps, gs;
                flash_site_params(*t.p, &ps);
                flash_site_params(*t.g, &gs);
                for (size_t i = 0; i < ps.size(); i++) {
                    ggml_build_forward_expand(gf, ggml_cpy(c.ctx, ggml_graph_get_grad(gf, ps[i].t), gs[i].t));
                }
            }
        }
        if (!flash_train_compute(&x_, gf, backward, backward ? "gate 2 layer" : "gate 2 forward")) {
            fprintf(stderr, "%s\n", x_.error.c_str());
            return false;
        }
        ggml_backend_tensor_get(l, loss, 0, sizeof(float));
        return true;
    };
    bool ok = true;
    if (g_kind == FLASH_ADAPTER_DORA) {
        ok = flash_train_dora_init(&x_, sites, a->scale);
    } else if (g_kind == FLASH_ADAPTER_LOKR) {
        perturb(sites, 2);
    }
    Timer t;
    float loss = 0;
    ok         = ok && run(true, &loss);
    if (ok) {
        printf("gate 2 on %s: forward + backward %.0f ms, loss %.6f\n", ggml_backend_name(be), t.ms(), loss);
    }
    if (ok && g_kind != FLASH_ADAPTER_LOKR) {
        std::vector<float> y_ours = get(w.h[1]), dx_ours = get(w.h[3]);
        Cmp                cy = compare(y_ours.data(), y.data(), sz), cdx = compare(dx_ours.data(), dx.data(), sz);
        const bool         ok_y = cy.cos >= 0.9999 && cy.rel <= 1e-3, ok_dx = cdx.cos >= 0.9999 && cdx.rel <= 1e-3;
        printf("y:  cosine %.9f rel L2 %.3e -> %s\n", cy.cos, cy.rel, ok_y ? "pass" : "FAIL");
        printf("dx: cosine %.9f rel L2 %.3e -> %s\n", cdx.cos, cdx.rel, ok_dx ? "pass" : "FAIL");
        const bool ok_g = compare_grads(m, a, dir + "/gate2/grads.safetensors", 0, 0.9999, 1e-3);
        ok              = ok_y && ok_dx && ok_g;
    }
    if (ok && g_kind != FLASH_ADAPTER_LORA) {
        ok = grads_live(sites, g_kind == FLASH_ADAPTER_LOKR);
        if (g_kind == FLASH_ADAPTER_DORA) {  // off the identity, so A, B and m all matter
            perturb(sites, 2);
            ok = run(true, &loss) && ok;
        }
        ok = ok && fd_check(sites, [&] {
                 float l = 0;
                 return run(false, &l) ? (double) l : NAN;
             });
    }
    flash_train_exec_free(&x_);
    flash_train_window_free(&w);
    return ok;
}

// The oracle's prefix states in our layouts (README, gate 3).
static bool load_fixture_prefix(const FlashLM * m, FlashTrainWindow * w, const std::string & path) {
    STFile st = {};
    if (!st_open(&st, path.c_str())) {
        return false;
    }
    const int64_t conv_ch = flash_lm_conv_channels(m), S = m->d_inner / m->dt_rank, H = m->dt_rank;
    bool          ok      = true;
    for (size_t i = 0; i < w->pre.size() && ok; i++) {
        const std::string  k = "layer" + std::to_string(i);
        FlashLayerPrefix & p = w->pre[i];
        if (p.conv) {
            // the oracle keeps the last d_conv inputs; the window needs the last d_conv - 1
            const int64_t keep = m->d_conv, tail = m->d_conv - 1;
            const float * cs   = flash_st_f32(st, (k + ".conv").c_str(), { conv_ch, keep });
            const float * ss   = flash_st_f32(st, (k + ".ssm").c_str(), { H, S, S });
            ok                 = cs && ss;
            if (!ok) {
                break;
            }
            std::vector<float> conv((size_t) conv_ch * tail), ssm((size_t) S * S * H);
            for (int64_t t = 0; t < tail; t++) {
                for (int64_t c = 0; c < conv_ch; c++) {
                    conv[t * conv_ch + c] = cs[c * keep + (keep - tail + t)];
                }
            }
            for (int64_t h = 0; h < H; h++) {
                for (int64_t a = 0; a < S; a++) {
                    for (int64_t b = 0; b < S; b++) {
                        ssm[(h * S + b) * S + a] = ss[(h * S + a) * S + b];  // [h][i][j] -> element (i, j, h)
                    }
                }
            }
            ggml_backend_tensor_set(p.conv, conv.data(), 0, ggml_nbytes(p.conv));
            ggml_backend_tensor_set(p.ssm, ssm.data(), 0, ggml_nbytes(p.ssm));
        } else {
            // torch (Hkv, P, D) is ggml [D, P, Hkv]
            const float * kd = flash_st_f32(st, (k + ".k").c_str(), { p.k->ne[2], p.k->ne[1], p.k->ne[0] });
            const float * vd = flash_st_f32(st, (k + ".v").c_str(), { p.v->ne[2], p.v->ne[1], p.v->ne[0] });
            ok               = kd && vd;
            if (ok) {
                ggml_backend_tensor_set(p.k, kd, 0, ggml_nbytes(p.k));
                ggml_backend_tensor_set(p.v, vd, 0, ggml_nbytes(p.v));
            }
        }
    }
    st_close(&st);
    return ok;
}

// Worst rel L2 of our prefix states against the oracle's, per kind.
static void compare_prefix(const FlashLM * m, FlashTrainWindow * ours, const std::string & path, ggml_backend_t be) {
    FlashTrainWindow ref;
    if (!flash_train_window_init(&ref, m, be, ours->n, ours->prefix, false, false) ||
        !load_fixture_prefix(m, &ref, path)) {
        fprintf(stderr, "cannot read %s\n", path.c_str());
        flash_train_window_free(&ref);
        return;
    }
    double worst[4] = { 0, 0, 0, 0 };
    for (size_t i = 0; i < ours->pre.size(); i++) {
        ggml_tensor * a[4] = { ours->pre[i].conv, ours->pre[i].ssm, ours->pre[i].k, ours->pre[i].v };
        ggml_tensor * b[4] = { ref.pre[i].conv, ref.pre[i].ssm, ref.pre[i].k, ref.pre[i].v };
        for (int j = 0; j < 4; j++) {
            if (a[j]) {
                std::vector<float> x = get(a[j]), y = get(b[j]);
                double             r = compare(x.data(), y.data(), x.size()).rel;
                worst[j]             = r > worst[j] ? r : worst[j];
            }
        }
    }
    printf("prefix states vs oracle, worst rel L2: conv %.3e, delta state %.3e, K %.3e, V %.3e\n", worst[0], worst[1],
           worst[2], worst[3]);
    flash_train_window_free(&ref);
}

static bool gate3(const FlashLM * m, FlashTrainAdapter * a, ggml_backend_t be, const std::string & dir,
                  bool fixture_prefix) {
    const int            P = 1705, n = 512;
    std::vector<int32_t> tok = read_vec<int32_t>(dir + "/gate3/tokens.i32");
    if ((int) tok.size() < P + n + 1) {
        fprintf(stderr, "gate 3 tokens missing in %s/gate3\n", dir.c_str());
        return false;
    }
    std::string err;
    if (!flash_train_probe(m, a, be, &err)) {
        fprintf(stderr, "supports_op probe: %s\n", err.c_str());
        return false;
    }
    printf("supports_op probe: every node of a step runs on %s\n", ggml_backend_name(be));

    FlashTrainWindow                  pre, win;
    FlashTrainExec                    x;
    const std::vector<FlashTrainSite> sites = flash_train_sites(a, m);
    x.backend = be;
    if (g_kind == FLASH_ADAPTER_DORA && !flash_train_dora_init(&x, sites, a->scale)) {
        fprintf(stderr, "DoRA init: %s\n", x.error.c_str());
        return false;
    }
    if (g_kind == FLASH_ADAPTER_LOKR) {
        perturb(sites, 3);
    }
    bool ok   = flash_train_window_init(&pre, m, be, P, 0, false, false) &&
              flash_train_window_init(&win, m, be, n, P, true, true) &&
              flash_train_window_set(&pre, m, tok.data(), nullptr) &&
              flash_train_window_set(&win, m, tok.data() + P, tok.data() + P + 1);
    if (!ok) {
        flash_train_window_free(&pre);
        flash_train_window_free(&win);
        return false;
    }
    Timer t;
    ok = flash_train_forward(&x, m, a, &pre, &win);
    ggml_backend_synchronize(be);
    printf("prefix forward (%d tokens): %.0f ms\n", P, t.ms());
    if (ok) {
        compare_prefix(m, &win, dir + "/gate3/prefix_states.safetensors", be);
        if (fixture_prefix && !load_fixture_prefix(m, &win, dir + "/gate3/prefix_states.safetensors")) {
            fprintf(stderr, "cannot load the oracle's prefix states\n");
            ok = false;
        }
    }
    float loss = 0;
    if (ok) {
        flash_train_adapter_zero_grad(a);
        t  = Timer();
        ok = flash_train_forward(&x, m, a, &win, nullptr);
        ggml_backend_synchronize(be);
        const double fwd = t.ms();
        // layer outputs against the oracle's hidden states: [0] embeddings, [i] output of logical i - 1
        std::vector<float> hid = read_vec<float>(dir + "/gate3/hidden.f32");
        const size_t       sz  = (size_t) m->n_embd * n;
        double             worst = 0;
        int                at    = -1;
        for (int i = 0; ok && i < 32 && hid.size() >= 33 * sz; i++) {
            std::vector<float> h = get(win.h[i]);
            double             r = compare(h.data(), hid.data() + i * sz, sz).rel;
            if (r > worst) {
                worst = r, at = i;
            }
        }
        printf("window forward: %.0f ms; hidden states vs oracle, worst rel L2 %.3e (index %d)\n", fwd, worst, at);
        t  = Timer();
        ok = ok && flash_train_backward(&x, m, a, &win, &loss);
        ggml_backend_synchronize(be);
        printf("window backward: %.0f ms\n", t.ms());
    }
    if (!ok) {
        fprintf(stderr, "%s\n", x.error.c_str());
    }
    flash_train_exec_free(&x);
    flash_train_window_free(&pre);
    if (!ok) {
        flash_train_window_free(&win);
        return false;
    }
    const double ref = 3.4285550117492676;
    bool         ok_loss, ok_g;
    if (g_kind == FLASH_ADAPTER_LOKR) {  // no oracle: a finite loss and live gradients
        ok_loss = std::isfinite(loss);
        printf("loss %.6f (LoKr, no oracle) -> %s\n", loss, ok_loss ? "pass" : "FAIL");
        ok_g = grads_live(sites, true);
    } else {
        ok_loss = fabs(loss - ref) <= 1e-3;
        printf("loss %.6f, oracle %.6f, |diff| %.3e -> %s\n", loss, ref, fabs(loss - ref), ok_loss ? "pass" : "FAIL");
        ok_g = compare_grads(m, a, dir + "/gate3/grads.safetensors", -1, 0.999, 1e30);
        ok_g = (g_kind != FLASH_ADAPTER_DORA || grads_live(sites, false)) && ok_g;
    }

    // soft labels with one-hot rows against the hard run
    std::vector<ggml_tensor *>      params, grads;
    std::vector<std::vector<float>> hard;
    flash_train_site_lists(sites, &params, &grads);
    for (ggml_tensor * g : grads) {
        hard.push_back(get(g));
    }
    const int            k = 8;
    std::vector<int32_t> ids((size_t) n * k);
    std::vector<float>   ps((size_t) n * k, 0.0f);
    for (int r = 0; r < n; r++) {
        for (int j = 0; j < k; j++) {
            ids[(size_t) r * k + j] = (tok[P + 1 + r] + j * 997) % m->n_vocab;
        }
        ps[(size_t) r * k] = 1.0f;
    }
    float soft_loss = 0;
    flash_train_adapter_zero_grad(a);
    ok = flash_train_window_set(&win, m, tok.data() + P, tok.data() + P + 1, ids.data(), ps.data(), k) &&
         flash_train_forward(&x, m, a, &win, nullptr) && flash_train_backward(&x, m, a, &win, &soft_loss);
    if (!ok) {
        fprintf(stderr, "%s\n", x.error.c_str());
    }
    size_t differ = 0;
    for (size_t i = 0; ok && i < grads.size(); i++) {
        differ += memcmp(get(grads[i]).data(), hard[i].data(), ggml_nbytes(grads[i])) != 0;
    }
    flash_train_exec_free(&x);
    const bool ok_soft = ok && soft_loss == loss && differ == 0;
    printf("one-hot soft labels: loss %.9g vs hard %.9g, %zu of %zu factor gradients differ -> %s\n", soft_loss, loss,
           differ, hard.size(), ok_soft ? "pass (bit-identical)" : "FAIL");
    flash_train_window_free(&win);
    return ok_loss && ok_g && ok_soft;
}

// Next-token logits of the inference LM (lm.h, F16 KV cache, flash attention) over every row.
static bool infer_logits(const std::string & path, const char * lora, const std::vector<int32_t> & tok, int n,
                         std::vector<float> * out) {
    FlashLM lm;
    bool    ok = flash_lm_load(&lm, path.c_str(), (int) GGML_PAD(n, 256), 2) &&
              (!lora || flash_lm_load_lora(&lm, lora, 1.0f));
    if (ok) {
        out->resize(lm.n_vocab);
        std::vector<int> ids(tok.begin(), tok.begin() + n);
        ok = flash_lm_decode(&lm, ids.data(), n, 0, lm.n_vocab, out->data());
    }
    flash_lm_free(&lm);
    return ok;
}

// Gate 4: the inference LM with the fixture adapter loaded (flash_lm_load_lora) against the
// training graph's forward, on gate 3's prefix and window: next-token logits of the last
// window token. Pass: cosine >= 0.999 and the gap at most a tenth of the adapter's effect on
// the inference logits, so a misplaced or transposed pair cannot pass.
static bool gate4(const FlashLM * m, FlashTrainAdapter * a, ggml_backend_t be, const std::string & path,
                  const std::string & dir) {
    const int            P = 1705, n = 512;
    std::vector<int32_t> tok = read_vec<int32_t>(dir + "/gate3/tokens.i32");
    if ((int) tok.size() < P + n) {
        fprintf(stderr, "gate 3 tokens missing in %s/gate3\n", dir.c_str());
        return false;
    }
    const std::vector<FlashTrainSite> sites = flash_train_sites(a, m);
    FlashTrainExec                    x;
    x.backend = be;
    if (g_kind == FLASH_ADAPTER_DORA && !flash_train_dora_init(&x, sites, a->scale)) {
        fprintf(stderr, "DoRA init: %s\n", x.error.c_str());
        return false;
    }
    if (g_kind != FLASH_ADAPTER_LORA) {
        perturb(sites, 4, 0.2f);  // a larger LoKr delta, so its effect stands well above the gate's floor
    }
    const std::string lora = (std::filesystem::temp_directory_path() / "flash-lm-gate4-adapter.safetensors").string();
    if (!flash_train_adapter_save(a, m, lora.c_str()) || !flash_train_adapter_read(a, m, lora.c_str())) {
        fprintf(stderr, "cannot write %s, or the trainer cannot read it back\n", lora.c_str());
        return false;
    }
    FlashTrainWindow pre, win;
    bool             ok = flash_train_window_init(&pre, m, be, P, 0, false, false) &&
              flash_train_window_init(&win, m, be, n, P, true, false) &&
              flash_train_window_set(&pre, m, tok.data(), nullptr) && flash_train_window_set(&win, m, tok.data() + P, nullptr) &&
              flash_train_forward(&x, m, a, &pre, &win) && flash_train_forward(&x, m, a, &win, nullptr);
    std::vector<float> h(m->n_embd), norm(m->n_embd), emb, train;
    if (ok) {
        const int L = (int) win.order.size();
        ggml_backend_tensor_get(win.h[L], h.data(), (size_t) (n - 1) * m->n_embd * sizeof(float), h.size() * sizeof(float));
        ggml_backend_tensor_get(m->output_norm, norm.data(), 0, norm.size() * sizeof(float));
        emb = get(m->tok_embd);
        double ss = 0;
        for (float v : h) {
            ss += (double) v * v;
        }
        const float r = 1.0f / sqrtf((float) (ss / m->n_embd) + m->eps);
        for (int i = 0; i < m->n_embd; i++) {
            h[i] *= r * norm[i];
        }
        train.resize(m->n_vocab);
        for (int v = 0; v < m->n_vocab; v++) {
            double s = 0;
            for (int i = 0; i < m->n_embd; i++) {
                s += (double) emb[(size_t) v * m->n_embd + i] * h[i];
            }
            train[v] = (float) s;
        }
    } else {
        fprintf(stderr, "%s\n", x.error.c_str());
    }
    flash_train_exec_free(&x);
    flash_train_window_free(&pre);
    flash_train_window_free(&win);
    std::vector<float> base, with;
    ok = ok && infer_logits(path, nullptr, tok, P + n, &base) && infer_logits(path, lora.c_str(), tok, P + n, &with);
    std::filesystem::remove(lora);
    if (!ok) {
        return false;
    }
    double gap = 0, effect = 0, ref = 0;
    for (int v = 0; v < m->n_vocab; v++) {
        gap += ((double) with[v] - train[v]) * ((double) with[v] - train[v]);
        effect += ((double) with[v] - base[v]) * ((double) with[v] - base[v]);
        ref += (double) train[v] * train[v];
    }
    const Cmp  c    = compare(with.data(), train.data(), with.size());
    const bool pass = c.cos >= 0.999 && sqrt(gap) <= 0.1 * sqrt(effect);
    printf("inference with adapter vs training graph: cosine %.6f, rel L2 %.3e; adapter effect on inference "
           "rel L2 %.3e -> %s\n", c.cos, sqrt(gap / ref), sqrt(effect / ref), pass ? "pass" : "FAIL");
    return pass;
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr,
                "usage: %s <lm.gguf> <fixtures dir> --gate 2|3|4 [--backend NAME] [--native] [--fixture-prefix]\n",
                argv[0]);
        return 2;
    }
    const std::string path = argv[1], dir = argv[2];
    int               gate = 0;
    std::string       backend;
    bool              native = false, fixture_prefix = false;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--gate") && i + 1 < argc) {
            gate = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--backend") && i + 1 < argc) {
            backend = argv[++i];
        } else if (!strcmp(argv[i], "--native")) {
            native = true;
        } else if (!strcmp(argv[i], "--fixture-prefix")) {
            fixture_prefix = true;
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
    if (gate < 2 || gate > 4 || g_kind < 0 || g_lokr_dim < 1 || g_rank < 1 || g_lokr_factor == 0 ||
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
    FlashLM           m;
    FlashTrainAdapter a;
    Timer             t;
    native = native || gate == 4;
    // the fixture's rank 8, alpha 16 (LoKr: dim 8, factor 8, its factors drawn by the gates)
    if (!flash_train_load(&m, path.c_str(), be, !native, 2) ||
        !flash_train_adapter_init(&a, &m, be, g_kind == FLASH_ADAPTER_LOKR ? g_lokr_dim : g_rank, 16.0f, g_kind, g_lokr_factor) ||
        (g_kind != FLASH_ADAPTER_LOKR && g_rank == 8 && !flash_train_adapter_read(&a, &m, (dir + "/adapter.safetensors").c_str()))) {
        return 1;
    }
    if (g_kind != FLASH_ADAPTER_LOKR && g_rank != 8) {
        perturb(flash_train_sites(&a, &m), 5, 0.2f, true);
    }
    printf("loaded %s on %s (%s weights, %s adapter) in %.0f ms\n", path.c_str(), ggml_backend_name(be),
           native ? "native" : "F32", flash_adapter_kind_name(g_kind), t.ms());
    const bool ok = gate == 2 ? gate2(&m, &a, be, dir) :
                    gate == 3 ? gate3(&m, &a, be, dir, fixture_prefix) : gate4(&m, &a, be, path, dir);
    printf("GATE %d: %s\n", gate, ok ? "PASS" : "FAIL");
    flash_train_adapter_free(&a);
    flash_train_unload(&m);
    ggml_backend_free(be);
    return ok ? 0 : 1;
}
