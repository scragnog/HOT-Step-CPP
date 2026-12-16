#pragma once
// Adapter checks shared by flash-lm-train-gate and flash-dit-train-gate for the kinds the PyTorch
// oracle does not cover (DoRA, LoKr): factor draws, live gradients, and central differences.

#include "../src/flash/flash-lm-train-stack.h"

#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

static std::vector<float> fg_get(ggml_tensor * t) {
    std::vector<float> v(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    return v;
}

// Every factor of a kind other than the fixture's: LoKr factors at random (the zero-init ones
// small, as after some training), DoRA's m moved off the norm by up to 20%. lora: LoRA's A and B
// at random too (a rank the fixture does not have).
static void perturb(const std::vector<FlashTrainSite> & sites, uint32_t seed, float small = 0.05f, bool lora = false) {
    std::mt19937 rng(seed);
    for (const FlashTrainSite & s : sites) {
        std::vector<FlashSiteParam> ps;
        flash_site_params(*s.p, &ps);
        for (const FlashSiteParam & q : ps) {
            std::vector<float> v = fg_get(q.t);
            if (q.t == s.p->m) {
                std::uniform_real_distribution<float> u(-0.2f, 0.2f);
                for (float & x : v) {
                    x *= 1.0f + u(rng);
                }
            } else if (s.p->lokr.w1 || lora) {
                const float                           b = (q.zero_init ? small : 1.0f) / sqrtf((float) q.t->ne[0]);
                std::uniform_real_distribution<float> u(-b, b);
                for (float & x : v) {
                    x = u(rng);
                }
            } else {
                continue;
            }
            ggml_backend_tensor_set(q.t, v.data(), 0, ggml_nbytes(q.t));
        }
    }
}

// Every factor gradient finite and nonzero; DoRA's m only (its A and B go to the oracle) unless all.
static bool grads_live(const std::vector<FlashTrainSite> & sites, bool all) {
    int count = 0, bad = 0;
    for (const FlashTrainSite & s : sites) {
        std::vector<FlashSiteParam> ps, gs;
        flash_site_params(*s.p, &ps);
        flash_site_params(*s.g, &gs);
        for (size_t i = 0; i < ps.size(); i++) {
            if (!all && ps[i].t != s.p->m) {
                continue;
            }
            bool nz = false, fin = true;
            for (float f : fg_get(gs[i].t)) {
                nz  = nz || f != 0.0f;
                fin = fin && std::isfinite(f);
            }
            if (!nz || !fin) {
                fprintf(stderr, "  FAIL %s: %s\n", ggml_get_name(ps[i].t), fin ? "all zero" : "not finite");
                bad++;
            }
            count++;
        }
    }
    printf("%s gradients: %d tensors, %d all zero or not finite -> %s\n", all ? "factor" : "magnitude", count, bad,
           bad || !count ? "FAIL" : "pass");
    return bad == 0 && count > 0;
}

// Central differences against the analytic gradients, one direction per factor kind (suffix):
// d = that kind's gradient over its norm, so g.d = |g|. loss() runs the forward at the current
// factors. eps is 1e-3 of the kind's factor norm.
static bool fd_check(const std::vector<FlashTrainSite> & sites, const std::function<double()> & loss) {
    std::map<std::string, std::vector<std::pair<ggml_tensor *, ggml_tensor *>>> kinds;
    for (const FlashTrainSite & s : sites) {
        std::vector<FlashSiteParam> ps, gs;
        flash_site_params(*s.p, &ps);
        flash_site_params(*s.g, &gs);
        for (size_t i = 0; i < ps.size(); i++) {
            kinds[ps[i].suffix].push_back({ ps[i].t, gs[i].t });
        }
    }
    bool ok = true;
    for (auto & k : kinds) {
        std::vector<std::vector<float>> p0, g;
        double                          gg = 0, pp = 0;
        for (auto & t : k.second) {
            p0.push_back(fg_get(t.first));
            g.push_back(fg_get(t.second));
            for (size_t i = 0; i < g.back().size(); i++) {
                gg += (double) g.back()[i] * g.back()[i];
                pp += (double) p0.back()[i] * p0.back()[i];
            }
        }
        const double gn = sqrt(gg), eps = 1e-3 * sqrt(pp);
        auto         at = [&](double sign) {
            for (size_t j = 0; j < k.second.size(); j++) {
                std::vector<float> v = p0[j];
                for (size_t i = 0; i < v.size(); i++) {
                    v[i] += (float) (sign * eps * g[j][i] / gn);
                }
                ggml_backend_tensor_set(k.second[j].first, v.data(), 0, v.size() * sizeof(float));
            }
            return loss();
        };
        const double lp = at(1), lm = at(-1);
        for (size_t j = 0; j < k.second.size(); j++) {
            ggml_backend_tensor_set(k.second[j].first, p0[j].data(), 0, p0[j].size() * sizeof(float));
        }
        const double fd = (lp - lm) / (2 * eps), rel = fabs(fd - gn) / gn;
        const bool   pass = gn > 0 && rel <= 1e-2;
        printf("finite difference %-24s %zu tensors: fd %.6e, g.d %.6e, rel %.2e -> %s\n", k.first.c_str(),
               k.second.size(), fd, gn, rel, pass ? "pass" : "FAIL");
        ok = ok && pass;
    }
    return ok;
}
