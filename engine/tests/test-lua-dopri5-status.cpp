// The shipped Lua DOPRI5 solver (engine/plugins/solvers/dopri5.lua), driven through
// lua_call_solver_step as the samplers drive it: how a step ends, and how much of
// the 8-attempt budget (6 model evaluations each) a NaN or Inf costs.
// CPU only, a synthetic velocity field. Run from the repo root.
#include "lua-plugin.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

static int failures = 0;

static void check(bool ok, const char * what, double got) {
    std::printf("%s %s (got %g)\n", ok ? "ok  " : "FAIL", what, got);
    failures += !ok;
}

static const float NaN = std::numeric_limits<float>::quiet_NaN();
static const float Inf = std::numeric_limits<float>::infinity();

static const int                n  = 4;
static const std::vector<float> x0 = { 0.10f, -0.20f, 0.30f, -0.40f };

struct Result {
    int                status;
    int                evals;
    std::vector<float> x;
};

// One step from t = 1.0 to 0.9. field(x, eval) is the velocity at x on the
// eval-th model call; k1 is what the sampler computed before the step.
template <class F> static Result run(LuaPlugin & plugin, F field, float k1_first = NAN, float x_first = x0[0]) {
    std::vector<float> x = x0, v(n), vt_buf(n, 0.0f);
    x[0] = x_first;
    for (int i = 0; i < n; i++) v[i] = field(x[i], 0);
    if (!std::isnan(k1_first)) v[0] = k1_first;
    int           evals    = 0;
    SolverModelFn model_fn = [&](const float * xt, float) {
        evals++;
        for (int i = 0; i < n; i++) vt_buf[i] = field(xt[i], evals);
    };
    SolverState state;
    state.batch_n       = 1;
    state.n_per         = n;
    state.dopri5_status = 99;  // a bridge that never writes it must not pass
    lua_call_solver_step(plugin, x.data(), v.data(), 1.0f, 0.9f, n, state, model_fn, vt_buf.data(), {});
    return { state.dopri5_status, evals, x };
}

int main() {
    LuaPlugin plugin;
    if (!lua_load_plugin(plugin, "engine/plugins/solvers/dopri5.lua", "engine/plugins/solvers")) return 2;
    const auto smooth = [](float, int) { return 0.5f; };

    Result r = run(plugin, smooth);
    check(r.status == 0, "smooth field: reached the end", r.status);
    check(std::fabs(r.x[0] - 0.05f) < 1e-5f, "smooth field: x0 - 0.1 * 0.5", r.x[0]);

    r = run(plugin, [](float x, int) { return 1e4f * x; });
    check(r.status == 1, "stiff field: ran out of sub-steps", r.status);
    check(r.evals == 48, "stiff field: 8 attempts", r.evals);

    // A bad start cannot be fixed by a smaller step: stop before any evaluation.
    r = run(plugin, smooth, Inf);
    check(r.status == 2, "Inf k1: stopped on NaN/Inf", r.status);
    check(r.evals == 0, "Inf k1: no evaluation", r.evals);
    check(r.x == x0, "Inf k1: x left where it was", r.x[0]);

    // An infinite latent under a finite velocity scales the error norm to 0, which
    // looks like a perfect step.
    for (float bad : { Inf, -Inf, NaN }) {
        r = run(plugin, smooth, NAN, bad);
        check(r.status == 2, "bad latent, finite velocity: stopped on NaN/Inf", r.status);
        check(r.evals == 0, "bad latent, finite velocity: no evaluation", r.evals);
    }

    // A stage that overflows on the full step but not on a fifth of it: the retry
    // rescues the step, as it does without the status.
    r = run(plugin, [](float, int eval) { return eval >= 1 && eval <= 6 ? Inf : 0.5f; });
    check(r.status == 0, "Inf on the first attempt only: recovered", r.status);
    check(r.evals == 18, "Inf on the first attempt only: 3 attempts", r.evals);
    check(std::fabs(r.x[0] - 0.05f) < 1e-5f, "Inf on the first attempt only: right answer", r.x[0]);

    // NaN every time from a finite start: the retries are used up.
    r = run(plugin, [](float, int eval) { return eval ? NaN : 0.5f; });
    check(r.status == 2, "NaN on every attempt: stopped on NaN/Inf", r.status);
    check(r.evals == 48, "NaN on every attempt: 8 attempts", r.evals);
    check(r.x == x0, "NaN on every attempt: x left where it was", r.x[0]);

    std::printf("%d failures\n", failures);
    return failures ? 1 : 0;
}
