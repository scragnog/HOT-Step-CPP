// SolverStatusLog: a generation whose DOPRI5 steps stop on NaN/Inf or run out of
// sub-steps gets one summary line, a clean one gets none. Real steps through
// lua_call_solver_step with the shipped plugin. CPU only. Run from the repo root.
#include "lua-plugin.h"

#include <cstdio>
#include <limits>
#include <string>
#include <vector>

static int failures = 0;

static void check(const std::string & got, const std::string & want, const char * what) {
    std::printf("%s %s\n", got == want ? "ok  " : "FAIL", what);
    if (got != want) std::printf("     got  \"%s\"\n     want \"%s\"\n", got.c_str(), want.c_str());
    failures += got != want;
}

enum Field { SMOOTH, STIFF, BAD };

// One generation: a solver step per field, noted as the samplers do.
static std::string generation(LuaPlugin & plugin, const std::vector<Field> & fields) {
    const int       n = 4;
    SolverState     state;
    SolverStatusLog log;
    state.batch_n = 1;
    state.n_per   = n;
    for (int step = 0; step < (int) fields.size(); step++) {
        const Field        field = fields[(size_t) step];
        const float        t     = 1.0f - 0.1f * (float) step;
        std::vector<float> x     = { 0.10f, -0.20f, 0.30f, -0.40f }, v(n), vt_buf(n);
        const auto         f     = [&](float xi) {
            return field == BAD ? std::numeric_limits<float>::quiet_NaN() : field == STIFF ? 1e4f * xi : 0.5f;
        };
        for (int i = 0; i < n; i++) v[i] = f(x[i]);
        SolverModelFn model_fn = [&](const float * xt, float) {
            for (int i = 0; i < n; i++) vt_buf[i] = f(xt[i]);
        };
        state.step_index = step;
        lua_call_solver_step(plugin, x.data(), v.data(), t, t - 0.1f, n, state, model_fn, vt_buf.data(), {});
        log.note(state, step);
    }
    log.emit(plugin.name);
    return log.summary(plugin.name);
}

int main() {
    LuaPlugin plugin;
    if (!lua_load_plugin(plugin, "engine/plugins/solvers/dopri5.lua", "engine/plugins/solvers")) return 2;

    check(generation(plugin, { SMOOTH, SMOOTH, SMOOTH }), "", "a clean generation says nothing");
    check(generation(plugin, { SMOOTH, SMOOTH, BAD, SMOOTH }),
          "[Solver] dopri5: stopped on NaN/Inf in 1 step(s), first at step 3", "one NaN step");
    check(generation(plugin, { STIFF, STIFF, STIFF }), "[Solver] dopri5: ran out of sub-steps in 3 step(s)",
          "every step hits the cap");
    check(generation(plugin, { SMOOTH, STIFF, SMOOTH, STIFF, BAD, BAD }),
          "[Solver] dopri5: stopped on NaN/Inf in 2 step(s), first at step 5; ran out of sub-steps in 2 step(s)",
          "both, on one line");

    std::printf("%d failures\n", failures);
    return failures ? 1 : 0;
}
