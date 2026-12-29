// Self-check: the shipped Lua DOPRI5 solver (engine/plugins/solvers/dopri5.lua),
// driven through lua_call_solver_step exactly as hot-step-sampler.h and
// hot-step-sampler-trt.h drive it, must
//   - stop after the first attempt on a NaN/Inf velocity (6 model evals, not 48)
//     and report SolverState.dopri5_status = 2,
//   - report dopri5_status = 1 when a stiff field exhausts the 8-attempt budget,
//   - report dopri5_status = 0 on a smooth field and land on t_prev.
// The status field is detected with SFINAE so this file also builds against
// headers that lack it (it then reads -1 = "no status").
//
// Build (needs a static LuaJIT lib, e.g. from vendor/luajit/src/msvcbuild.bat static):
//   cl /std:c++17 /EHsc /utf-8 /I..\src /I..\vendor\luajit\src test-lua-dopri5-status.cpp lua51.lib
// Run:
//   test-lua-dopri5-status.exe ..\plugins\solvers\dopri5.lua
#include "lua-plugin.h"
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

template <class S> static auto status_of(const S & s, int) -> decltype((int) s.dopri5_status) {
    return s.dopri5_status;
}
template <class S> static int status_of(const S &, long) {
    return -1;
}
template <class S> static auto substeps_of(const S & s, int) -> decltype((int) s.dopri5_substeps) {
    return s.dopri5_substeps;
}
template <class S> static int substeps_of(const S &, long) {
    return -1;
}

template <class S> static auto poison(S & s, int) -> decltype(s.dopri5_status = 99, void()) {
    s.dopri5_status   = 99;
    s.dopri5_substeps = 99;
}
template <class S> static void poison(S &, long) {}

static int g_pass = 0, g_fail = 0;

static void check(const char * name, bool ok, const std::string & got) {
    std::printf("  [%s] %-44s got %s\n", ok ? "PASS" : "FAIL", name, got.c_str());
    (ok ? g_pass : g_fail)++;
}

enum Field { F_NAN, F_INF, F_STIFF, F_CONST };

struct Result {
    int                status;
    int                substeps;
    int                nfe;
    std::vector<float> x;
};

static Result run(const char * path, const char * dir, Field field, bool nan_k1) {
    LuaPlugin plugin;
    if (!lua_load_plugin(plugin, path, dir)) {
        std::fprintf(stderr, "cannot load %s\n", path);
        std::exit(2);
    }
    const int          n = 4;
    const float        lambda = 1e4f, c = 0.5f;
    const float        t_curr = 1.0f, t_prev = 0.9f;
    std::vector<float> x = {0.10f, -0.20f, 0.30f, -0.40f};
    std::vector<float> v(n), vt_buf(n, 0.0f);
    for (int i = 0; i < n; i++) {
        v[i] = field == F_STIFF ? lambda * x[i] : c;
    }
    if (nan_k1) {
        v[0] = std::numeric_limits<float>::quiet_NaN();
    }

    int           nfe      = 0;
    SolverModelFn model_fn = [&](const float * xt, float) {
        nfe++;
        for (int i = 0; i < n; i++) {
            switch (field) {
                case F_NAN:   vt_buf[i] = std::numeric_limits<float>::quiet_NaN(); break;
                case F_INF:   vt_buf[i] = std::numeric_limits<float>::infinity(); break;
                case F_STIFF: vt_buf[i] = lambda * xt[i]; break;
                case F_CONST: vt_buf[i] = c; break;
            }
        }
    };

    SolverState state;
    state.batch_n = 1;
    state.n_per   = n;
    // Pre-poison so a bridge that never writes the fields cannot pass by accident.
    poison(state, 0);
    lua_call_solver_step(plugin, x.data(), v.data(), t_curr, t_prev, n, state, model_fn, vt_buf.data(), {});
    Result r{ status_of(state, 0), substeps_of(state, 0), nfe, x };
    lua_close(plugin.L);
    plugin.L = nullptr;
    return r;
}

static std::string fmt(const char * f, double a, double b = 0, double c = 0) {
    char buf[160];
    std::snprintf(buf, sizeof buf, f, a, b, c);
    return buf;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s path/to/dopri5.lua\n", argv[0]);
        return 2;
    }
    std::string path = argv[1];
    std::string dir  = path.substr(0, path.find_last_of("/\\") == std::string::npos ? 0 : path.find_last_of("/\\"));
    if (dir.empty()) {
        dir = ".";
    }
    const float x0[4] = {0.10f, -0.20f, 0.30f, -0.40f};

    std::printf("NaN field (model returns NaN):\n");
    Result r = run(path.c_str(), dir.c_str(), F_NAN, false);
    check("status == 2 (non-finite stop)", r.status == 2, fmt("%g", r.status));
    check("model evals == 6 (one attempt, not 8)", r.nfe == 6, fmt("%g", r.nfe));
    bool same = true;
    for (int i = 0; i < 4; i++) same = same && r.x[i] == x0[i];
    check("xt left at last accepted state (x0)", same, fmt("x[0]=%g", r.x[0]));

    std::printf("NaN k1 (input velocity NaN):\n");
    r = run(path.c_str(), dir.c_str(), F_CONST, true);
    check("status == 2", r.status == 2, fmt("%g", r.status));
    check("model evals == 6", r.nfe == 6, fmt("%g", r.nfe));

    std::printf("Inf field (model returns +Inf):\n");
    r = run(path.c_str(), dir.c_str(), F_INF, false);
    check("status == 2", r.status == 2, fmt("%g", r.status));
    check("model evals == 6", r.nfe == 6, fmt("%g", r.nfe));

    std::printf("Stiff field (v = 1e4 * x, h = 0.1):\n");
    r = run(path.c_str(), dir.c_str(), F_STIFF, false);
    check("status == 1 (sub-step cap hit)", r.status == 1, fmt("%g", r.status));
    check("substeps == 8 (the cap)", r.substeps == 8, fmt("%g", r.substeps));
    check("model evals <= 48 (cap holds)", r.nfe <= 48, fmt("%g", r.nfe));

    std::printf("Smooth control (v = 0.5):\n");
    r = run(path.c_str(), dir.c_str(), F_CONST, false);
    check("status == 0 (reached t_prev)", r.status == 0, fmt("%g", r.status));
    check("substeps >= 1", r.substeps >= 1, fmt("%g", r.substeps));
    check("x[0] == x0 - 0.1*0.5 = 0.05", std::fabs(r.x[0] - 0.05f) < 1e-5f, fmt("%.7f", r.x[0]));

    std::printf("RESULT %d/%d passed\n", g_pass, g_pass + g_fail);
    return g_fail ? 1 : 0;
}
