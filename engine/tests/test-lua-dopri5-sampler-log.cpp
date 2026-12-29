// Self-check: a generation that runs the shipped Lua DOPRI5 solver
// (engine/plugins/solvers/dopri5.lua) and hits the NaN stop or the sub-step cap
// must log ONE summary per generation through SolverStatusLog:
//   [Solver] dopri5 stopped: NaN at step k
//   [Solver] dopri5 cap hit N times
// and both sampler call sites (hot-step-sampler.h, hot-step-sampler-trt.h) must
// feed it after lua_call_solver_step and emit it after the step loop.
//
// SolverStatusLog is forward-declared before the include, so this file also
// builds against a lua-plugin.h that lacks it (every check then fails with
// "no SolverStatusLog" instead of the file not compiling).
//
// Build (needs a static LuaJIT lib, e.g. from vendor/luajit/src/msvcbuild.bat lua52compat static):
//   cl /std:c++17 /EHsc /utf-8 /I..\src /I..\vendor\luajit\src test-lua-dopri5-sampler-log.cpp lua51.lib
// Run:
//   test-lua-dopri5-sampler-log.exe ..\plugins\solvers\dopri5.lua ..\src\hot-step-sampler.h ..\src\hot-step-sampler-trt.h
struct SolverStatusLog;  // completed by lua-plugin.h on a tree that has the summary log
#include "lua-plugin.h"

#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

template <class T, class = void> struct is_complete : std::false_type {};
template <class T> struct is_complete<T, std::void_t<decltype(sizeof(T))>> : std::true_type {};
static constexpr bool kHasLog = is_complete<SolverStatusLog>::value;

static int g_pass = 0, g_fail = 0;

static void check(const char * name, bool ok, const std::string & got) {
    std::printf("  [%s] %-52s got %s\n", ok ? "PASS" : "FAIL", name, got.c_str());
    (ok ? g_pass : g_fail)++;
}

static std::string show(const std::string & s) {
    if (!kHasLog) return "<no SolverStatusLog>";
    if (s.empty()) return "\"\"";
    std::string o = "\"";
    for (char ch : s) o += ch == '\n' ? std::string("\\n") : std::string(1, ch);
    return o + "\"";
}

enum Field { F_CONST, F_STIFF, F_NAN };

// One simulated generation: one lua_call_solver_step per entry of `fields`,
// the log fed after each step exactly as the samplers do. Returns the summary
// text and how many bytes emit() wrote when called twice.
struct GenOut {
    std::string summary;
    std::string emitted;
    std::string name;
};

template <class L = SolverStatusLog>
static GenOut run_gen(const std::string & path, const std::string & dir, const std::vector<Field> & fields) {
    GenOut     out;
    LuaPlugin  plugin;
    if (!lua_load_plugin(plugin, path.c_str(), dir.c_str())) {
        std::fprintf(stderr, "cannot load %s\n", path.c_str());
        std::exit(2);
    }
    out.name = plugin.name;
    const int   n      = 4;
    const float lambda = 1e4f, c = 0.5f;
    SolverState state;
    state.batch_n = 1;
    state.n_per   = n;

    if constexpr (is_complete<L>::value) {
        L log;
        for (int step = 0; step < (int) fields.size(); step++) {
            const Field        field  = fields[step];
            const float        t_curr = 1.0f - 0.1f * step, t_prev = t_curr - 0.1f;
            std::vector<float> x = { 0.10f, -0.20f, 0.30f, -0.40f };
            std::vector<float> v(n), vt_buf(n, 0.0f);
            for (int i = 0; i < n; i++) v[i] = field == F_STIFF ? lambda * x[i] : c;
            SolverModelFn model_fn = [&](const float * xt, float) {
                for (int i = 0; i < n; i++) {
                    vt_buf[i] = field == F_NAN   ? std::numeric_limits<float>::quiet_NaN() :
                                field == F_STIFF ? lambda * xt[i] :
                                                   c;
                }
            };
            state.step_index = step;
            lua_call_solver_step(plugin, x.data(), v.data(), t_curr, t_prev, n, state, model_fn, vt_buf.data(), {});
            log.note(state, step);
        }
        out.summary = log.summary(plugin.name);
        FILE * f    = std::tmpfile();
        log.emit(plugin.name, f);
        log.emit(plugin.name, f);  // second call in the same generation must be silent
        std::fflush(f);
        std::rewind(f);
        char buf[512];
        while (std::fgets(buf, sizeof buf, f)) out.emitted += buf;
        std::fclose(f);
    }
    lua_close(plugin.L);
    plugin.L = nullptr;
    return out;
}

static std::string slurp(const char * p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "cannot read %s\n", p);
        std::exit(2);
    }
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// The sampler must declare a SolverStatusLog, call note() right after its
// lua_call_solver_step (before the next statement block), and emit() after it.
static void guard_sampler(const char * label, const char * path) {
    const std::string src  = slurp(path);
    const size_t      decl = src.find("SolverStatusLog solver_status_log");
    const size_t      call = src.find("lua_call_solver_step(");
    const size_t      note = src.find("solver_status_log.note(solver_state, step)");
    const size_t      emit = src.find("solver_status_log.emit(solver_plugin->name)");
    const bool        near = call != std::string::npos && note != std::string::npos && note > call && note - call < 400;
    char              got[160];
    std::snprintf(got, sizeof got, "decl=%s call->note=%lld emit_after=%s", decl != std::string::npos ? "yes" : "no",
                  (call != std::string::npos && note != std::string::npos) ? (long long) note - (long long) call : -1LL,
                  (emit != std::string::npos && emit > note && note != std::string::npos) ? "yes" : "no");
    std::string name = std::string(label) + ": declares, notes after step, emits after loop";
    check(name.c_str(), decl != std::string::npos && near && emit != std::string::npos && emit > note, got);
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s dopri5.lua hot-step-sampler.h hot-step-sampler-trt.h\n", argv[0]);
        return 2;
    }
    const std::string path = argv[1];
    const size_t      cut  = path.find_last_of("/\\");
    const std::string dir  = cut == std::string::npos ? "." : path.substr(0, cut);

    std::printf("Generation A: 6 steps, cap hit on steps 2 and 4, NaN stop on steps 5 and 6:\n");
    GenOut a = run_gen(path, dir, { F_CONST, F_STIFF, F_CONST, F_STIFF, F_NAN, F_NAN });
    const std::string nm = a.name;
    const std::string want_a =
        "[Solver] " + nm + " stopped: NaN at step 5 (2 steps stopped)\n[Solver] " + nm + " cap hit 2 times\n";
    check("summary names first NaN step 5 and 2 cap hits", kHasLog && a.summary == want_a, show(a.summary));
    check("emit() twice writes the summary exactly once", kHasLog && a.emitted == want_a, show(a.emitted));

    std::printf("Generation B: 4 steps, single NaN stop on step 3:\n");
    GenOut b = run_gen(path, dir, { F_CONST, F_CONST, F_NAN, F_CONST });
    const std::string want_b = "[Solver] " + nm + " stopped: NaN at step 3\n";
    check("summary == 'stopped: NaN at step 3'", kHasLog && b.summary == want_b, show(b.summary));

    std::printf("Generation C: 3 steps, cap hit on every step:\n");
    GenOut c = run_gen(path, dir, { F_STIFF, F_STIFF, F_STIFF });
    const std::string want_c = "[Solver] " + nm + " cap hit 3 times\n";
    check("summary == 'cap hit 3 times'", kHasLog && c.summary == want_c, show(c.summary));

    std::printf("Generation D: 5 smooth steps (control):\n");
    GenOut d = run_gen(path, dir, { F_CONST, F_CONST, F_CONST, F_CONST, F_CONST });
    check("no summary and nothing emitted", kHasLog && d.summary.empty() && d.emitted.empty(),
          show(d.summary) + " / " + show(d.emitted));

    std::printf("Sampler call sites:\n");
    guard_sampler("hot-step-sampler.h", argv[2]);
    guard_sampler("hot-step-sampler-trt.h", argv[3]);

    std::printf("RESULT %d/%d passed\n", g_pass, g_pass + g_fail);
    return g_fail ? 1 : 0;
}
