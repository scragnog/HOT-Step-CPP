// test-flash-plugins: the Lua solver and scheduler plugins on the Flash solve (flash/flash-plugins.h,
// dit_solve in flash/dit-generate.h). No model: a synthetic velocity field stands in for the DiT.
// Run from the repo root (it loads engine/plugins/*). Exit 1 on any failure.

#include "flash/flash-plugins.h"

#include <cmath>
#include <cstdio>

using namespace flash;

static int failures = 0;

static void check(bool ok, const char * what, double value) {
    printf("%s %s (%.3g)\n", ok ? "ok  " : "FAIL", what, value);
    failures += !ok;
}

// Smooth and nonlinear in x and t, so a higher-order solver differs from Euler.
static void synthetic(const float * x, float t, float * v, size_t n) {
    for (size_t i = 0; i < n; i++) {
        v[i] = 0.6f * x[i] * (1.0f + t) + std::cos(3.0f * t + 0.05f * (float) (i % 128)) - 0.5f * std::sin(x[i]);
    }
}

static const int frames = 12;

static std::vector<float> make_noise(uint64_t seed) {
    return dit_seeded_noise(frames, seed);
}

static std::vector<float> run(const FlowHooks & hooks, const std::string & sampler, int steps,
                              const std::vector<float> & noise, const std::vector<float> & reference = {},
                              int redo = 0, const FlowField & field = nullptr) {
    DitRequest r{};
    r.steps     = steps;
    r.sampler   = sampler;
    r.plugins   = hooks;
    r.reference = reference;
    r.redo      = redo;
    const std::vector<float> tail(128, 0.25f);  // one padding row, as an odd full-context song has
    return dit_solve(r, frames, noise, tail, 1.0f, field ? field : [](const float * x, float t, float * v) {
        synthetic(x, t, v, (frames + 1) * 128);
    });
}

static double rms(const std::vector<float> & a) {
    double s = 0;
    for (float v : a) s += (double) v * v;
    return std::sqrt(s / (double) a.size());
}

static double rms_diff(const std::vector<float> & a, const std::vector<float> & b) {
    double s = 0;
    for (size_t i = 0; i < a.size(); i++) s += ((double) a[i] - b[i]) * ((double) a[i] - b[i]);
    return std::sqrt(s / (double) a.size());
}

static double max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    double m = 0;
    for (size_t i = 0; i < a.size(); i++) m = std::max(m, std::fabs((double) a[i] - b[i]));
    return m;
}

static LuaPlugin load(const char * file) {
    LuaPlugin plugin;
    const std::string path = std::string("engine/plugins/") + file;
    const std::string dir  = path.substr(0, path.rfind('/'));
    if (!lua_load_plugin(plugin, path.c_str(), dir.c_str())) {
        fprintf(stderr, "could not load %s (run from the repo root)\n", path.c_str());
        exit(1);
    }
    return plugin;
}

static FlowHooks hooks(LuaPlugin * solver, LuaPlugin * scheduler = nullptr) {
    auto r       = std::make_shared<MM3PluginRun>();
    r->solver    = solver;
    r->scheduler = scheduler;
    r->active    = true;
    r->lua_ctx   = plugins_context();
    return plugin_hooks(r, 42);
}

struct Stop {};  // like flash::Cancelled, not a std::exception

int main() {
    LuaPlugin euler = load("solvers/euler.lua"), heun = load("solvers/heun.lua"), dpm2m = load("solvers/dpm2m.lua");
    LuaPlugin loop = load("solvers/md_confluence_v3.lua"), linear = load("schedulers/linear.lua");
    const auto noise = make_noise(7);

    // Euler through Lua (double, rounded on store) against the native (x0, eps) Euler.
    const auto native = run({}, "euler", 16, noise);
    const auto plugin = run(hooks(&euler), "euler", 16, noise);
    check(max_diff(native, plugin) < 1e-4 * rms(native), "euler plugin vs native euler, max diff / latent rms",
          max_diff(native, plugin) / rms(native));

    // The linear scheduler at shift 1 against the native grid.
    auto lin = std::make_shared<MM3PluginRun>();
    lin->scheduler = &linear;
    lin->lua_ctx   = plugins_context();
    const auto grid = plugins_grid(*lin, 16), times = flow_times(16, 1.0f);
    double grid_diff = grid.size() == times.size() ? 0 : 1;
    for (size_t i = 0; i < std::min(grid.size(), times.size()); i++) grid_diff = std::max(grid_diff, std::fabs(grid[i] - times[i]));
    check(grid_diff <= 1e-6, "linear scheduler at shift 1 vs flow_times, max diff", grid_diff);
    // A scheduler alone keeps the native sampler, on the plugin grid.
    FlowHooks only_grid;
    only_grid.grid = [&](int steps) { return plugins_grid(*lin, steps); };
    check(max_diff(run(only_grid, "ab3", 16, noise), run({}, "ab3", 16, noise)) < 1e-5 * rms(native),
          "native ab3 on the linear grid vs native ab3", max_diff(run(only_grid, "ab3", 16, noise), run({}, "ab3", 16, noise)));

    // A scheduler that repeats times (power, exponent 5, 100 steps clamps the tail to 1e-6): the grid
    // must come back strictly descending to 0, or native AB3's history divides by a zero gap.
    LuaPlugin power = load("schedulers/power.lua");
    auto pow5 = std::make_shared<MM3PluginRun>();
    pow5->scheduler                    = &power;
    pow5->lua_ctx                      = plugins_context();
    pow5->sel.params["power:exponent"] = "5";
    const auto tied = plugins_grid(*pow5, 100);
    bool descending = !tied.empty() && tied.back() == 0;
    for (size_t i = 1; i < tied.size(); i++) descending = descending && tied[i] < tied[i - 1];
    check(descending, "power^5 grid at 100 steps strictly descending to 0, entries", (double) tied.size());
    FlowHooks tied_grid;
    tied_grid.grid = [&](int steps) { return plugins_grid(*pow5, steps); };
    for (const char * sampler : { "ab3", "midpoint", "euler" }) {
        const auto out = run(tied_grid, sampler, 100, noise);
        const bool finite = std::all_of(out.begin(), out.end(), [](float v) { return std::isfinite(v); });
        check(finite, (std::string("native ") + sampler + " on the power^5 grid is finite, rms").c_str(), rms(out));
    }
    auto heun5    = std::make_shared<MM3PluginRun>(*pow5);
    heun5->solver = &heun;
    heun5->active = true;
    const auto heun_tied = run(plugin_hooks(heun5, 42), "euler", 100, noise);
    check(std::all_of(heun_tied.begin(), heun_tied.end(), [](float v) { return std::isfinite(v); }),
          "heun on the power^5 grid is finite, rms", rms(heun_tied));

    // Heun's model_fn must really re-evaluate: closer to a 512-step Euler reference than Euler.
    const auto reference = run({}, "euler", 512, noise);
    const double heun_error = rms_diff(run(hooks(&heun), "euler", 8, noise), reference);
    const double euler_error = rms_diff(run(hooks(&euler), "euler", 8, noise), reference);
    check(heun_error < euler_error, "heun error / euler error at 8 steps, vs 512-step euler", heun_error / euler_error);

    // State restarts per call: window B after A is bit-identical to B alone.
    const auto noise_b = make_noise(8);
    const FlowHooks shared = hooks(&dpm2m);
    run(shared, "euler", 16, noise);
    const auto after = run(shared, "euler", 16, noise_b), alone = run(hooks(&dpm2m), "euler", 16, noise_b);
    check(after == alone, "dpm2m window B after A vs B alone, max diff", max_diff(after, alone));

    // Held rows: the model sees them pinned to (1 - t) ref + t noise, and they come back equal.
    std::vector<float> held(6 * 128);
    for (size_t i = 0; i < held.size(); i++) held[i] = std::sin(0.1f * (float) i);
    const int redo = 2, locked = 4;
    double pinned = 0;
    const FlowField watch = [&](const float * x, float t, float * v) {
        for (size_t i = 0; i < (size_t) locked * 128; i++) {
            pinned = std::max(pinned, std::fabs((double) x[i] - ((1 - t) * held[i] + t * noise[i])));
        }
        synthetic(x, t, v, (frames + 1) * 128);
    };
    for (LuaPlugin * solver : { &heun, &loop }) {
        pinned = 0;
        const auto out = run(hooks(solver), "euler", 8, noise, held, redo, watch);
        const bool equal = std::equal(held.begin(), held.begin() + locked * 128, out.begin());
        check(equal && pinned < 1e-6, (solver->name + ": held rows equal the reference, pin error").c_str(), pinned);
    }

    // A full-loop solver runs and stays finite.
    const auto looped = run(hooks(&loop), "euler", 8, noise);
    check(std::all_of(looped.begin(), looped.end(), [](float v) { return std::isfinite(v); }) &&
              rms_diff(looped, reference) < 2 * rms(reference),
          "full-loop solver finite, error / reference rms", rms_diff(looped, reference) / rms(reference));

    // A non-std exception from inside Lua (heun's model_fn, every full-loop evaluation) is latched
    // and rethrown after the call, and no evaluation runs after it.
    for (LuaPlugin * solver : { &heun, &loop }) {
        int calls = 0, after_stop = 0;
        const FlowField stop = [&](const float * x, float t, float * v) {
            if (++calls == 2) throw Stop{};
            if (calls > 2) after_stop++;
            synthetic(x, t, v, (frames + 1) * 128);
        };
        bool caught = false;
        try {
            run(hooks(solver), "euler", 8, noise, {}, 0, stop);
        } catch (const Stop &) {
            caught = true;
        }
        check(caught && after_stop == 0, (solver->name + ": cancel latched across Lua and rethrown, calls after").c_str(),
              after_stop);
    }

    printf("FLASH PLUGINS TEST: %s (%d failing)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
