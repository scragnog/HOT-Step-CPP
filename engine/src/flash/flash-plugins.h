#pragma once
// flash/flash-plugins.h: the Lua solver and scheduler plugins on the ACE Music Flash DiT.
//
// HOT-Step file. The plugins are minimax/mm3-plugins.h's and the loop is
// heartmula/codec-plugins.h's, minus every conversion: Flash's (x0, eps) state is
// x_t = (1 - t) x0 + t eps in disguise, t runs 1 -> 0, the velocity has ACE's sign
// (one native Euler step is x_t -= v (t - t')) and the latents are time-major
// [frames][128]. So the plugins see the state exactly as on ACE, and the last step
// x0 = x_t - t v stays the engine's.
//
// Each dit_generate call (a streaming window or a whole song) is a fresh loop from
// t = 1, so begin_window() resets solver state per call, and held rows are pinned
// inside the velocity callback. Nothing blends inside the step loop, which is why
// full-loop (owns_loop) solvers work here when MM3 and HeartCodec refuse them.
//
// Only hot-step-server includes this (it links LuaJIT); dit-generate.h sees plain
// std::function hooks, and empty hooks run the native solver untouched.

#include "flash/dit-generate.h"
#include "minimax/mm3-plugins.h"

#include <algorithm>
#include <exception>
#include <memory>
#include <stdexcept>

namespace flash {

// One window's or song's solve through a solver plugin; `times` holds steps + 1 times ending at 0.
inline void plugins_solve(MM3PluginRun & run, const FlowVelocity & velocity, FlowState & x,
                          const std::vector<double> & times, int64_t seed) {
    const int steps = (int) times.size() - 1, n = (int) x.size();
    run.begin_window(n);
    run.solver_state.seeds = &seed;
    // Callbacks run inside Lua. Cancelled{} is not a std::exception and must not unwind through
    // lua_pcall, so anything thrown latches here, later evaluations are skipped, and it is
    // rethrown once Lua has returned.
    std::exception_ptr failed;
    auto evaluate = [&](const float * xt, float t, float * out) {
        if (failed) return;
        try {
            velocity(xt, t, out);
        } catch (...) {
            failed = std::current_exception();
        }
    };
    if (run.solver->owns_loop) {
        std::vector<float> schedule((size_t) steps);
        for (int i = 0; i < steps; i++) schedule[(size_t) i] = (float) times[(size_t) i];
        LoopModelFn  model   = [&](const float * xt, float t) { evaluate(xt, t, run.tm_v.data()); };
        LoopOnStepFn on_step = [&](int, float, float) { return (bool) failed; };
        const bool ok = lua_call_solver_loop(*run.solver, x.data(), run.tm_v.data(), schedule.data(), steps, n, 1,
                                             n / 128, 128, model, on_step, run.sel.params, run.lua_ctx, seed);
        if (failed) std::rethrow_exception(failed);
        if (!ok) throw std::runtime_error("Flash solver plugin '" + run.solver->name + "' failed");
        return;
    }
    SolverModelFn model_fn;
    if (run.solver->needs_model) {
        model_fn = [&](const float * xt, float t) { evaluate(xt, t, run.tm_v.data()); };
    }
    for (int i = 0; i < steps; i++) {
        const float t = (float) times[(size_t) i], next = (float) times[(size_t) i + 1];
        velocity(x.data(), times[(size_t) i], run.tm_v.data());  // outside Lua: throws straight through
        if (i < steps - 1) {
            // A multi-eval solver's model_fn overwrites tm_v, so it reads a snapshot (mm3-plugins.h).
            const float * vt = run.tm_v.data();
            if (run.solver->needs_model) {
                run.tm_vpre = run.tm_v;
                vt          = run.tm_vpre.data();
            }
            run.solver_state.step_index = i;
            lua_call_solver_step(*run.solver, x.data(), vt, t, next, n, run.solver_state, model_fn, run.tm_v.data(),
                                 run.sel.params, run.lua_ctx);
            if (failed) std::rethrow_exception(failed);
        } else {
            for (int j = 0; j < n; j++) x[(size_t) j] -= t * run.tm_v[(size_t) j];  // x0 = x_t - t v
        }
    }
}

// A scheduler plugin's grid: its `steps` times, clamped to [0, 1], then 0. Times that do not fall
// below the previous one are dropped: a repeated time (power at exponent 5 clamps its tail to
// 1e-6) is a zero-length interval, and native AB3's extrapolation divides by the gap between
// times. Empty (the native grid) when the plugin wrote nothing usable.
inline std::vector<double> plugins_grid(MM3PluginRun & run, int steps) {
    std::vector<float> t((size_t) steps, 0.0f);
    lua_call_scheduler(*run.scheduler, t.data(), steps, run.sel.shift, run.sel.params, run.lua_ctx);
    std::vector<double> times;
    for (int i = 0; i <= steps; i++) {
        const float v = i < steps ? t[(size_t) i] : 0.0f;
        const double time = v == v ? std::min(1.0f, std::max(0.0f, v)) : 0.0f;  // third-party Lua: clamp
        if (times.empty() || time < times.back()) times.push_back(time);
    }
    if (!(times[0] > 0)) {
        fprintf(stderr, "[Flash-Plugins] WARNING: scheduler '%s' wrote no usable times, using the native grid\n",
                run.scheduler->name.c_str());
        return {};
    }
    if ((int) times.size() < steps + 1) {
        fprintf(stderr, "[Flash-Plugins] scheduler '%s' repeated or reversed %d of %d times; running %d steps\n",
                run.scheduler->name.c_str(), steps + 1 - (int) times.size(), steps, (int) times.size() - 1);
    }
    return times;
}

// The hooks for resolved plugins; empty when nothing resolved.
inline FlowHooks plugin_hooks(const std::shared_ptr<MM3PluginRun> & run, uint64_t seed) {
    FlowHooks hooks;
    if (run->scheduler) {
        hooks.grid = [run](int steps) { return plugins_grid(*run, steps); };
    }
    if (run->solver) {
        hooks.nfe   = std::max(1, run->solver->nfe);
        hooks.solve = [run, seed](const FlowVelocity & velocity, FlowState & x, const std::vector<double> & times) {
            plugins_solve(*run, velocity, x, times, (int64_t) seed);
        };
    }
    return hooks;
}

// The model context Flash plugins read.
inline LuaModelContext plugins_context() {
    LuaModelContext c;
    c.native_sr       = 48000;
    c.latent_fps      = 25;
    c.latent_channels = 128;
    c.model_id        = "flash";
    // RMS of the oracle's clean latents: 0.4112 over window1 (768 frames), 0.4141 over the full
    // song (2389 frames), 0.41337 over both. ACE's 2.0 would have RMS servos inflate it fivefold.
    c.latent_rms      = 0.41337f;
    return c;
}

// Look a job's names up once. A named solver replaces the native `sampler`; a scheduler alone
// keeps the native sampler on its grid; an unknown name warns and falls back to native.
inline FlowHooks plugin_hooks(const MM3PluginSel & sel, const std::string & sampler, uint64_t seed) {
    auto run     = std::make_shared<MM3PluginRun>();
    run->sel     = sel;
    run->lua_ctx = plugins_context();
    auto & reg   = PluginRegistry::instance();
    if (!sel.solver.empty() && !(run->solver = reg.solver_lookup(sel.solver.c_str()))) {
        fprintf(stderr, "[Flash-Plugins] WARNING: unknown solver '%s', using native %s\n", sel.solver.c_str(),
                sampler.c_str());
    }
    if (!sel.scheduler.empty() && !(run->scheduler = reg.scheduler_lookup(sel.scheduler.c_str()))) {
        fprintf(stderr, "[Flash-Plugins] WARNING: unknown scheduler '%s', using the native grid\n",
                sel.scheduler.c_str());
    }
    run->active = run->solver || run->scheduler;
    if (run->active) {
        fprintf(stderr, "[Flash-Plugins] solver=%s%s scheduler=%s shift=%.2f\n",
                run->solver ? run->solver->name.c_str() : sampler.c_str(),
                run->solver ? (" (replaces native " + sampler + ")").c_str() : " (native)",
                run->scheduler ? run->scheduler->name.c_str() : "(native)", (double) sel.shift);
    }
    return plugin_hooks(run, seed);
}

}  // namespace flash
