#pragma once
// Ported from ACE Music v1 Flash (github.com/ACE-Music/ACE-Music-V1-Flash), src/cpp/src/dit-generate.h
// at dd00bae, Apache License 2.0 (the upstream code derives from acestep.cpp, MIT). HOT-Step
// changes: engine include paths and the flash namespace. The midpoint solver and the
// evaluation count come from the same file and solver.py at 6a0c54c.
// dit-generate.h: seeded noise, the flow solver and one DiT generation
//
// Reference: acemusic/backend/pytorch/dit_noise.py (noise), dit_sampling.py (solver)
// and dit.py (AceMusicFlashDiT.generate). The solver keeps the state as the pair (x0, eps)
// whose model input is (1 - t) * x0 + t * eps, in float32, with times in double.

#include "../guidance/apg-core.h"
#include "dit.h"
#include "flash-contract.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace flash {

// PyTorch's float32 erfinv (aten/src/ATen/native/Math.h, calc_erfinv): a rational
// approximation refined by two Newton steps.
static float dit_erfinv(float y) {
    static const float a[4] = { 0.886226899f, -1.645349621f, 0.914624893f, -0.140543331f };
    static const float b[4] = { -2.118377725f, 1.442710462f, -0.329097515f, 0.012229801f };
    static const float c[4] = { -1.970840454f, -1.624906493f, 3.429567803f, 1.641345311f };
    static const float d[2] = { 3.543889200f, 1.637067800f };
    const float        size = std::fabs(y);
    float              x, z, num, dem;
    if (size <= 0.7f) {
        z   = y * y;
        num = (((a[3] * z + a[2]) * z + a[1]) * z + a[0]);
        dem = ((((b[3] * z + b[2]) * z + b[1]) * z + b[0]) * z + 1.0f);
        x   = y * num / dem;
    } else {
        z   = std::sqrt(-std::log((1.0f - size) / 2.0f));
        num = ((c[3] * z + c[2]) * z + c[1]) * z + c[0];
        dem = (d[1] * z + d[0]) * z + 1.0f;
        x   = std::copysign(num, y) / dem;
    }
    const float slope = 2.0f / (float) std::sqrt(std::acos(-1.0));
    x                 = x - (std::erf(x) - y) / (slope * std::exp(-x * x));
    x                 = x - (std::erf(x) - y) / (slope * std::exp(-x * x));
    return x;
}

// MLX's float32 normal noise for a seed: Threefry2x32-20 on a split counter, then the
// uniform-to-normal transform. Returns [frames, 128].
static std::vector<float> dit_seeded_noise(int frames, uint64_t seed) {
    const uint32_t   half   = (uint32_t) frames * 128 / 2;
    const uint32_t   key_hi = (uint32_t) (seed >> 32), key_lo = (uint32_t) seed;
    const uint32_t   keys[3]         = { key_hi, key_lo, key_hi ^ key_lo ^ 0x1bd11bdaU };
    static const int rotations[2][4] = {
        { 13, 15, 26, 6  },
        { 17, 29, 16, 24 }
    };
    const float        upper    = std::nextafter(1.0f, 0.0f);
    const float        root_two = (float) std::sqrt(2.0);
    std::vector<float> noise((size_t) half * 2);
    for (uint32_t i = 0; i < half; i++) {
        uint32_t pair[2] = { i + key_hi, half + i + key_lo };
        for (int block = 0; block < 5; block++) {
            for (int shift : rotations[block % 2]) {
                pair[0] += pair[1];
                pair[1] = pair[0] ^ ((pair[1] << shift) | (pair[1] >> (32 - shift)));
            }
            pair[0] += keys[(block + 1) % 3];
            pair[1] += keys[(block + 2) % 3] + (uint32_t) block + 1;
        }
        for (int side = 0; side < 2; side++) {
            float uniform                   = (float) pair[side] * 0x1p-32f;
            uniform                         = std::fmin(uniform, upper);
            uniform                         = uniform * 2.0f - upper;
            noise[(size_t) side * half + i] = dit_erfinv(uniform) * root_two;
        }
    }
    return noise;
}

// torch.linspace(1, 0, steps + 1) in float32, then the time shift.
static std::vector<double> flow_times(int steps, float shift) {
    std::vector<double> times(steps + 1);
    const float         step = (0.0f - 1.0f) / (float) steps;
    for (int i = 0; i <= steps; i++) {
        const float u = i < (steps + 1) / 2 ? 1.0f + step * (float) i : 0.0f - step * (float) (steps - i);
        times[i]      = (double) (shift * u / (1.0f + (shift - 1.0f) * u));
    }
    return times;
}

// Weights of the polynomial extrapolation of the velocity over [end, start]; nodes newest first.
static std::vector<double> flow_ab_weights(const std::vector<double> & nodes, double start, double end) {
    const double        middle = (start + end) / 2, half = (start - end) / 2;
    const double        points[2] = { middle - half / std::sqrt(3.0), middle + half / std::sqrt(3.0) };
    std::vector<double> weights(nodes.size());
    for (size_t index = 0; index < nodes.size(); index++) {
        double sum = 0;
        for (double x : points) {
            double value = 1.0;
            for (size_t other = 0; other < nodes.size(); other++) {
                if (other != index) {
                    value *= (x - nodes[other]) / (nodes[index] - nodes[other]);
                }
            }
            sum += value;
        }
        weights[index] = sum / 2;
    }
    return weights;
}

// The caption and lyric encodings of one song, as inference builds them: the plan's caption
// condition and the language and lyric text, through the DiT's two causal text towers.
static void dit_encode_condition(Dit * m, const FlashTokenizer & tokenizer, const Plan & plan,
                                 const std::string & lyrics, std::vector<float> * prompt, std::vector<float> * lyric) {
    const auto caption = flash_tokenizer_encode(&tokenizer, caption_condition(plan));
    const auto text    = flash_tokenizer_encode(&tokenizer, "# Languages\n" + dit_language(plan, lyrics) +
                                                                "\n\n# Lyric\n" + lyrics + "<|endoftext|>\n");
    *prompt = dit_encode_text(m, m->prompt, m->prompt_embed, caption.data(), (int) std::min<size_t>(caption.size(), 512));
    *lyric  = dit_encode_text(m, m->lyric, m->lyric_embed, text.data(), (int) std::min<size_t>(text.size(), 2048));
}

typedef std::vector<float>                                                                 FlowState;
typedef std::function<FlowState(const FlowState & x0, const FlowState & eps, double time)> FlowPredict;

// DiT forward passes for a solver over `steps` intervals (acemusic/solver.py evaluations):
// midpoint makes two per interval, AB3 one plus one for its midpoint start, Euler one.
static int flow_evaluations(const std::string & sampler, int steps) {
    return sampler == "midpoint" ? 2 * steps : steps + (sampler == "ab3" ? 1 : 0);
}

// Upstream's step count for a solver when none is asked for (solver.py default_steps).
static int flow_default_steps(const std::string & sampler) {
    return sampler == "ab3" ? 15 : 16;
}

// Integrate from t = 1 to t = 0 with exactly `forwards` calls of `predict`, over `grid`
// (steps + 1 times ending at 0) when one is given. "euler" takes
// one per interval; "ab3" starts with a midpoint step, then AB2, then variable-step AB3;
// "midpoint" takes an explicit midpoint step in every interval (upstream src/cpp at 6a0c54c).
static FlowState flow_sample(const std::string & sampler,
                             const FlowPredict & predict,
                             const FlowState &   noise,
                             int                 forwards,
                             float               shift,
                             const std::vector<double> * grid = nullptr) {  // a scheduler plugin's times
    const bool                                ab3      = sampler == "ab3";
    const bool                                midpoint = sampler == "midpoint";
    const std::vector<double> times =
        grid ? *grid : flow_times(midpoint ? forwards / 2 : ab3 ? forwards - 1 : forwards, shift);
    const size_t                              n     = noise.size();
    FlowState                                 x0(n, 0.0f), eps = noise, state(n), increment(n);
    std::vector<std::pair<double, FlowState>> history;
    for (size_t index = 0; index + 1 < times.size(); index++) {
        const double time = times[index], step = time - times[index + 1];
        const float  keep = (float) (1 - time), mix = (float) time;
        for (size_t i = 0; i < n; i++) {
            state[i] = keep * x0[i] + mix * eps[i];
        }
        FlowState velocity = predict(x0, eps, time);
        if (!ab3 && !midpoint) {
            increment = velocity;
        } else if (midpoint || index == 0) {
            // The midpoint pair evaluates to state - (step / 2) * velocity.
            FlowState a(n), b(n);
            for (size_t i = 0; i < n; i++) {
                a[i] = state[i] - mix * velocity[i];
                b[i] = state[i] + keep * velocity[i];
            }
            increment = predict(a, b, time - step / 2);
            if (ab3) {
                history.insert(history.begin(), { time, velocity });
            }
        } else {
            history.insert(history.begin(), { time, velocity });
            if (history.size() > 3) {
                history.pop_back();
            }
            std::vector<double> nodes;
            for (auto & entry : history) {
                nodes.push_back(entry.first);
            }
            const std::vector<double> weights = flow_ab_weights(nodes, time, time - step);
            std::fill(increment.begin(), increment.end(), 0.0f);
            for (size_t j = 0; j < weights.size(); j++) {
                const float weight = (float) weights[j];
                for (size_t i = 0; i < n; i++) {
                    increment[i] += weight * history[j].second[i];
                }
            }
        }
        for (size_t i = 0; i < n; i++) {
            x0[i]  = state[i] - mix * increment[i];
            eps[i] = state[i] + keep * increment[i];
        }
    }
    return x0;
}

// The velocity at x_t, the plain flow state (1 - t) x0 + t eps that ACE's solver plugins step:
// writes x.size() floats to `velocity`. May throw (Cancelled).
typedef std::function<void(const float * x, double time, float * velocity)> FlowVelocity;

// Sampler plugin hooks, built by flash-plugins.h (which only hot-step-server includes, as only it
// links LuaJIT). Both empty runs the native solver untouched.
struct FlowHooks {
    // steps + 1 times ending at 0 from a scheduler plugin; empty falls back to flow_times.
    std::function<std::vector<double>(int steps)> grid;
    // A solver plugin: integrates `x` in place from times[0] to 0, the last step included.
    std::function<void(const FlowVelocity & velocity, FlowState & x, const std::vector<double> & times)> solve;
    int nfe = 1;  // DiT forwards per step of `solve`, for progress
};

struct DitRequest {
    std::vector<int32_t> music_tokens;   // one token per frame
    std::vector<float>   prompt, lyric;  // encoder outputs
    std::vector<float>   reference;      // [rows, 128]: latents of the frames already generated
    std::vector<float>   noise;          // [frames, 128], or empty to draw it from the seed
    uint64_t             seed;
    int                  redo, steps;    // steps counts solver intervals
    std::string          sampler;        // "ab3", "midpoint", or anything else for Euler
    bool                 full_context;   // denoise a whole song instead of one streaming window
    std::function<void()> check_cancel;  // optional: runs before every DiT forward and may throw
    FlowHooks            plugins;        // optional sampler plugins
    // Above 1, every evaluation runs again on the null embeddings and APG combines the two.
    float                cfg_scale = 1.0f;
    std::vector<float>   null_prompt, null_lyric;  // one row each (dit_load_null_embeds)
};

// The DiT's raw velocity for a whole model input (frames plus the condition's padding rows).
typedef std::function<void(const float * input, float time, float * velocity)> FlowField;

// Guidance as upstream's MLX backend runs it (`_apg` and `velocity` in backend/mlx/dit.py): APG with
// the DiT config's momentum -0.75, eta 0 and norm threshold 2.5, over the song's own `frames` rows.
// `plain` is the field without the caption and lyrics. Build one per window: momentum starts at zero.
//
// Upstream does not update the momentum on midpoint evaluations, but a Lua solver does not say which
// those are, so the rule is the time: only the last evaluation at a time on `grid` updates it, once
// the solver has moved to another time. That is upstream's rule for the native solvers, whose midpoints
// fall between grid times. It also gives a Heun or RK4 end stage and the next step's start, both at the
// same grid time, the same momentum. A solver that leaves the grid keeps the last momentum it had there.
static FlowField dit_guided(float scale, int frames, const std::vector<double> & grid, FlowField field,
                            FlowField plain) {
    struct State {
        APGMomentumBuffer  momentum, latest;  // latest: after the evaluation at `time`
        float              time    = 0;
        bool               waiting = false;   // latest is not in momentum yet
        APGWorkspace       work;
        std::vector<float> uncond;
    };
    auto                     s = std::make_shared<State>();
    const std::vector<float> steps(grid.begin(), grid.end());
    s->work.resize(frames * 128);
    return [=](const float * input, float time, float * velocity) {
        s->uncond.resize((size_t) (frames + 1) * 128);  // room for the padding row of an odd whole song
        field(input, time, velocity);
        plain(input, time, s->uncond.data());
        if (s->waiting && time != s->time) {
            s->momentum = s->latest;
            s->waiting  = false;
        }
        APGMomentumBuffer updated = s->momentum;
        apg_forward(velocity, s->uncond.data(), scale, updated, velocity, 128, frames, 2.5f, s->work);
        if (std::find(steps.begin(), steps.end(), time) != steps.end()) {
            s->latest  = std::move(updated);
            s->time    = time;
            s->waiting = true;
        }
    };
}

// The solve of dit_generate on a velocity field, so it can be tested without a model. `noise` is
// [frames, 128]; `tail` is the frame condition's padding rows, copied into every model input.
// `plain` is the field on the null embeddings, only called when r.cfg_scale is above 1.
static std::vector<float> dit_solve(const DitRequest & r, int frames, const std::vector<float> & noise,
                                    const std::vector<float> & tail, float shift, const FlowField & conditional,
                                    const FlowField & plain = nullptr) {
    const int reference = (int) (r.reference.size() / 128), locked = reference - r.redo;
    FlowState initial = noise;
    initial.insert(initial.end(), tail.begin(), tail.end());

    std::vector<double> grid;
    if (r.plugins.grid) {
        grid = r.plugins.grid(r.steps);
    }
    if (grid.empty()) {
        grid = flow_times(r.steps, shift);
    }
    FlowField field = conditional;
    if (r.cfg_scale > 1) {
        field = dit_guided(r.cfg_scale, frames, grid, conditional, [&](const float * input, float time, float * out) {
            if (r.check_cancel) {
                r.check_cancel();  // the second pass counts in the progress and can be cancelled too
            }
            plain(input, time, out);
        });
    }

    FlowState   value(initial.size());
    FlowPredict predict = [&](const FlowState & x0, const FlowState & eps, double time) {
        if (r.check_cancel) {
            r.check_cancel();
        }
        const float keep = (float) (1 - time), mix = (float) time;
        for (size_t i = 0; i < value.size(); i++) {
            const bool held = i < (size_t) locked * 128;
            value[i]        = keep * (held ? r.reference[i] : x0[i]) + mix * (held ? noise[i] : eps[i]);
        }
        std::copy(tail.begin(), tail.end(), value.begin() + (size_t) frames * 128);
        FlowState velocity(value.size());
        field(value.data(), (float) time, velocity.data());
        return velocity;
    };

    FlowState result;
    if (!r.plugins.solve) {
        const std::string solver = r.sampler == "ab3" || r.sampler == "midpoint" ? r.sampler : "euler";
        result = flow_sample(solver, predict, initial, flow_evaluations(solver, r.steps), shift, &grid);
    } else {
        // Held rows are pinned to their noised reference and the tail restored in every input.
        FlowVelocity velocity = [&](const float * x, double time, float * out) {
            if (r.check_cancel) {
                r.check_cancel();
            }
            const float keep = (float) (1 - time), mix = (float) time;
            for (size_t i = 0; i < (size_t) locked * 128; i++) {
                value[i] = keep * r.reference[i] + mix * noise[i];
            }
            std::copy(x + (size_t) locked * 128, x + (size_t) frames * 128, value.begin() + (size_t) locked * 128);
            std::copy(tail.begin(), tail.end(), value.begin() + (size_t) frames * 128);
            field(value.data(), (float) time, out);
        };
        // The native start: (1 - t0) * 0 + t0 * noise.
        const float start = (float) grid[0];
        result.resize(initial.size());
        for (size_t i = 0; i < initial.size(); i++) {
            result[i] = start * initial[i];
        }
        r.plugins.solve(velocity, result, grid);
    }
    result.resize((size_t) frames * 128);
    std::copy_n(r.reference.begin(), (size_t) locked * 128, result.begin());
    // The redone frames fade from the previous window's latents into the new ones.
    for (int row = 0; row < r.redo; row++) {
        const float blend = r.redo > 1 ? (float) row / (float) (r.redo - 1) : 0.0f;
        for (int i = 0; i < 128; i++) {
            const size_t at = (size_t) (locked + row) * 128 + i;
            result[at]      = r.reference[at] + blend * (result[at] - r.reference[at]);
        }
    }
    return result;
}

// The DiT's learned "no caption" and "no lyrics" rows, from flash-dit-null-embeds.gguf
// (tools/convert-flash-dit.py --null-embeds). The DiT GGUFs do not hold them.
static void dit_load_null_embeds(const std::string & path, std::vector<float> * prompt, std::vector<float> * lyric) {
    GGUFModel file;
    if (!gf_load(&file, path.c_str())) {
        throw std::runtime_error("Could not read the Flash guidance embeddings: " + path);
    }
    const auto read = [&](const char * name) {
        const ggml_tensor * t    = ggml_get_tensor(file.meta, name);
        const float *       data = t && t->type == GGML_TYPE_F32 ? (const float *) gf_get_data(file, name) : nullptr;
        return data ? std::vector<float>(data, data + ggml_nelements(t)) : std::vector<float>();
    };
    *prompt = read("prompt_null_emb");
    *lyric  = read("lyrics_null_emb");
    gf_close(&file);
}

// Denoise one music-token sequence: [frames, 128].
static std::vector<float> dit_generate(Dit * m, const DitRequest & r) {
    const int frames = (int) r.music_tokens.size(), window = 768;
    // The full-song recipe repeats the final token and adds one silence row for odd lengths.
    const int padded = frames + (r.full_context ? frames % 2 : 0);

    DitCondition c;
    c.prompt = r.prompt;
    c.lyric  = r.lyric;
    dit_frame_condition(&c, m, r.music_tokens.data(), frames, padded);

    // The null rows repeat to the caption's and lyrics' lengths, so both passes share one graph.
    DitCondition blank;
    if (r.cfg_scale > 1) {
        if ((int) r.null_prompt.size() != m->prompt.hidden || (int) r.null_lyric.size() != m->lyric.hidden) {
            throw std::runtime_error("The Flash guidance embeddings do not fit this DiT");
        }
        blank = c;
        for (size_t i = 0; i < blank.prompt.size(); i++) {
            blank.prompt[i] = r.null_prompt[i % r.null_prompt.size()];
        }
        for (size_t i = 0; i < blank.lyric.size(); i++) {
            blank.lyric[i] = r.null_lyric[i % r.null_lyric.size()];
        }
    }

    std::vector<float> noise = r.noise;
    if (noise.empty()) {
        noise = dit_seeded_noise(r.full_context ? frames : window, r.seed);
    }
    noise.resize((size_t) frames * 128);
    const std::vector<float> tail(c.source.begin() + (size_t) frames * 128, c.source.end());
    const auto on = [m](const DitCondition & condition) {
        return [m, &condition](const float * input, float time, float * velocity) {
            dit_velocity(m, condition, input, time, velocity);
        };
    };
    return dit_solve(r, frames, noise, tail, m->shift, on(c), on(blank));
}

}  // namespace flash
