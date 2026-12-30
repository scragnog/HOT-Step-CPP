#pragma once

#include "flash-align.h"
#include "flash-contract.h"
#include "audio-decoder.h"
#include "dit-generate.h"
#include "flash-stream.h"
#include "lm.h"
#include "sampler.h"

#include "../train/gpu-mem.h"
#include "audio-io.h"
#include "prompt.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <functional>
#include <future>
#include <memory>
#include <stdexcept>
#include <unordered_set>

namespace flash {

// One LM stage's sampling. The Request defaults are upstream's evaluated recipe (acemusic/options.py).
struct StageSampling {
    double temperature, top_p, penalty;  // penalty applies over the last `window` tokens; window 0 turns it off
    int top_k, window;
};

struct Request {
    std::string caption, lyrics, score;
    std::string keyscale, timesignature, language, plan_caption;
    std::vector<std::string> plan_triggers;
    double bpm = 0, duration = 0;
    bool plan_caption_prompt = false;
    int depth = 2;
    uint64_t seed = 0;
    bool stream = false;  // render 768-frame windows while the LM writes the music
    bool compose_only = false;  // stop after the music tokens: no DiT, no decoder, no WAV
    bool score_only = false;  // stop after the plan and score: no music tokens, no DiT, no WAV
    bool loop_guard = true;  // guarded_music's phrase-loop rule and its ten-second hold
    bool get_lrc = false;  // time the lyric lines from the music stage's attention (flash-align.h)
    float score_guidance = 1.0f;  // how hard the music is pushed towards its score; 1 is off, above 1 loads a second LM
    float score_guidance_min_p = 0.0f;  // lm-cfg-extras.h's plausibility mask for it; 0 is off
    std::string lm, dit, decoder;  // model file names; empty takes the installed default (flash-server.h)
    StageSampling plan_sampling{1.0, 0.9, 1.0, 30, 0};
    StageSampling abc_sampling{0.7, 0.9, 1.005, 30, 100};
    StageSampling music_sampling{1.0, 0.95, 1.2, 100, 50};
    bool abc = true;  // write an ABC score between the plan and the music
    std::string sampler = "midpoint";  // DiT solver: ab3, midpoint or euler
    int steps = flow_default_steps(sampler);  // flow_evaluations() gives the DiT passes
    int redo = 16;  // streaming: frames of the previous window denoised again (12, 16 or 32)
    float cfg_scale = 1.0f;  // DiT guidance towards the caption and lyrics; 1 is off, above 1 doubles the DiT passes
    std::string null_embeds;  // path of flash-dit-null-embeds.gguf, which cfg_scale above 1 needs
    std::string lora;  // LM adapter from ace-train flash-lm-train; empty runs the base LM untouched
    float lora_scale = 1.0f;  // master dial: times the adapter's own alpha / rank
    FlashAdapterScales lora_dials;  // LM group and third dials; its master is unused (lora_scale is the master)
    float lora_plan_scale = 1.0f;  // times the master for the plan and score stages: 0 writes them with the base LM
    // Plan adapter: writes the plan and score at plan_lora_scale alone (lora_plan_scale is then unused);
    // `lora` writes the music. Empty keeps the single-adapter path above.
    std::string plan_lora;
    float plan_lora_scale = 1.0f;
    std::string dit_lora;  // DiT adapter from ace-train flash-dit-train; empty runs the base DiT untouched
    float dit_lora_scale = 1.0f;
    FlashAdapterScales dit_lora_dials;  // DiT group and third dials; master unused, as above

    FlashAdapterScales lm_scales(float stage = 1.0f) const {
        FlashAdapterScales s = lora_dials;
        s.master = lora_scale * stage;
        return s;
    }
    FlashAdapterScales dit_scales() const {
        FlashAdapterScales s = dit_lora_dials;
        s.master = dit_lora_scale;
        return s;
    }
    FlowHooks plugins;  // sampler plugins (flash-plugins.h); empty runs `sampler` on the native grid
    // Music tokens to render as they are, 0..32767 at 25 per second (a YuE2 song's codes fit). The LM never
    // loads: the DiT reads given_plan(). Empty composes as usual.
    std::vector<int32_t> music;
    // With score_only: the songs to write, each a copy of this request with its own caption, lyrics and seed.
    std::vector<Request> cases;
};

// DiT forwards for the progress bar: a solver plugin's declared count per step, else the native one,
// twice over with guidance.
static int dit_evaluations(const Request & req) {
    const int solver = req.plugins.solve ? req.steps * std::max(1, req.plugins.nfe) : flow_evaluations(req.sampler, req.steps);
    return solver * (req.cfg_scale > 1 ? 2 : 1);
}

struct Result {
    Plan plan;
    std::string score, wav;
    // How the music stage ended: the stop token it sampled (<|im_end|>, <|endoftext|>),
    // "length" at the requested duration, or "context" where the LM's context ran out.
    std::string music_end;
    std::vector<std::string> warnings;  // one line per guarded_music recovery, and one if it stops judging loops
    std::vector<int32_t> music;  // the music tokens that rendered it, 0..32767 at 25 per second
    std::string lrc;  // with get_lrc: the timed lyric, empty when there is none
    std::vector<Result> cases;  // one per Request::cases, in their order
    std::string error;  // in a case: why it has no plan or score
};

enum class Stage { Plan, Score, Music, Dit, Decode };
using Progress = std::function<void(Stage, int, int)>;
using Chunk = std::function<void(const std::vector<float> &)>;  // interleaved stereo, 48 kHz

struct Cancelled {};

class SongPipeline {
public:
    SongPipeline(const FlashTokenizer & tokenizer, const std::atomic<bool> & cancel, Progress progress)
        : tokenizer(tokenizer), cancel(cancel), progress(std::move(progress)) {
        for (const auto & token : tokenizer.special) special.insert(token.second);
        for (int i = 0; i < 256; ++i) {
            int offset = 0;
            const int cp = utf8_codepoint(tokenizer.bpe.byte2str[i].c_str(), &offset);
            bytes.emplace(cp, (char) i);
        }
    }

    // Called as each of Result::warnings fires, before the render ends either way.
    std::function<void(const std::string &)> on_warning;
    // Debugging (ace-train flash-plan-sample): each plan attempt write_plan rejects, with the reason.
    std::function<void(int, const std::string &, const char *)> on_plan_reject;

    // With req.stream, `chunk` receives the final audio in order as each window is decoded, and
    // the WAV holds the same samples.
    Result render(const Request & req, const char * lm_path, const char * dit_path, const char * decoder_path,
                  const Chunk & chunk = nullptr) {
        Result result;
        if (!req.cases.empty()) {
            result.cases = write_cases(req, lm_path);
            return result;
        }
        if (req.compose_only || req.score_only) {
            result.music = compose(req, lm_path, result);
            return result;
        }
        if (req.stream) {
            stream(req, lm_path, dit_path, decoder_path, chunk, result);
            return result;
        }
        if (req.music.empty()) {
            result.music = compose(req, lm_path, result);
        } else {
            result.music = req.music;
            result.plan = given_plan(req);
        }
        const auto & music = result.music;
        check_cancel();
        progress(Stage::Dit, 0, dit_evaluations(req));
        auto latent = denoise(req, result.plan, music, dit_path);
        check_cancel();
        progress(Stage::Decode, 0, (int) music.size());
        result.wav = decode(latent, (int) music.size(), decoder_path);
        check_cancel();
        return result;
    }

    // The plan for a request's own music tokens: what the request gives. The DiT reads a missing bpm,
    // metre or key as N/A, the way it reads one the LM left out. A song can end before its planned
    // duration, which the DiT also reads, so a given one stands; without it, the tokens' length.
    static Plan given_plan(const Request & req) {
        Plan plan;
        plan.caption = req.plan_caption.empty() ? trim(strip_bom(req.caption)) : req.plan_caption;
        plan.bpm = req.bpm ? duration_text(req.bpm) : "";
        plan.key = req.keyscale;
        plan.metre = req.timesignature;
        plan.language = req.language;
        plan.duration = req.duration ? req.duration : (double) req.music.size() / token_rate;
        return plan;
    }

    // The plan stage's sampling: any text, no music tokens, ending at </think>.
    FlashRecipe plan_recipe(const StageSampling & s) const {
        return FlashRecipe{s.top_k, s.window, s.temperature, s.top_p, s.penalty, -1, -1,
                           token_id("<|00000|>"), token_id("<|32767|>"),
                           {token_id("<|endoftext|>"), token_id("<|im_end|>"), token_id("</think>")}};
    }

    // The plan, from <think> through </think>, in up to five attempts. `given` maps plan fields to
    // the text they must read.
    //
    // compose_rule (generation; `given` holds at most the duration): the rule compose() has always
    // had, kept as it was so renders do not change. The parsed duration is compared, a wrong or
    // missing one is cut at the first of duration, keyscale, language, timesignature the plan has,
    // and the model continues once.
    //
    // Otherwise (given metadata in generation or flash-prepare --plan-lm), upstream's (acemusic/lm/stages.py): bpm is written before
    // the model starts; on each closed plan given_plan_prefix finds, from the raw lines, the first
    // given field that is missing or written otherwise, cuts there, writes it as given, and the
    // model goes on, until every given field reads as given. Only then is the plan parsed.
    std::string write_plan(FlashLM & lm, const std::string & chat, const FlashRecipe & planner,
                           const std::map<std::string, std::string> & given, uint64_t seed,
                           std::map<std::string, PlanField> & fields, Plan & parsed, bool compose_rule) {
        const auto bpm = given.find("bpm");
        const auto duration = given.find("duration");
        const std::string desired = duration == given.end() ? std::string{} : duration->second;
        for (int attempt = 0; attempt < 5; ++attempt) {
            const uint64_t s = seed + attempt * uint64_t(1000003);
            std::string plan = compose_rule || bpm == given.end() ? "" : "<think>\nbpm: " + bpm->second + "\n";
            sample(lm, chat + plan, planner, Stage::Plan, &plan, "</think>", plan_limit, s);
            fields.clear();
            const auto reject = [&](const char * why) {
                if (on_plan_reject) on_plan_reject(attempt, plan, why);
            };
            if (compose_rule) {
                if (!plan_fields(plan, fields)) { reject("no plan fields"); continue; }
                if (!desired.empty() && metadata_value(fields, "duration") != desired) {
                    size_t cut = plan.find("</think>");
                    for (const char * field : {"duration", "keyscale", "language", "timesignature"}) {
                        const auto found = fields.find(field);
                        if (found == fields.end()) continue;
                        cut = plan.rfind('\n', found->second.offset) + 1;
                        break;
                    }
                    plan = plan.substr(0, cut);
                    if (plan.empty() || plan.back() != '\n') plan += '\n';
                    plan += "duration: " + desired + "\n";
                    sample(lm, chat + plan, planner, Stage::Plan, &plan, "</think>", plan_limit, s);
                    fields.clear();
                    if (!plan_fields(plan, fields)) { reject("no plan fields after the duration"); continue; }
                }
            } else {
                // Each round settles a later field in order, so a plan still being cut after every
                // given field has had its turn is undoing an earlier one: the attempt fails.
                bool settled = false;
                for (size_t round = 0; round <= given.size() && plan.find("</think>") != std::string::npos; ++round) {
                    bool final_field = false;
                    std::string forced = given_plan_prefix(plan, given, &final_field);
                    if (forced.empty()) {
                        settled = true;
                        break;
                    }
                    plan = std::move(forced);
                    if (final_field) {
                        // All plan fields precede the close. Resampling here can write a second metre.
                        plan += "</think>";
                    } else {
                        sample(lm, chat + plan, planner, Stage::Plan, &plan, "</think>", plan_limit, s);
                    }
                }
                if (!settled) { reject(plan.find("</think>") == std::string::npos ? "no </think>" : "given fields never settled"); continue; }
                if (!plan_fields(plan, fields)) { reject("no plan fields"); continue; }
            }
            if (!text_has_invalid_utf8(plan) && parse_plan(fields, parsed)) return plan;
            reject(text_has_invalid_utf8(plan) ? "invalid UTF-8" : "parse_plan: no readable duration");
        }
        throw std::runtime_error("Flash could not write a complete plan in five attempts");
    }

private:
    using LmPtr = std::unique_ptr<FlashLM, void (*)(FlashLM *)>;

    // Score guidance: a second LM reads the music prompt without the score, and each token is sampled
    // from u + scale * (c - u), where c is the LM with the score and u the one without.
    struct Guide {
        FlashLM * lm;
        std::string prefix;
        float scale;
        LmCfgExtras extras;
    };

    const FlashTokenizer & tokenizer;
    const std::atomic<bool> & cancel;
    Progress progress;
    std::unordered_map<int, char> bytes;
    std::unordered_set<int> special;
    int last_stop = -1, last_limit = 0;  // how the latest sample() ended: stop token id or -1, token cap

    void check_cancel() const {
        if (cancel.load()) throw Cancelled{};
    }

    int token_id(const char * name) const {
        const auto it = tokenizer.bpe.vocab.find(name);
        if (it == tokenizer.bpe.vocab.end()) throw std::runtime_error("Flash tokenizer is missing a stage delimiter");
        return it->second;
    }

    void append_token(std::string & text, int id) const {
        const auto & piece = tokenizer.bpe.id_to_str.at(id);
        if (special.count(id)) {
            text += piece;
            return;
        }
        for (size_t offset = 0; offset < piece.size();) {
            int length = 1;
            const int cp = utf8_codepoint(piece.c_str() + offset, &length);
            const auto byte = bytes.find(cp);
            if (byte != bytes.end()) text += byte->second;
            else text.append(piece, offset, length);
            offset += length;
        }
    }

    // `tokens` resumes a stage: those ids follow the prefix and count towards its penalty window, and
    // `limit` counts only new tokens. `on_token` returning false stops the stage after that token.
    // With a `guide`, its LM reads the same tokens after its own prefix.
    std::vector<int> sample(FlashLM & lm, const std::string & prefix, const FlashRecipe & recipe,
                            Stage stage, std::string * text, const char * end, int limit, uint64_t seed,
                            const std::function<bool(int)> & on_token = nullptr, std::vector<int> tokens = {},
                            const Guide * guide = nullptr) {
        const int resumed = (int) tokens.size();
        int first, count;
        flash_output_range(recipe, lm.n_vocab, &first, &count);
        std::vector<float> logits(count), plain(guide ? count : 0);
        const auto prefill = [&](FlashLM & model, const std::string & before, std::vector<float> & out) {
            check_cancel();
            flash_lm_reset(&model);
            auto ids = flash_tokenizer_encode(&tokenizer, before);
            ids.insert(ids.end(), tokens.begin(), tokens.end());
            // Bound work between cancellation checks during a large score prefill.
            for (size_t i = 0; i < ids.size();) {
                check_cancel();
                const int n = (int) std::min<size_t>(512, ids.size() - i);
                const bool last = i + n == ids.size();
                if (!flash_lm_decode(&model, ids.data() + i, n, last ? first : 0, last ? count : 1, out.data())) {
                    throw std::runtime_error("Flash LM prefill failed");
                }
                i += n;
            }
            return ids.size();
        };
        const auto blend = [&] {
            if (guide) flash_guide(recipe, first, logits, plain, guide->scale, guide->extras);
        };
        const auto started = std::chrono::steady_clock::now();
        size_t used = prefill(lm, prefix, logits);
        if (guide) used = std::max(used, prefill(*guide->lm, guide->prefix, plain));
        blend();
        if (stage == Stage::Music) {
            fprintf(stderr, "[Flash] Music prefill: %zu tokens, %d of them music, in %.2f s\n", used, resumed,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
        }
        // A long song stops where the context ends.
        limit = std::min(limit, lm.max_ctx - (int) used);
        last_stop = -1, last_limit = limit;
        std::mt19937_64 random(seed);
        FlashDistribution distribution;
        for (int i = 0; i < limit; ++i) {
            check_cancel();
            flash_distribution(lm.n_vocab, recipe, logits.data(), first, count, tokens, distribution);
            if (distribution.empty()) throw std::runtime_error("Flash LM returned an empty token distribution");
            const int id = flash_pick(distribution, flash_uniform(random));
            const bool stop = std::find(recipe.stops.begin(), recipe.stops.end(), id) != recipe.stops.end();
            if (text && (!stop || tokenizer.bpe.id_to_str.at(id) == end)) {
                const size_t previous = text->size();
                append_token(*text, id);
                const size_t marker = text->find(end, previous > strlen(end) ? previous - strlen(end) : 0);
                if (marker != std::string::npos) {
                    text->resize(marker + strlen(end));
                    break;
                }
            }
            if (stop) {
                last_stop = id;
                break;
            }
            tokens.push_back(id);
            if (i % 16 == 0) progress(stage, resumed + i + 1, resumed + limit);
            if (on_token && !on_token(id)) break;
            if (i + 1 < limit) {
                if (!flash_lm_decode(&lm, &id, 1, first, count, logits.data()) ||
                    (guide && !flash_lm_decode(guide->lm, &id, 1, first, count, plain.data()))) {
                    throw std::runtime_error("Flash LM decode failed");
                }
                blend();
            }
        }
        return tokens;
    }

    // Null when the file does not load or the GPU has no room for it.
    static LmPtr load_lm(const char * path, int capacity, int depth) {
        LmPtr lm(new FlashLM{}, [](FlashLM * model) {
            flash_lm_free(model);
            delete model;
        });
        if (!flash_lm_load(lm.get(), path, capacity, depth)) lm.reset();
        return lm;
    }

    // The most music tokens a request may write.
    static int music_limit(const Request & req) {
        return req.duration ? (int) std::floor(req.duration * token_rate) : max_music_tokens;
    }

    // Reserve the requested music tokens plus the prompt, plan and score.
    // Upstream's C++ backend runs this LM at its trained 24,576-token context (backend/cpp/lm.py).
    static int lm_capacity(const Request & req) {
        return std::min((int) GGML_PAD(music_limit(req) + plan_limit + score_limit + 4608, 256), 24576);
    }

    // The LM with the adapter that writes the plan and score, at its strength for them.
    static LmPtr load_writer(const Request & req, const char * path) {
        auto lm = load_lm(path, lm_capacity(req), req.depth);
        if (!lm) throw std::runtime_error("Could not load Flash LM");
        if (!req.plan_lora.empty()) {
            // The plan adapter's own strength, every group and third dial at 1. Swapped out before the music.
            if (!flash_lm_load_lora(lm.get(), req.plan_lora.c_str(), req.plan_lora_scale)) {
                throw std::runtime_error("Could not load the Flash LM plan adapter");
            }
        } else {
            if (!req.lora.empty() && !flash_lm_load_lora(lm.get(), req.lora.c_str(), req.lora_scale)) {
                throw std::runtime_error("Could not load the Flash LM adapter");
            }
            // The plan and score are written at the plan strength; the music sets the full one. No reload.
            flash_lm_set_lora_scales(lm.get(), req.lm_scales(req.lora_plan_scale));
        }
        return lm;
    }

    // The plan and score of every case, on up to four threads. The threads read one copy of the weights and
    // adapter, and each has its own caches and CUDA stream, so a case gets the tokens it would get alone.
    // One that fails says why in its result and leaves the others running. Off CUDA, or on a card without
    // room for a second thread, they go one by one.
    std::vector<Result> write_cases(const Request & req, const char * path) {
        const auto started = std::chrono::steady_clock::now();
        const auto & cases = req.cases;
        std::vector<Result> results(cases.size());
        progress(Stage::Plan, 0, 0);
        check_cancel();
        const LmPtr first = load_writer(req, path);
        // CUDA's scratch allocator ends the process when the card is full, so a thread starts only if its caches
        // fit and every thread, the first too, can still allocate its graphs and scratch. Those measured 333 MiB at
        // most, over a full cache with LoRA and DoRA at depths 2, 3 and 8.
        constexpr size_t workspace = 512ull << 20;
        const size_t caches = ggml_backend_buffer_get_size(first->state_buf) +
                              (first->extra_buf ? ggml_backend_buffer_get_size(first->extra_buf) : 0);
        const size_t room = dit_gpu_known_free(first->backend);
        const size_t fits = room > workspace ? (room - workspace) / (caches + workspace) : 0;
        std::vector<LmPtr> shared;  // freed before `first`, whose weights they read
        while (shared.size() < std::min<size_t>({3, cases.size() - 1, fits})) {
            LmPtr lm(new FlashLM{}, first.get_deleter());
            if (!flash_lm_share(lm.get(), first.get())) break;
            shared.push_back(std::move(lm));
        }
        std::atomic<size_t> next{0};
        const auto work = [&](FlashLM * lm, const Progress & report) {
            SongPipeline writer(tokenizer, cancel, report);  // a sample() leaves its ending in the pipeline
            for (size_t i; (i = next++) < cases.size();) {
                try {
                    writer.compose(cases[i], path, results[i], nullptr, nullptr, lm);
                } catch (const std::exception & error) {
                    results[i].error = error.what();
                    fprintf(stderr, "[Flash] Score case %zu failed: %s\n", i + 1, error.what());
                }
            }
        };
        std::vector<std::future<void>> threads;  // joined first on every way out
        for (const auto & lm : shared) {
            threads.push_back(std::async(std::launch::async, work, lm.get(), [](Stage, int, int) {}));
        }
        work(first.get(), progress);
        for (auto & thread : threads) thread.get();
        fprintf(stderr, "[Flash] %zu plans and scores on %zu threads in %.1f s (%.1f GB of GPU memory was free)\n",
                cases.size(), shared.size() + 1,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(), room / 1073741824.0);
        return results;
    }

    // Streaming: `before_music` runs once the plan and score are written, and `on_music` gets
    // each music token (0-based in the music vocabulary) as it is sampled.
    // `writer`: an LM from load_writer to use instead of loading one, for a score_only request.
    std::vector<int32_t> compose(const Request & req, const char * path, Result & result,
                                 const std::function<void()> & before_music = nullptr,
                                 const std::function<void(int32_t)> & on_music = nullptr, FlashLM * writer = nullptr) {
        progress(Stage::Plan, 0, 0);
        check_cancel();
        const bool use_abc = req.abc || !req.score.empty();
        if (!req.score.empty()) {
            const auto count = flash_tokenizer_encode(&tokenizer, req.score).size();
            if (count > score_limit) throw std::runtime_error("Flash score exceeds the 8192-token limit");
            fprintf(stderr, "[Flash] Given score: %zu tokens\n", count);
        }
        const auto & later_caption = req.plan_caption_prompt ? req.plan_caption : req.caption;
        const std::string later_chat = chat_prompt(later_caption, req.lyrics, use_abc, req.plan_caption_prompt);
        const int limit = music_limit(req);
        const LmPtr lm = writer ? LmPtr(writer, [](FlashLM *) {}) : load_writer(req, path);
        const bool plan_adapter = !req.plan_lora.empty();
        const int first = token_id("<|00000|>"), last = token_id("<|32767|>");
        const int eos = token_id("<|endoftext|>"), im_end = token_id("<|im_end|>");
        const auto recipe = [](const StageSampling & s, int allow_first, int allow_last, int block_first,
                               int block_last, std::vector<int> stops) {
            return FlashRecipe{s.top_k, s.window, s.temperature, s.top_p, s.penalty,
                               allow_first, allow_last, block_first, block_last, std::move(stops)};
        };
        const FlashRecipe planner = plan_recipe(req.plan_sampling);
        const FlashRecipe scorer = recipe(req.abc_sampling, -1, -1, eos, last, {eos, im_end});
        FlashRecipe musician = recipe(req.music_sampling, first, last, -1, -1, {eos, im_end});

        // Without a score the whole conversation says use_abc: false, as upstream's does.
        const std::string chat = req.plan_caption_prompt ? chat_prompt(req.caption, req.lyrics, use_abc) : later_chat;
        std::map<std::string, std::string> given;
        if (req.duration) given["duration"] = duration_text(req.duration);
        if (req.bpm) given["bpm"] = duration_text(req.bpm);
        if (!req.keyscale.empty()) given["keyscale"] = quoted_plan_text(req.keyscale);
        if (!req.timesignature.empty()) given["timesignature"] = quoted_plan_text(req.timesignature);
        if (!req.language.empty()) given["language"] = plan_language_text(req.language);
        const bool legacy_plan = given.size() == (req.duration ? 1u : 0u);
        std::map<std::string, PlanField> fields;
        std::string plan = write_plan(*lm, chat, planner, given, req.seed, fields, result.plan, legacy_plan);
        const double seconds = req.duration ? req.duration : std::clamp(result.plan.duration, 30.0, (double) max_duration);
        if (seconds != result.plan.duration) {
            const auto & duration = fields.at("duration");
            plan.replace(duration.offset, duration.length, duration_text(seconds));
        }
        result.plan.duration = seconds;
        std::string plan_caption = req.plan_caption;
        if (plan_caption.empty() && !req.plan_triggers.empty()) {
            const auto & written = result.plan.caption;
            const auto base = written.empty() ? trim(strip_bom(req.caption)) : written;
            for (const auto & trigger : req.plan_triggers) {
                if (base.find(trigger) != std::string::npos) continue;
                if (!plan_caption.empty()) plan_caption += ", ";
                plan_caption += trigger;
            }
            if (!plan_caption.empty() && !base.empty()) plan_caption += ", " + base;
            else if (plan_caption.empty() && written.empty()) plan_caption = base;
        }
        if (!plan_caption.empty()) {
            fields.clear();
            if (!plan_fields(plan, fields)) throw std::runtime_error("Flash could not replace the plan caption");
            replace_plan_caption(plan, fields, plan_caption);
            result.plan.caption = plan_caption;
        } else if (result.plan.caption.empty()) {
            result.plan.caption = trim(strip_bom(req.caption));
        }

        std::string score;
        size_t end = std::string::npos;
        if (!req.score.empty()) {
            result.score = req.score;
        } else if (use_abc) {
            progress(Stage::Score, 0, 0);
            sample(*lm, later_chat + plan + "\n<abc>\n", scorer, Stage::Score, &score, "</abc>", score_limit, req.seed);
            end = score.find("</abc>");
            result.score = text_has_invalid_utf8(score) ? "" : end == std::string::npos ? recover_score(score) : score.substr(0, end);
        }
        if (req.score_only) return {};
        // The prompt the trainer's steps without a score read (flash_train_music_prefix).
        const std::string plain_prefix = chat_prompt(later_caption, req.lyrics, false, req.plan_caption_prompt) + plan + "\n\n";
        const std::string music_prefix = result.score.empty()
            ? plain_prefix
            : later_chat + plan + "\n<abc>\n" + (end == std::string::npos ? result.score + "\n</abc>" : score) + "\n\n";

        if (plan_adapter) {
            // Each sample() starts from a reset, so the music adapter prefills the prefix itself, as in training.
            if (req.lora.empty()) {
                flash_lm_unload_lora(lm.get());
            } else if (!flash_lm_load_lora(lm.get(), req.lora.c_str(), req.lora_scale)) {
                throw std::runtime_error("Could not load the Flash LM adapter");
            }
        }
        flash_lm_set_lora_scales(lm.get(), req.lm_scales());
        bool timed = req.get_lrc && !instrumental(strip_bom(req.lyrics));
        if (timed && !flash_lm_track(lm.get())) {
            timed = false;
            fprintf(stderr, "[Flash] No lyric timing: this LM has no head for it, or the GPU has no room\n");
        }
        // ponytail: a second copy of the weights and the adapter; flash_lm_share would save about 4 GB on CUDA.
        LmPtr plain_lm(nullptr, nullptr);
        std::unique_ptr<Guide> guide;
        if (req.score_guidance > 1 && result.score.empty()) {
            fprintf(stderr, "[Flash] Score guidance %g not used: the music has no score\n", req.score_guidance);
        } else if (req.score_guidance > 1) {
            check_cancel();
            plain_lm = load_lm(path, lm_capacity(req), req.depth);
            if (!plain_lm || (!req.lora.empty() && !flash_lm_load_lora(plain_lm.get(), req.lora.c_str(), req.lora_scale))) {
                throw std::runtime_error("Score guidance could not load its second Flash LM. It needs as much GPU memory again as the first");
            }
            flash_lm_set_lora_scales(plain_lm.get(), req.lm_scales());
            LmCfgExtras extras;
            extras.min_p = req.score_guidance_min_p;
            guide.reset(new Guide{plain_lm.get(), plain_prefix, req.score_guidance, extras});
            fprintf(stderr, "[Flash] Score guidance %g, min_p %g\n", guide->scale, extras.min_p);
        }
        if (before_music) before_music();
        progress(Stage::Music, 0, limit);
        // Only released ids reach the DiT (on_music) and the song: a dropped run or loop never renders.
        int wanted = limit;
        const auto ids = guarded_music(
            repeat_limit(req.music_sampling.penalty, req.music_sampling.window), req.music_sampling.window, req.seed + 1,
            [&](uint64_t seed, int window, std::vector<int> resume, const std::function<bool(int)> & push) {
                wanted = limit - (int) resume.size();
                musician.window = window;
                sample(*lm, music_prefix, musician, Stage::Music, nullptr, nullptr, wanted, seed, push, std::move(resume),
                       guide.get());
                // A cancel during the last token's decode: neither flush the held tokens nor count a trip.
                check_cancel();
            },
            [&](int id) {
                if (on_music) on_music(id - first);
            },
            [&](const std::string & warning) {
                fprintf(stderr, "[Flash] WARNING: %s\n", warning.c_str());
                result.warnings.push_back(warning);
                if (on_warning) on_warning(warning);
            },
            req.loop_guard);
        if (ids.empty()) throw std::runtime_error("Flash LM returned no music tokens");
        result.music_end = last_stop >= 0 ? tokenizer.bpe.id_to_str.at(last_stop) : last_limit < wanted ? "context" : "length";
        std::vector<int32_t> music;
        music.reserve(ids.size());
        for (int id : ids) music.push_back(id - first);
        if (timed) {
            try {
                result.lrc = time_lyrics(*lm, music_prefix, (int) music.size());
            } catch (const std::exception & error) {
                fprintf(stderr, "[Flash] No lyric timing: %s\n", error.what());
            }
        }
        return music;
    }

    // The LRC of the song `lm` has just written after `prefix`. The guard returns every token of its last
    // pass, so music token i sits at position prefix + i; the last one is sampled but may not be decoded.
    std::string time_lyrics(FlashLM & lm, const std::string & prefix, int frames) const {
        const auto started = std::chrono::steady_clock::now();
        const std::string heading = "\n\n# Lyric\n";
        const size_t begin = prefix.find(heading) + heading.size(), end = prefix.find("\n\n# Reference\n", begin);
        const auto ids = flash_tokenizer_encode(&tokenizer, prefix);
        std::vector<std::string> tokens;
        int key = 0;
        size_t at = 0;
        for (size_t i = 0; i < ids.size() && at < end; ++i) {
            std::string text;
            append_token(text, ids[i]);
            const size_t from = std::max(at, begin), to = std::min(at += text.size(), end);
            if (from >= to) continue;
            if (tokens.empty()) key = (int) i;
            tokens.push_back(prefix.substr(from, to - from));
        }
        frames = std::min(frames, lm.n_past - (int) ids.size());
        std::vector<float> attention;
        if (!flash_lm_tracked_attention(&lm, (int) ids.size(), frames, key, (int) tokens.size(), attention)) {
            throw std::runtime_error("the attention could not be read");
        }
        std::string lrc = align_lrc(tokens, attention);
        fprintf(stderr, "[Flash] Lyric timing: %d lines over %d frames in %.2f s\n",
                (int) std::count(lrc.begin(), lrc.end(), '\n'), frames,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
        return lrc;
    }

    using DitPtr = std::unique_ptr<Dit, void (*)(Dit *)>;
    using DecoderPtr = std::unique_ptr<AudioDecoder, void (*)(AudioDecoder *)>;

    static DitPtr load_dit(const char * path, const std::string & lora = {},
                           const FlashAdapterScales & scales = FlashAdapterScales{}) {
        DitPtr dit(new Dit{}, [](Dit * model) {
            dit_free(model);
            delete model;
        });
        dit_load(dit.get(), path);
        if (!lora.empty() && !dit_load_lora(dit.get(), lora.c_str(), scales.master)) {
            throw std::runtime_error("Could not load the Flash DiT adapter");
        }
        if (!lora.empty()) dit_set_lora_scales(dit.get(), scales);
        return dit;
    }

    static DecoderPtr load_decoder(const char * path) {
        DecoderPtr decoder(new AudioDecoder{}, [](AudioDecoder * model) {
            audio_decoder_free(model);
            delete model;
        });
        audio_decoder_load(decoder.get(), path);
        return decoder;
    }

    // The DiT's caption and lyric encodings for a plan.
    void encode_condition(Dit * dit, const Request & req, const Plan & plan, std::vector<float> & prompt,
                          std::vector<float> & lyric) {
        dit_encode_condition(dit, tokenizer, plan, req.lyrics, &prompt, &lyric);
        check_cancel();
    }

    static void set_guidance(const Request & req, DitRequest & to) {
        to.cfg_scale = req.cfg_scale;
        if (req.cfg_scale > 1) dit_load_null_embeds(req.null_embeds, &to.null_prompt, &to.null_lyric);
    }

    // All three models stay loaded: DiT windows render between music tokens.
    void stream(const Request & req, const char * lm_path, const char * dit_path, const char * decoder_path,
                const Chunk & chunk, Result & result) {
        DitPtr dit(nullptr, nullptr);
        DecoderPtr decoder(nullptr, nullptr);
        std::unique_ptr<StreamAudio> audio;
        std::vector<int32_t> music;
        std::vector<float> pcm;
        auto open = [&] {
            check_cancel();
            dit = load_dit(dit_path, req.dit_lora, req.dit_scales());
            check_cancel();
            decoder = load_decoder(decoder_path);
            check_cancel();
            audio.reset(new StreamAudio{dit.get(), decoder.get(), {}, Timeline(req.redo), nullptr, nullptr, nullptr});
            encode_condition(dit.get(), req, result.plan, audio->base.prompt, audio->base.lyric);
            audio->base.seed = req.seed;
            audio->base.sampler = req.sampler;
            audio->base.steps = req.steps;
            audio->base.plugins = req.plugins;
            set_guidance(req, audio->base);
            audio->emit = [&](const std::vector<float> & samples) {
                pcm.insert(pcm.end(), samples.begin(), samples.end());
                if (chunk) chunk(samples);
            };
            audio->check_cancel = [this] { check_cancel(); };
        };
        compose(req, lm_path, result, open, [&](int32_t token) {
            music.push_back(token);
            audio->feed(music, false);
        });
        if (music.empty()) throw std::runtime_error("Flash LM returned no music tokens");
        progress(Stage::Decode, 0, 0);
        audio->feed(music, true);
        check_cancel();
        const int samples = (int) (pcm.size() / 2);
        std::vector<float> planar(pcm.size());
        for (int i = 0; i < samples; ++i) {
            planar[i] = pcm[(size_t) i * 2];
            planar[samples + i] = pcm[(size_t) i * 2 + 1];
        }
        result.wav = audio_encode_wav_s16(planar.data(), samples, 48000);
        result.music = std::move(music);
    }

    std::vector<float> denoise(const Request & req, const Plan & plan, const std::vector<int32_t> & music, const char * path) {
        auto dit = load_dit(path, req.dit_lora, req.dit_scales());
        check_cancel();
        DitRequest request{};
        encode_condition(dit.get(), req, plan, request.prompt, request.lyric);
        request.music_tokens = music;
        request.seed = req.seed;
        request.steps = req.steps;
        request.sampler = req.sampler;
        request.full_context = true;
        request.plugins = req.plugins;
        set_guidance(req, request);
        // Every DiT forward observes cancellation and reports the ones before it.
        const int evaluations = dit_evaluations(req);
        int completed = 0;
        request.check_cancel = [&] {
            check_cancel();
            progress(Stage::Dit, std::min(completed++, evaluations), evaluations);
        };
        auto latent = dit_generate(dit.get(), request);
        progress(Stage::Dit, evaluations, evaluations);
        if (!std::all_of(latent.begin(), latent.end(), [](float v) { return std::isfinite(v); })) {
            throw std::runtime_error("Flash DiT returned non-finite latents");
        }
        return latent;
    }

    std::string decode(const std::vector<float> & latent, int frames, const char * path) {
        auto decoder = load_decoder(path);
        const int samples = frames * decoder->samples_per_latent;
        std::vector<float> planar((size_t) samples * 2);
        int position = 0;
        while (position < samples) {
            check_cancel();
            const auto piece = audio_decoder_decode(decoder.get(), latent.data(), frames, position, true);
            if (piece.empty()) throw std::runtime_error("Flash decoder returned no audio");
            for (size_t i = 0; i < piece.size() / 2; ++i) {
                const float left = piece[i * 2], right = piece[i * 2 + 1];
                if (!std::isfinite(left) || !std::isfinite(right)) {
                    throw std::runtime_error("Flash decoder returned non-finite audio");
                }
                planar[position + i] = left;
                planar[samples + position + i] = right;
            }
            position += (int) piece.size() / 2;
            progress(Stage::Decode, position / decoder->samples_per_latent, frames);
        }
        return audio_encode_wav_s16(planar.data(), samples, 48000);
    }
};

}  // namespace flash
