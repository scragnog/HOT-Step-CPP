#pragma once

#include "flash-contract.h"
#include "audio-decoder.h"
#include "dit-generate.h"
#include "lm.h"
#include "sampler.h"

#include "audio-io.h"
#include "prompt.h"

#include <atomic>
#include <functional>
#include <memory>
#include <stdexcept>
#include <unordered_set>

namespace flash {

struct Request {
    std::string caption, lyrics;
    double duration = 0;
    int depth = 2;
    uint64_t seed = 0;
};

struct Result {
    Plan plan;
    std::string score, wav;
};

enum class Stage { Plan, Score, Music, Dit, Decode };
using Progress = std::function<void(Stage, int, int)>;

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

    Result render(const Request & req, const char * lm_path, const char * dit_path, const char * decoder_path) {
        Result result;
        const auto music = compose(req, lm_path, result);
        check_cancel();
        progress(Stage::Dit, 0, 16);
        auto latent = denoise(req, result.plan, music, dit_path);
        check_cancel();
        progress(Stage::Decode, 0, (int) music.size());
        result.wav = decode(latent, (int) music.size(), decoder_path);
        check_cancel();
        return result;
    }

private:
    const FlashTokenizer & tokenizer;
    const std::atomic<bool> & cancel;
    Progress progress;
    std::unordered_map<int, char> bytes;
    std::unordered_set<int> special;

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

    std::vector<int> sample(FlashLM & lm, const std::string & prefix, const FlashRecipe & recipe,
                            Stage stage, std::string * text, const char * end, int limit, uint64_t seed) {
        check_cancel();
        flash_lm_reset(&lm);
        auto ids = flash_tokenizer_encode(&tokenizer, prefix);
        int first, count;
        flash_output_range(recipe, lm.n_vocab, &first, &count);
        std::vector<float> logits(count);
        // Bound work between cancellation checks during a large score prefill.
        for (size_t i = 0; i < ids.size();) {
            check_cancel();
            const int n = (int) std::min<size_t>(512, ids.size() - i);
            const bool last = i + n == ids.size();
            if (!flash_lm_decode(&lm, ids.data() + i, n, last ? first : 0, last ? count : 1, logits.data())) {
                throw std::runtime_error("Flash LM prefill failed");
            }
            i += n;
        }
        std::mt19937_64 random(seed);
        FlashDistribution distribution;
        std::vector<int> tokens;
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
            if (stop) break;
            tokens.push_back(id);
            if (i % 16 == 0) progress(stage, i + 1, limit);
            if (i + 1 < limit && !flash_lm_decode(&lm, &id, 1, first, count, logits.data())) {
                throw std::runtime_error("Flash LM decode failed");
            }
        }
        return tokens;
    }

    std::vector<int32_t> compose(const Request & req, const char * path, Result & result) {
        progress(Stage::Plan, 0, 0);
        check_cancel();
        const int limit = req.duration ? (int) std::floor(req.duration * token_rate) : max_music_tokens;
        // Reserve the requested music tokens plus the prompt, plan and score.
        const int capacity = (int) GGML_PAD(limit + plan_limit + score_limit + 4608, 256);
        auto lm = std::unique_ptr<FlashLM, void (*)(FlashLM *)>(new FlashLM{}, [](FlashLM * model) {
            flash_lm_free(model);
            delete model;
        });
        if (!flash_lm_load(lm.get(), path, capacity, req.depth)) throw std::runtime_error("Could not load Flash LM");
        const int first = token_id("<|00000|>"), last = token_id("<|32767|>");
        const int eos = token_id("<|endoftext|>"), im_end = token_id("<|im_end|>");
        const FlashRecipe planner{30, 0, 1.0, 0.9, 1.0, -1, -1, first, last, {eos, im_end, token_id("</think>")}};
        const FlashRecipe scorer{30, 100, 0.7, 0.9, 1.005, -1, -1, eos, last, {eos, im_end}};
        const FlashRecipe musician{100, 50, 1.0, 0.95, 1.2, first, last, -1, -1, {eos, im_end}};

        const std::string chat = chat_prompt(req.caption, req.lyrics, true);
        const std::string desired = req.duration ? duration_text(req.duration) : std::string{};
        std::string plan;
        bool planned = false;
        for (int attempt = 0; attempt < 5 && !planned; ++attempt) {
            const uint64_t seed = req.seed + attempt * uint64_t(1000003);
            plan.clear();
            sample(*lm, chat, planner, Stage::Plan, &plan, "</think>", plan_limit, seed);
            std::map<std::string, PlanField> fields;
            if (!plan_fields(plan, fields)) continue;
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
                sample(*lm, chat + plan, planner, Stage::Plan, &plan, "</think>", plan_limit, seed);
                fields.clear();
                if (!plan_fields(plan, fields)) continue;
            }
            if (text_has_invalid_utf8(plan) || !parse_plan(fields, result.plan)) continue;
            const double seconds = req.duration ? req.duration : std::clamp(result.plan.duration, 30.0, (double) max_duration);
            if (seconds != result.plan.duration) {
                const auto & duration = fields.at("duration");
                plan.replace(duration.offset, duration.length, duration_text(seconds));
            }
            result.plan.duration = seconds;
            if (result.plan.caption.empty()) result.plan.caption = trim(req.caption);
            planned = true;
        }
        if (!planned) throw std::runtime_error("Flash could not write a complete plan in five attempts");

        progress(Stage::Score, 0, 0);
        std::string score;
        sample(*lm, chat + plan + "\n<abc>\n", scorer, Stage::Score, &score, "</abc>", score_limit, req.seed);
        const auto end = score.find("</abc>");
        result.score = text_has_invalid_utf8(score) ? "" : end == std::string::npos ? recover_score(score) : score.substr(0, end);
        const std::string music_prefix = result.score.empty()
            ? chat_prompt(req.caption, req.lyrics, false) + plan + "\n\n"
            : chat + plan + "\n<abc>\n" + (end == std::string::npos ? result.score + "\n</abc>" : score) + "\n\n";

        progress(Stage::Music, 0, limit);
        const auto ids = sample(*lm, music_prefix, musician, Stage::Music, nullptr, nullptr, limit, req.seed + 1);
        if (ids.empty()) throw std::runtime_error("Flash LM returned no music tokens");
        std::vector<int32_t> music;
        music.reserve(ids.size());
        for (int id : ids) music.push_back(id - first);
        return music;
    }

    std::vector<float> denoise(const Request & req, const Plan & plan, const std::vector<int32_t> & music, const char * path) {
        auto dit = std::unique_ptr<Dit, void (*)(Dit *)>(new Dit{}, [](Dit * model) {
            dit_free(model);
            delete model;
        });
        dit_load(dit.get(), path);
        check_cancel();
        const auto caption = flash_tokenizer_encode(&tokenizer, caption_condition(plan));
        const auto lyrics = flash_tokenizer_encode(&tokenizer, "# Languages\n" + dit_language(plan, req.lyrics) +
            "\n\n# Lyric\n" + req.lyrics + "<|endoftext|>\n");
        DitCondition condition;
        condition.prompt = dit_encode_text(dit.get(), dit->prompt, dit->prompt_embed, caption.data(),
                                           (int) std::min<size_t>(caption.size(), 512));
        check_cancel();
        condition.lyric = dit_encode_text(dit.get(), dit->lyric, dit->lyric_embed, lyrics.data(),
                                          (int) std::min<size_t>(lyrics.size(), 2048));

        // Same full-context recipe as dit_generate. Drive its solver here so each
        // velocity evaluation can observe cancellation and report its own progress.
        constexpr int channels = 128;
        constexpr int evaluations = 16;
        const int frames = (int) music.size();
        condition.frames = frames + frames % 2;
        condition.codes = music;
        condition.codes.resize(condition.frames, music.back());
        condition.mask.resize(condition.frames);
        condition.marks.resize(condition.frames);
        condition.source.resize((size_t) condition.frames * channels);
        for (int i = 0; i < condition.frames; ++i) {
            condition.mask[i] = i < frames;
            condition.marks[i] = i % 5 == 0 ? std::min(i / 5 + 1, dit->time_marks - 1) : 0;
            std::copy_n(dit->silence + (size_t) (i % dit->silence_rows) * channels, channels,
                        condition.source.begin() + (size_t) i * channels);
        }
        const size_t real = (size_t) frames * channels;
        auto initial = dit_seeded_noise(frames, req.seed);
        initial.insert(initial.end(), condition.source.begin() + real, condition.source.end());
        FlowState value(initial.size());
        int completed = 0;
        auto latent = flow_sample("ab3", [&](const FlowState & state, const FlowState & noise, double time) {
            check_cancel();
            const float keep = (float) (1 - time), mix = (float) time;
            for (size_t i = 0; i < real; ++i) value[i] = keep * state[i] + mix * noise[i];
            std::copy(condition.source.begin() + real, condition.source.end(), value.begin() + real);
            FlowState velocity(value.size());
            dit_velocity(dit.get(), condition, value.data(), (float) time, velocity.data());
            progress(Stage::Dit, ++completed, evaluations);
            return velocity;
        }, initial, evaluations, dit->shift);
        latent.resize(real);
        if (!std::all_of(latent.begin(), latent.end(), [](float v) { return std::isfinite(v); })) {
            throw std::runtime_error("Flash DiT returned non-finite latents");
        }
        return latent;
    }

    std::string decode(const std::vector<float> & latent, int frames, const char * path) {
        auto decoder = std::unique_ptr<AudioDecoder, void (*)(AudioDecoder *)>(new AudioDecoder{}, [](AudioDecoder * model) {
            audio_decoder_free(model);
            delete model;
        });
        audio_decoder_load(decoder.get(), path);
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
