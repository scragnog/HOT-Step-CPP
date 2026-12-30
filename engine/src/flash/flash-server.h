#pragma once
// Included beside the other family routes, after the shared job queue.

#include "flash-pipeline.h"
#include "flash-plugins.h"

#include <algorithm>
#include <filesystem>
#include <set>

namespace flash {

// Live audio of streaming jobs, served by GET /flash/stream?id= as concatenated WAVs. The
// queue, its cap and its close rules are MM3's (minimax/mm3-job.h).
static std::mutex streams_mutex;
static std::map<std::string, std::shared_ptr<MM3StreamQueue>> streams;

// Drop queues without a reader whose job has been evicted, or that ended and were drained or
// dropped. Runs on every Flash route; the server polls /flash/props.
static void purge_streams() {
    std::lock_guard<std::mutex> lock(streams_mutex);
    for (auto it = streams.begin(); it != streams.end();) {
        bool spent;
        {
            std::lock_guard<std::mutex> queue_lock(it->second->mtx);
            const bool idle = !it->second->attached.load();
            spent = idle && ((it->second->finished && (it->second->chunks.empty() || it->second->abandoned)) ||
                             !job_find(it->first));
        }
        it = spent ? streams.erase(it) : std::next(it);
    }
}

static std::shared_ptr<MM3StreamQueue> stream_queue(const std::string & id) {
    std::lock_guard<std::mutex> lock(streams_mutex);
    const auto it = streams.find(id);
    return it == streams.end() ? nullptr : it->second;
}

struct ModelPaths {
    std::vector<ModelEntry> lm, dit, decoder;
    std::string null_embeds;  // flash-dit-null-embeds.gguf, empty when it is not installed
    bool ready() const { return !lm.empty() && !dit.empty() && !decoder.empty(); }
};

static ModelPaths discover(const std::vector<ModelEntry> & entries) {
    ModelPaths paths;
    std::set<std::string> q8_lm;  // paths of LMs whose header says Q8_0, whatever the file is called
    for (const auto & entry : entries) {
        gguf_init_params params{true, nullptr};
        gguf_context * ctx = gguf_init_from_file(entry.path.c_str(), params);
        if (!ctx) continue;
        const char * family = flash_gguf_family(ctx);
        if (family && !strcmp(family, "Flash LM")) {
            const auto depth = gguf_find_key(ctx, "qwen35.loop.depth");
            if (depth >= 0 && gguf_get_kv_type(ctx, depth) == GGUF_TYPE_UINT32 && gguf_get_val_u32(ctx, depth) == 3) {
                paths.lm.push_back(entry);
                // llama.cpp's file-type enum: 7 is MOSTLY_Q8_0 (F16 is 1, Q4_K_M 15).
                const auto type = gguf_find_key(ctx, "general.file_type");
                if (type >= 0 && gguf_get_kv_type(ctx, type) == GGUF_TYPE_UINT32 && gguf_get_val_u32(ctx, type) == 7) {
                    q8_lm.insert(entry.path);
                }
            }
        } else if (family && !strcmp(family, "Flash DiT")) {
            const auto refiner = gguf_find_key(ctx, "dit.refiner.sha256");
            if (refiner >= 0 && gguf_get_kv_type(ctx, refiner) == GGUF_TYPE_STRING) paths.dit.push_back(entry);
        } else if (family && !strcmp(family, "Flash Decoder")) {
            paths.decoder.push_back(entry);
        } else if (family && !strcmp(family, "Flash Null Embeddings")) {
            paths.null_embeds = entry.path;
        }
        gguf_free(ctx);
    }
    // Largest first, down the quant ladder. The front entry is the default.
    for (auto * list : { &paths.lm, &paths.dit, &paths.decoder }) {
        std::stable_sort(list->begin(), list->end(), [](const ModelEntry & a, const ModelEntry & b) {
            std::error_code ea, eb;
            return std::filesystem::file_size(a.path, ea) > std::filesystem::file_size(b.path, eb);
        });
    }
    // The Q8_0 LM is the default LM when installed: faster and 1.3 GB smaller than full precision
    // with 98% top-1 agreement (docs/dev/engine.md), and the full file has failed to load beside
    // other GPU work.
    std::stable_partition(paths.lm.begin(), paths.lm.end(),
                          [&](const ModelEntry & model) { return q8_lm.count(model.path) > 0; });
    return paths;
}

static const ModelEntry & pick_model(const std::vector<ModelEntry> & models, const std::string & name, const char * role) {
    if (name.empty()) return models.front();
    for (const auto & model : models) {
        if (model.name == name) return model;
    }
    throw std::runtime_error(std::string("The Flash ") + role + " " + name + " is not installed");
}

static void json_response(httplib::Response & response,
                          const std::function<void(yyjson_mut_doc *, yyjson_mut_val *)> & fill) {
    auto doc = std::unique_ptr<yyjson_mut_doc, decltype(&yyjson_mut_doc_free)>(yyjson_mut_doc_new(nullptr), yyjson_mut_doc_free);
    auto * root = yyjson_mut_obj(doc.get());
    yyjson_mut_doc_set_root(doc.get(), root);
    fill(doc.get(), root);
    size_t length = 0;
    char * json = yyjson_mut_write(doc.get(), 0, &length);
    if (json) {
        response.set_content(json, length, "application/json");
        free(json);
    } else {
        response.status = 500;
        response.set_content("{}", "application/json");
    }
}

static std::string request_text(yyjson_val * root, const char * key, size_t max) {
    yyjson_val * value = yyjson_obj_get(root, key);
    if (!value) return {};
    if (!yyjson_is_str(value) || yyjson_get_len(value) > max) {
        throw std::runtime_error(std::string("Invalid Flash ") + key);
    }
    std::string text(yyjson_get_str(value), yyjson_get_len(value));
    if (text.find('\0') != std::string::npos || text_has_invalid_utf8(text)) {
        throw std::runtime_error(std::string("Invalid UTF-8 in Flash ") + key);
    }
    return text;
}

// An optional number in [low, high]; `whole` also requires an unsigned integer.
static bool request_number(yyjson_val * object, const char * key, double low, double high, bool whole, double & out) {
    yyjson_val * value = yyjson_obj_get(object, key);
    if (!value) return false;
    const double number = yyjson_get_num(value);
    if (!(whole ? yyjson_is_uint(value) : yyjson_is_num(value)) || !(number >= low && number <= high)) {
        char range[96];
        snprintf(range, sizeof range, " must be %s from %g to %g", whole ? "a whole number" : "a number", low, high);
        throw std::runtime_error(std::string("Flash ") + key + range);
    }
    out = number;
    return true;
}

// <prefix>attn, delta, mlp, early, mid and late: the group and depth-third dials, each 0 to 2, 1 when absent.
static void parse_adapter_dials(yyjson_val * root, const std::string & prefix, FlashAdapterScales & dials) {
    struct { const char * name; float * dst; } fields[] = {
        { "attn", &dials.attn }, { "delta", &dials.delta }, { "mlp", &dials.mlp },
        { "early", &dials.early }, { "mid", &dials.mid }, { "late", &dials.late },
    };
    for (const auto & field : fields) {
        double value;
        if (request_number(root, (prefix + field.name).c_str(), 0, 2, false, value)) *field.dst = (float) value;
    }
}

// {"plan": {...}, "abc": {...}, "music": {...}}, each stage and field optional; upstream's ranges.
static void parse_sampling(yyjson_val * sampling, Request & request) {
    if (!yyjson_is_obj(sampling)) throw std::runtime_error("Flash sampling must be an object");
    const std::pair<const char *, StageSampling *> stages[] = {
        {"plan", &request.plan_sampling}, {"abc", &request.abc_sampling}, {"music", &request.music_sampling}};
    for (const auto & [name, stage] : stages) {
        yyjson_val * fields = yyjson_obj_get(sampling, name);
        if (!fields) continue;
        if (!yyjson_is_obj(fields)) throw std::runtime_error(std::string("Flash sampling.") + name + " must be an object");
        double value;
        if (request_number(fields, "temperature", 0.05, 2, false, value)) stage->temperature = value;
        if (request_number(fields, "top_k", 1, 1000, true, value)) stage->top_k = (int) value;
        if (request_number(fields, "top_p", 0.01, 1, false, value)) stage->top_p = value;
        if (request_number(fields, "penalty", 1, 2, false, value)) stage->penalty = value;
        if (request_number(fields, "window", 0, 100, true, value)) stage->window = (int) value;
    }
}

// Sampler plugins, HeartMuLa's field names: infer_method, scheduler, flow_shift, plugin_params.
static MM3PluginSel parse_plugins(yyjson_val * root) {
    MM3PluginSel sel;
    const auto name = [&](const char * key) {  // null or "" picks the native one
        return yyjson_is_null(yyjson_obj_get(root, key)) ? std::string() : request_text(root, key, 128);
    };
    sel.solver = name("infer_method");
    sel.scheduler = name("scheduler");
    double shift;
    if (request_number(root, "flow_shift", 0.01, 20, false, shift)) sel.shift = (float) shift;
    yyjson_val * params = yyjson_obj_get(root, "plugin_params");
    if (params && !yyjson_is_null(params)) {
        if (!yyjson_is_obj(params)) throw std::runtime_error("Flash plugin_params must be an object");
        // The coercion heartmula/pipeline.h and hot-step-server.cpp use, so one control means one thing.
        size_t index, max;
        yyjson_val *key, *value;
        yyjson_obj_foreach(params, index, max, key, value) {
            std::string text;
            if (yyjson_is_str(value)) text = yyjson_get_str(value);
            else if (yyjson_is_real(value)) text = std::to_string(yyjson_get_real(value));
            else if (yyjson_is_int(value)) text = std::to_string(yyjson_get_int(value));
            else if (yyjson_is_bool(value)) text = yyjson_get_bool(value) ? "true" : "false";
            sel.params[yyjson_get_str(key)] = text;
        }
    }
    return sel;
}

// What tells one song of a request's `cases` from another.
static void parse_song(yyjson_val * root, Request & request) {
    request.caption = trim(request_text(root, "caption", 4096));
    request.lyrics = request_text(root, "lyrics", 16384);
    if (request.caption.empty()) throw std::runtime_error("Flash requires a caption");
    if (auto * seed = yyjson_obj_get(root, "seed")) {
        if (!yyjson_is_uint(seed)) throw std::runtime_error("Flash seed must be an unsigned integer");
        request.seed = yyjson_get_uint(seed);
    } else {
        request.seed = std::mt19937_64(std::random_device{}())();
    }
}

static Request parse_request(const std::string & body, MM3PluginSel * plugins = nullptr) {
    auto doc = std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)>(
        yyjson_read(body.data(), body.size(), 0), yyjson_doc_free);
    auto * root = yyjson_doc_get_root(doc.get());
    if (!yyjson_is_obj(root)) throw std::runtime_error("Expected a Flash request object");
    Request request;
    yyjson_val * cases = yyjson_obj_get(root, "cases");
    if (!cases) parse_song(root, request);
    request_number(root, "bpm", 0.08, 300, false, request.bpm);
    const auto single_line = [&](const char * name) {
        const auto value = request_text(root, name, 512);
        if (lyric_lines(value + "x").size() > 1 || has_model_marker(value)) {
            throw std::runtime_error(std::string("Flash ") + name + " must be one line without model markers");
        }
        return strip_space(value);
    };
    request.keyscale = single_line("keyscale");
    request.timesignature = single_line("timesignature");
    request.language = single_line("language");
    for (auto & ch : request.language) ch = (char) std::tolower((unsigned char) ch);
    if (!request.language.empty() && !std::regex_match(request.language, std::regex("[a-z]{2,3}"))) {
        throw std::runtime_error("Flash language must be a two- or three-letter code");
    }

    const auto caption = request_text(root, "plan_caption", 16384);
    // Upstream joins whitespace-separated words, including pasted line breaks.
    bool space = false;
    size_t characters = 0;
    for (size_t offset = 0; offset < caption.size();) {
        int length = 1;
        if (unicode_space(codepoint_at(caption, offset, length))) {
            space = !request.plan_caption.empty();
        } else {
            if (space) {
                request.plan_caption += ' ';
                ++characters;
            }
            space = false;
            request.plan_caption.append(caption, offset, length);
            ++characters;
        }
        offset += length;
    }
    if (characters > 2048 || has_model_marker(request.plan_caption) || plan_placeholder(request.plan_caption)) {
        throw std::runtime_error("Flash plan caption must be a description of at most 2048 characters without model markers");
    }
    if (auto * triggers = yyjson_obj_get(root, "plan_triggers")) {
        if (!yyjson_is_arr(triggers) || yyjson_arr_size(triggers) > 2) {
            throw std::runtime_error("Flash plan_triggers must contain at most two phrases");
        }
        size_t index, count;
        yyjson_val * item;
        yyjson_arr_foreach(triggers, index, count, item) {
            const char * text = yyjson_get_str(item);
            const auto size = yyjson_get_len(item);
            if (!text || size > 4096 || std::memchr(text, '\0', size)) {
                throw std::runtime_error("Invalid Flash plan trigger");
            }
            auto word = trim(std::string(text, size));
            if (!word.empty() && std::find(request.plan_triggers.begin(), request.plan_triggers.end(), word) == request.plan_triggers.end()) {
                request.plan_triggers.push_back(std::move(word));
            }
        }
    }
    if (auto * option = yyjson_obj_get(root, "plan_caption_prompt")) {
        if (!yyjson_is_bool(option)) throw std::runtime_error("Flash plan_caption_prompt must be true or false");
        request.plan_caption_prompt = yyjson_get_bool(option);
        if (request.plan_caption_prompt) {
            if (request.plan_caption.empty()) throw std::runtime_error("Flash plan_caption_prompt needs plan_caption");
            chat_prompt(request.plan_caption, request.lyrics, true, true);
        }
    }
    if (auto * duration = yyjson_obj_get(root, "duration")) {
        request.duration = yyjson_get_num(duration);
        if (!yyjson_is_num(duration) || request.duration < 2.0 / token_rate || request.duration > max_duration) {
            throw std::runtime_error("Flash duration must be between 0.08 and 600 seconds");
        }
    }
    if (auto * depth = yyjson_obj_get(root, "depth")) {
        if (!yyjson_is_uint(depth) || yyjson_get_uint(depth) < 1 || yyjson_get_uint(depth) > FLASH_LM_MAX_VISITS) {
            throw std::runtime_error("Flash depth must be 1 to " + std::to_string(FLASH_LM_MAX_VISITS));
        }
        request.depth = (int) yyjson_get_uint(depth);
    }
    if (auto * stream = yyjson_obj_get(root, "stream")) {
        if (!yyjson_is_bool(stream)) throw std::runtime_error("Flash stream must be true or false");
        request.stream = yyjson_get_bool(stream);
    }
    if (auto * compose_only = yyjson_obj_get(root, "compose_only")) {
        if (!yyjson_is_bool(compose_only)) throw std::runtime_error("Flash compose_only must be true or false");
        request.compose_only = yyjson_get_bool(compose_only);
        if (request.compose_only && request.stream) throw std::runtime_error("Flash compose_only cannot stream");
    }
    if (auto * score_only = yyjson_obj_get(root, "score_only")) {
        if (!yyjson_is_bool(score_only)) throw std::runtime_error("Flash score_only must be true or false");
        request.score_only = yyjson_get_bool(score_only);
        if (request.score_only && request.stream) throw std::runtime_error("Flash score_only cannot stream");
    }
    if (auto * loop_guard = yyjson_obj_get(root, "loop_guard")) {
        if (!yyjson_is_bool(loop_guard)) throw std::runtime_error("Flash loop_guard must be true or false");
        request.loop_guard = yyjson_get_bool(loop_guard);
    }
    if (auto * get_lrc = yyjson_obj_get(root, "get_lrc")) {
        if (!yyjson_is_bool(get_lrc)) throw std::runtime_error("Flash get_lrc must be true or false");
        request.get_lrc = yyjson_get_bool(get_lrc);
    }
    double guidance;
    if (request_number(root, "score_guidance", 1, 20, false, guidance)) request.score_guidance = (float) guidance;
    if (request_number(root, "score_guidance_min_p", 0, 1, false, guidance)) request.score_guidance_min_p = (float) guidance;
    request.lm = request_text(root, "lm", 512);
    request.dit = request_text(root, "dit", 512);
    request.decoder = request_text(root, "decoder", 512);
    request.lora = request_text(root, "lora", 4096);
    double lora_scale;
    if (request_number(root, "lora_scale", 0, 2, false, lora_scale)) request.lora_scale = (float) lora_scale;
    parse_adapter_dials(root, "lora_scale_", request.lora_dials);
    if (request_number(root, "lora_plan_scale", 0, 1, false, lora_scale)) request.lora_plan_scale = (float) lora_scale;
    request.plan_lora = request_text(root, "plan_lora", 4096);
    if (request_number(root, "plan_lora_scale", 0, 2, false, lora_scale)) request.plan_lora_scale = (float) lora_scale;
    request.dit_lora = request_text(root, "dit_lora", 4096);
    double dit_lora_scale;
    if (request_number(root, "dit_lora_scale", 0, 2, false, dit_lora_scale)) request.dit_lora_scale = (float) dit_lora_scale;
    parse_adapter_dials(root, "dit_lora_scale_", request.dit_lora_dials);
    if (auto * sampling = yyjson_obj_get(root, "sampling")) parse_sampling(sampling, request);
    if (auto * abc = yyjson_obj_get(root, "abc")) {
        if (!yyjson_is_bool(abc)) throw std::runtime_error("Flash abc must be true or false");
        request.abc = yyjson_get_bool(abc);
    }
    if (request.score_only && !request.abc) throw std::runtime_error("Flash score_only needs abc on");
    if (yyjson_obj_get(root, "score")) {
        request.score = request_text(root, "score", 32768);
        if (has_model_marker(request.score) || request.score.find("<abc>") != std::string::npos ||
            request.score.find("</abc>") != std::string::npos || recover_score(request.score + "\n").empty()) {
            throw std::runtime_error("Flash score needs a K: header and a complete bar without model markers");
        }
    }
    if (yyjson_obj_get(root, "sampler")) {
        request.sampler = request_text(root, "sampler", 16);
        if (request.sampler != "ab3" && request.sampler != "midpoint" && request.sampler != "euler") {
            throw std::runtime_error("Flash sampler must be ab3, midpoint or euler");
        }
        request.steps = flow_default_steps(request.sampler);
    }
    double number;
    if (request_number(root, "steps", 1, 100, true, number)) request.steps = (int) number;
    if (request_number(root, "redo", 12, 32, true, number)) {
        if (number != 12 && number != 16 && number != 32) throw std::runtime_error("Flash redo must be 12, 16 or 32");
        request.redo = (int) number;
    }
    if (request_number(root, "cfg_scale", 1, 20, false, number)) request.cfg_scale = (float) number;
    if (plugins) *plugins = parse_plugins(root);
    if (yyjson_val * codes = yyjson_obj_get(root, "music_codes")) {
        if (cases || request.stream || request.compose_only || request.score_only) {
            throw std::runtime_error("Flash music_codes cannot be combined with stream, compose_only, score_only or cases");
        }
        const size_t count = yyjson_arr_size(codes);  // 0 when it is not a list
        if (count < 2 || count > (size_t) max_music_tokens) {
            throw std::runtime_error("Flash music_codes must be a list of 2 to " + std::to_string(max_music_tokens) +
                                     " tokens (" + std::to_string(max_duration) + " seconds)");
        }
        size_t index, max;
        yyjson_val * code;
        yyjson_arr_foreach(codes, index, max, code) {
            if (!yyjson_is_uint(code) || yyjson_get_uint(code) >= 32768) {
                throw std::runtime_error("Flash music_codes must be whole numbers from 0 to 32767");
            }
            request.music.push_back((int32_t) yyjson_get_uint(code));
        }
    }
    if (cases) {
        if (!request.score_only) throw std::runtime_error("Flash cases need score_only");
        if (!yyjson_is_arr(cases) || !yyjson_arr_size(cases) || yyjson_arr_size(cases) > 32) {
            throw std::runtime_error("Flash cases must be a list of 1 to 32 songs");
        }
        std::vector<Request> songs(yyjson_arr_size(cases), request);
        size_t index, count;
        yyjson_val * item;
        yyjson_arr_foreach(cases, index, count, item) parse_song(item, songs[index]);
        request.cases = std::move(songs);
    }
    return request;
}

static void add_plan(yyjson_mut_doc * doc, yyjson_mut_val * object, const Plan & plan) {
    yyjson_mut_obj_add_strcpy(doc, object, "bpm", plan.bpm.c_str());
    yyjson_mut_obj_add_strcpy(doc, object, "keyscale", plan.key.c_str());
    yyjson_mut_obj_add_strcpy(doc, object, "timesignature", plan.metre.c_str());
    yyjson_mut_obj_add_real(doc, object, "duration", plan.duration);
    yyjson_mut_obj_add_strcpy(doc, object, "language", plan.language.c_str());
    yyjson_mut_obj_add_strcpy(doc, object, "caption", plan.caption.c_str());
}

static void run_job(const std::shared_ptr<Job> & job, const ModelPaths & paths, const Request & request) {
    const auto queue = stream_queue(job->id);
    std::string stream_error = "failed";
    try {
        if (job->cancel) throw Cancelled{};
        const auto & lm_model = pick_model(paths.lm, request.lm, "LM");
        const auto & dit_model = pick_model(paths.dit, request.dit, "DiT");
        const auto & decoder_model = pick_model(paths.decoder, request.decoder, "decoder");
        const auto & lm = lm_model.path;
        const auto & dit = dit_model.path;
        const auto & decoder = decoder_model.path;
        for (const auto * path : { &lm, &dit, &decoder }) {
            if (!registry_is_file(path->c_str())) throw std::runtime_error("A Flash model file is missing");
        }
        // These weights are local to the job and freed between the LM, DiT and decoder.
        // Give each stage the space occupied by any unpinned common-model cache.
        store_evict_all(g_store, nullptr);
        const auto * tokenizer = store_flash_tokenizer(g_store, lm.c_str());
        if (!tokenizer) throw std::runtime_error("Could not load the Flash tokenizer");
        constexpr std::array phases{JobPhase::YUE2_PLAN, JobPhase::FLASH_SCORE, JobPhase::FLASH_MUSIC,
                                    JobPhase::DIT_INFERENCE, JobPhase::VAE_DECODE};
        SongPipeline pipeline(*tokenizer, job->cancel, [&](Stage stage, int step, int total) {
            job_set_phase(*job, phases[(size_t) stage], step, total);
        });
        // On the job as they fire, so /job shows them while it runs and after a failure or cancel.
        pipeline.on_warning = [&](const std::string & warning) {
            std::lock_guard<std::mutex> lock(job->warnings_mtx);
            job->warnings.push_back(warning);
        };
        Chunk chunk = nullptr;
        if (queue) {
            chunk = [&](const std::vector<float> & samples) {
                const int count = (int) (samples.size() / 2);
                std::vector<float> planar(samples.size());
                for (int i = 0; i < count; ++i) {
                    planar[i] = samples[(size_t) i * 2];
                    planar[count + i] = samples[(size_t) i * 2 + 1];
                }
                mm3_stream_push(*queue, audio_encode_wav_s16(planar.data(), count, 48000), 48000);
            };
        }
        Result result = pipeline.render(request, lm.c_str(), dit.c_str(), decoder.c_str(), chunk);
        if (job->cancel) throw Cancelled{};
        if (result.wav.empty() && !request.compose_only && !request.score_only) throw std::runtime_error("Flash WAV encoding failed");

        auto doc = std::unique_ptr<yyjson_mut_doc, decltype(&yyjson_mut_doc_free)>(yyjson_mut_doc_new(nullptr), yyjson_mut_doc_free);
        auto * plan = yyjson_mut_obj(doc.get());
        yyjson_mut_doc_set_root(doc.get(), plan);
        add_plan(doc.get(), plan, result.plan);
        if (!result.cases.empty()) {
            auto * cases = yyjson_mut_obj_add_arr(doc.get(), plan, "cases");
            for (const auto & one : result.cases) {
                auto * item = yyjson_mut_arr_add_obj(doc.get(), cases);
                if (!one.error.empty()) {
                    yyjson_mut_obj_add_strcpy(doc.get(), item, "error", one.error.c_str());
                    continue;
                }
                add_plan(doc.get(), item, one.plan);
                yyjson_mut_obj_add_strncpy(doc.get(), item, "abc", one.score.data(), one.score.size());
            }
        }
        // How the music ended: the stop token, or "length" / "context" when a limit cut it off.
        yyjson_mut_obj_add_strcpy(doc.get(), plan, "music_end", result.music_end.c_str());
        // One line per repeat-guard recovery; present only when the music stage needed one.
        if (!result.warnings.empty()) {
            auto * warnings = yyjson_mut_obj_add_arr(doc.get(), plan, "warnings");
            for (const auto & warning : result.warnings) yyjson_mut_arr_add_strcpy(doc.get(), warnings, warning.c_str());
        }
        // The music tokens, so another renderer (YuE2's codec_ids) can play the same song.
        auto * codes = yyjson_mut_obj_add_arr(doc.get(), plan, "music_codes");
        for (const int32_t code : result.music) yyjson_mut_arr_add_int(doc.get(), codes, code);
        // The files that rendered it, defaults resolved, so a song records them.
        auto * models = yyjson_mut_obj_add_obj(doc.get(), plan, "models");
        yyjson_mut_obj_add_strcpy(doc.get(), models, "lm", lm_model.name.c_str());
        yyjson_mut_obj_add_strcpy(doc.get(), models, "dit", dit_model.name.c_str());
        yyjson_mut_obj_add_strcpy(doc.get(), models, "decoder", decoder_model.name.c_str());
        char * json = yyjson_mut_write(doc.get(), 0, nullptr);
        if (!json) throw std::runtime_error("Could not serialize the Flash plan");
        job->result_flash_plan = json;
        free(json);
        job->result_abc = std::move(result.score);
        if (!result.lrc.empty()) {
            // The result route sends it as a header, and the Node server drops a response, the audio with it,
            // whose headers pass 16 KB. Only a lyric near the 4,096-character limit in a script like CJK gets there.
            auto lrc = mm3_b64_encode(result.lrc);
            if (lrc.size() <= 15000) job->result_lrc = std::move(lrc);
            else fprintf(stderr, "[Flash] No lyric timing: %zu bytes do not fit a response header\n", lrc.size());
        }
        job->result_body = std::move(result.wav);
        job->result_mime = "audio/wav";
        stream_error.clear();
        job_set_phase(*job, JobPhase::DONE);
        job->status.store(1);
    } catch (const Cancelled &) {
        stream_error = "cancelled";
        job_set_phase(*job, JobPhase::CANCELLED);
        job->status.store(3);
    } catch (const std::exception & error) {
        job->result_error = error.what();
        fprintf(stderr, "[Flash] %s failed: %s\n", job->id.c_str(), error.what());
        job_set_phase(*job, JobPhase::FAILED);
        job->status.store(2);
    }
    if (queue) mm3_stream_close(*queue, stream_error);
}

static void register_routes(httplib::Server & server) {
    const auto paths = std::make_shared<const ModelPaths>(discover(g_registry.flash));
    server.Get("/flash/props", [paths](const httplib::Request &, httplib::Response & response) {
        purge_streams();
        json_response(response, [&](auto * doc, auto * root) {
            yyjson_mut_obj_add_str(doc, root, "backend", "flash");
            yyjson_mut_obj_add_bool(doc, root, "synth_ready", paths->ready());
            auto add = [&](const char * key, const std::vector<ModelEntry> & models) {
                auto * array = yyjson_mut_obj_add_arr(doc, root, key);
                for (const auto & model : models) yyjson_mut_arr_add_strcpy(doc, array, model.name.c_str());
            };
            add("lm", paths->lm);
            add("dit", paths->dit);
            add("decoder", paths->decoder);
        });
    });
    server.Post("/flash/synth", [paths](const httplib::Request & http, httplib::Response & response) {
        Request request;
        MM3PluginSel plugins;
        try {
            request = parse_request(http.body, &plugins);
        } catch (const std::exception & error) {
            response.status = 400;
            json_response(response, [&](auto * doc, auto * root) {
                yyjson_mut_obj_add_strcpy(doc, root, "error", error.what());
            });
            return;
        }
        if (!paths->ready()) {
            response.status = 503;
            json_response(response, [](auto * doc, auto * root) {
                yyjson_mut_obj_add_str(doc, root, "error", "Flash needs an LM, DiT and decoder GGUF");
            });
            return;
        }
        if (request.cfg_scale > 1 && paths->null_embeds.empty()) {
            response.status = 503;
            json_response(response, [](auto * doc, auto * root) {
                yyjson_mut_obj_add_str(doc, root, "error",
                                       "Flash guidance above 1 needs flash-dit-null-embeds.gguf. Install \"Flash guidance "
                                       "embeddings\" (8 KB) in Model Manager and restart the app, or set Guidance to 1");
            });
            return;
        }
        request.null_embeds = paths->null_embeds;
        const auto job = job_create();
        purge_streams();
        if (request.stream) {
            std::lock_guard<std::mutex> lock(streams_mutex);
            streams[job->id] = std::make_shared<MM3StreamQueue>();
        }
        const bool request_stream = request.stream;
        work_push([job, paths, request = std::move(request), plugins]() mutable {
            // Resolved on the worker, which owns the Lua states (the ACE sampler shares them).
            if (plugins.any()) request.plugins = plugin_hooks(plugins, request.sampler, request.seed);
            run_job(job, *paths, request);
        });
        json_response(response, [&](auto * doc, auto * root) {
            yyjson_mut_obj_add_strcpy(doc, root, "job_id", job->id.c_str());
            yyjson_mut_obj_add_bool(doc, root, "streaming", request_stream);
        });
    });
    // One reader per job; chunks are consumed as they are sent. Same transport as GET /mm3/stream.
    server.Get("/flash/stream", [](const httplib::Request & http, httplib::Response & response) {
        purge_streams();
        const auto queue = stream_queue(http.get_param_value("id"));
        const auto refuse = [&](int status, const char * error) {
            response.status = status;
            json_response(response, [&](auto * doc, auto * root) { yyjson_mut_obj_add_str(doc, root, "error", error); });
        };
        if (!queue) return refuse(404, "no streaming Flash job with that id");
        {
            std::lock_guard<std::mutex> lock(queue->mtx);
            if (queue->abandoned) return refuse(409, "the stream was dropped because nothing read it");
            if (queue->attached.load()) return refuse(409, "this job's stream already has a reader");
            if (queue->finished && queue->chunks.empty()) return refuse(409, "this job has finished");
            queue->attached.store(true);
        }
        response.set_header("Cache-Control", "no-cache");
        response.set_header("X-Accel-Buffering", "no");
        response.set_chunked_content_provider(
            "audio/wav",
            [queue](size_t, httplib::DataSink & sink) {
                std::unique_lock<std::mutex> lock(queue->mtx);
                // Wake at least once a second so httplib notices a reader that has gone.
                queue->cv.wait_for(lock, std::chrono::seconds(1),
                                   [&] { return !queue->chunks.empty() || queue->finished || queue->abandoned; });
                while (!queue->chunks.empty()) {
                    std::string chunk = std::move(queue->chunks.front());
                    queue->chunks.pop_front();
                    queue->bytes_queued -= (int64_t) chunk.size();
                    lock.unlock();
                    if (!sink.write(chunk.data(), chunk.size())) return false;
                    lock.lock();
                }
                if (queue->finished || queue->abandoned) sink.done();
                return true;
            },
            [queue](bool) { queue->attached.store(false); });
    });
}

}  // namespace flash
