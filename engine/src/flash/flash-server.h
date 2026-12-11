#pragma once
// Included beside the other family routes, after the shared job queue.

#include "flash-pipeline.h"

namespace flash {

struct ModelPaths {
    std::vector<ModelEntry> lm, dit, decoder;
    bool ready() const { return !lm.empty() && !dit.empty() && !decoder.empty(); }
};

static ModelPaths discover(const std::vector<ModelEntry> & entries) {
    ModelPaths paths;
    for (const auto & entry : entries) {
        gguf_init_params params{true, nullptr};
        gguf_context * ctx = gguf_init_from_file(entry.path.c_str(), params);
        if (!ctx) continue;
        const char * family = flash_gguf_family(ctx);
        if (family && !strcmp(family, "Flash LM")) {
            const auto depth = gguf_find_key(ctx, "qwen35.loop.depth");
            if (depth >= 0 && gguf_get_kv_type(ctx, depth) == GGUF_TYPE_UINT32 && gguf_get_val_u32(ctx, depth) == 3) {
                paths.lm.push_back(entry);
            }
        } else if (family && !strcmp(family, "Flash DiT")) {
            const auto refiner = gguf_find_key(ctx, "dit.refiner.sha256");
            if (refiner >= 0 && gguf_get_kv_type(ctx, refiner) == GGUF_TYPE_STRING) paths.dit.push_back(entry);
        } else if (family && !strcmp(family, "Flash Decoder")) {
            paths.decoder.push_back(entry);
        }
        gguf_free(ctx);
    }
    return paths;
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

static Request parse_request(const std::string & body) {
    auto doc = std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)>(
        yyjson_read(body.data(), body.size(), 0), yyjson_doc_free);
    auto * root = yyjson_doc_get_root(doc.get());
    if (!yyjson_is_obj(root)) throw std::runtime_error("Expected a Flash request object");
    Request request;
    request.caption = trim(request_text(root, "caption", 4096));
    request.lyrics = request_text(root, "lyrics", 16384);
    if (request.caption.empty()) throw std::runtime_error("Flash requires a caption");
    if (auto * duration = yyjson_obj_get(root, "duration")) {
        request.duration = yyjson_get_num(duration);
        if (!yyjson_is_num(duration) || request.duration < 2.0 / token_rate || request.duration > max_duration) {
            throw std::runtime_error("Flash duration must be between 0.08 and 600 seconds");
        }
    }
    if (auto * depth = yyjson_obj_get(root, "depth")) {
        if (!yyjson_is_uint(depth) || yyjson_get_uint(depth) < 1 || yyjson_get_uint(depth) > 3) {
            throw std::runtime_error("Flash depth must be 1, 2 or 3");
        }
        request.depth = (int) yyjson_get_uint(depth);
    }
    if (auto * seed = yyjson_obj_get(root, "seed")) {
        if (!yyjson_is_uint(seed)) throw std::runtime_error("Flash seed must be an unsigned integer");
        request.seed = yyjson_get_uint(seed);
    } else {
        request.seed = std::mt19937_64(std::random_device{}())();
    }
    return request;
}

static void run_job(const std::shared_ptr<Job> & job, const ModelPaths & paths, const Request & request) {
    try {
        if (job->cancel) throw Cancelled{};
        const auto & lm = paths.lm.front().path;
        const auto & dit = paths.dit.front().path;
        const auto & decoder = paths.decoder.front().path;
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
        Result result = pipeline.render(request, lm.c_str(), dit.c_str(), decoder.c_str());
        if (job->cancel) throw Cancelled{};
        if (result.wav.empty()) throw std::runtime_error("Flash WAV encoding failed");

        auto doc = std::unique_ptr<yyjson_mut_doc, decltype(&yyjson_mut_doc_free)>(yyjson_mut_doc_new(nullptr), yyjson_mut_doc_free);
        auto * plan = yyjson_mut_obj(doc.get());
        yyjson_mut_doc_set_root(doc.get(), plan);
        yyjson_mut_obj_add_strcpy(doc.get(), plan, "bpm", result.plan.bpm.c_str());
        yyjson_mut_obj_add_strcpy(doc.get(), plan, "keyscale", result.plan.key.c_str());
        yyjson_mut_obj_add_strcpy(doc.get(), plan, "timesignature", result.plan.metre.c_str());
        yyjson_mut_obj_add_real(doc.get(), plan, "duration", result.plan.duration);
        char * json = yyjson_mut_write(doc.get(), 0, nullptr);
        if (!json) throw std::runtime_error("Could not serialize the Flash plan");
        job->result_flash_plan = json;
        free(json);
        job->result_abc = std::move(result.score);
        job->result_body = std::move(result.wav);
        job->result_mime = "audio/wav";
        job_set_phase(*job, JobPhase::DONE);
        job->status.store(1);
    } catch (const Cancelled &) {
        job_set_phase(*job, JobPhase::CANCELLED);
        job->status.store(3);
    } catch (const std::exception & error) {
        job->result_error = error.what();
        fprintf(stderr, "[Flash] %s failed: %s\n", job->id.c_str(), error.what());
        job_set_phase(*job, JobPhase::FAILED);
        job->status.store(2);
    }
}

static void register_routes(httplib::Server & server) {
    const auto paths = std::make_shared<const ModelPaths>(discover(g_registry.flash));
    server.Get("/flash/props", [paths](const httplib::Request &, httplib::Response & response) {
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
        try {
            request = parse_request(http.body);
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
        const auto job = job_create();
        work_push([job, paths, request = std::move(request)] { run_job(job, *paths, request); });
        json_response(response, [&](auto * doc, auto * root) {
            yyjson_mut_obj_add_strcpy(doc, root, "job_id", job->id.c_str());
        });
    });
}

}  // namespace flash
