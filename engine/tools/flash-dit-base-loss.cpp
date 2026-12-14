// Report paired flow-matching MSE under the frozen Flash DiT.
#include "flash/dit-generate.h"
#include "flash/flash-contract.h"
#include "flash/tokenizer.h"
#include "yyjson.h"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>

static std::string field(yyjson_val * row, const char * name) {
    const char * value = yyjson_get_str(yyjson_obj_get(row, name));
    return value ? value : "";
}

template <typename T>
static std::vector<T> read_array(yyjson_val * row, const char * name, size_t count) {
    const std::string path = field(row, name);
    std::ifstream file(std::filesystem::u8path(path), std::ios::binary);
    std::vector<T> values(count);
    if (!file.read(reinterpret_cast<char *>(values.data()), count * sizeof(T)) || file.peek() != EOF) {
        throw std::runtime_error("Wrong size or unreadable array: " + path);
    }
    return values;
}

static flash::DitCondition condition(flash::Dit * dit, const FlashTokenizer & tok, yyjson_val * row, int frames) {
    flash::Plan plan;
    plan.caption = field(row, "plan_caption");
    if (plan.caption.empty()) plan.caption = field(row, "caption");
    plan.bpm = field(row, "plan_bpm");
    plan.key = field(row, "plan_key");
    plan.metre = field(row, "plan_timesig");
    plan.language = field(row, "plan_language");
    plan.duration = yyjson_get_num(yyjson_obj_get(row, "plan_duration"));
    if (plan.duration <= 0) plan.duration = frames / 25.0;
    const auto lyrics = field(row, "lyrics");

    flash::DitCondition c;
    const auto codes = read_array<int32_t>(row, "tokens", frames);
    for (int token : codes) {
        if (token < 0 || token >= dit->music_embed->ne[1]) throw std::runtime_error("Music token outside the vocabulary");
    }
    flash::dit_encode_condition(dit, tok, plan, lyrics, &c.prompt, &c.lyric);
    flash::dit_frame_condition(&c, dit, codes.data(), frames, frames);
    return c;
}

static double mse(flash::Dit * dit, const flash::DitCondition & c, const std::vector<float> & latent,
                  const std::vector<float> & noise, float time) {
    std::vector<float> x(latent.size()), velocity(latent.size());
    for (size_t i = 0; i < x.size(); ++i) x[i] = (1 - time) * latent[i] + time * noise[i];
    flash::dit_velocity(dit, c, x.data(), time, velocity.data());
    double loss = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        const double delta = velocity[i] - (noise[i] - latent[i]);
        loss += delta * delta;
    }
    if (!std::isfinite(loss)) throw std::runtime_error("Non-finite flow loss");
    return loss / x.size();
}

int main(int argc, char ** argv) {
    if (argc != 5 && argc != 7) {
        fprintf(stderr, "Usage: flash-dit-base-loss LM.gguf DIT.gguf jobs.jsonl losses.jsonl\n");
        return 2;
    }
    try {
        std::ifstream input(std::filesystem::u8path(argv[3]));
        std::ofstream output(std::filesystem::u8path(argv[4]));
        if (!input || !output) throw std::runtime_error("Cannot open input job list or loss output");
        output << std::setprecision(std::numeric_limits<double>::max_digits10);

        FlashTokenizer tok;
        if (!flash_tokenizer_load(&tok, argv[1])) throw std::runtime_error("Cannot load Flash tokenizer");
        flash::Dit dit{};
        flash::dit_load(&dit, argv[2]);
        if (argc == 7 && !flash::dit_load_lora(&dit, argv[5], std::stof(argv[6]))) throw std::runtime_error("Cannot load the DiT adapter");
        const auto close_dit = std::unique_ptr<flash::Dit, decltype(&flash::dit_free)>(&dit, flash::dit_free);

        size_t index = 0;
        for (std::string line; std::getline(input, line);) {
            using Doc = std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)>;
            Doc job(yyjson_read(line.data(), line.size(), 0), yyjson_doc_free);
            if (!job) throw std::runtime_error("Invalid job JSON at line " + std::to_string(index + 1));
            auto * row = yyjson_doc_get_root(job.get());
            auto * frames_field = yyjson_obj_get(row, "frames");
            const int64_t frames = yyjson_get_sint(frames_field);
            if (!yyjson_is_int(frames_field) || frames < 1 || frames > 768) {
                throw std::runtime_error("Expected 1 to 768 frames per job");
            }
            const auto encoded = read_array<float>(row, "encoded", (size_t) frames * 128);
            const auto reference = read_array<float>(row, "reference", (size_t) frames * 128);
            const auto c = condition(&dit, tok, row, (int) frames);
            const auto seed = yyjson_get_uint(yyjson_obj_get(row, "seed"));
            const auto noise = flash::dit_seeded_noise(768, seed);
            double encoded_loss = 0, reference_loss = 0;
            for (const float time : { 0.2f, 0.5f, 0.8f }) {
                encoded_loss += mse(&dit, c, encoded, noise, time);
                reference_loss += mse(&dit, c, reference, noise, time);
            }
            output << "{\"index\":" << index++ << ",\"encoded\":" << encoded_loss / 3
                   << ",\"reference\":" << reference_loss / 3 << "}\n";
            output.flush();
            if (!output) throw std::runtime_error("Cannot write losses");
        }
        if (!index) throw std::runtime_error("No jobs in input");
    } catch (const std::exception & e) {
        fprintf(stderr, "flash-dit-base-loss: %s\n", e.what());
        return 1;
    }
    return 0;
}
