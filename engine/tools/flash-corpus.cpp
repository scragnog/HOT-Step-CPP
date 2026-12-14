// flash-corpus: render a prompt list through the Flash song pipeline and keep, per song, the audio,
// the LM music tokens, the DiT latents and the plan, for training an audio-to-token encoder.
//
//   flash-corpus --lm lm.gguf --dit dit.gguf --decoder decoder.gguf --prompts prompts.jsonl --out DIR
//                [--limit N] [--first N]
//
// prompts.jsonl: one object per line: id, caption, lyrics, seconds, seed, depth, lora, lora_scale,
// dit_lora and dit_lora_scale (the last five optional; lora is an ace-train flash-lm-train
// adapter, dit_lora an ace-train flash-dit-train one).
// Writes under DIR: audio/<id>.wav (48 kHz stereo s16), tokens/<id>.npy (int32 [n], 0-based music
// vocabulary, 25 per second), latents/<id>.npy (float32 [n,128], the DiT output the decoder reads),
// and one line per finished song in manifest.jsonl. The manifest line is written last, so it is the
// done marker: a rerun skips every id already in it and redoes a song that died half way. A file
// named DIR/STOP ends the run cleanly after the current song.
// ponytail: models reload per song (SongPipeline loads them per render); keep a resident-model path
// for later only if the pilot shows load time is a real share of the song time.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "../src/flash/flash-contract.h"
#include "../src/flash/audio-decoder.h"
#include "../src/flash/dit-generate.h"
#include "../src/flash/flash-stream.h"
#include "../src/flash/lm.h"
#include "../src/flash/sampler.h"
#include "../src/audio-io.h"
#include "../src/prompt.h"
#include "yyjson.h"

// compose, denoise and decode are private; the corpus needs the tokens and the latents between them.
#define private public
#include "../src/flash/flash-pipeline.h"
#undef private

namespace fs = std::filesystem;

static void write_npy(const fs::path & path, const char * descr, const std::vector<size_t> & shape, const void * data,
                      size_t bytes) {
    std::string dims;
    for (size_t d : shape) dims += std::to_string(d) + ",";
    if (shape.size() > 1) dims.pop_back();
    std::string header = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': (" + dims + "), }";
    while ((10 + header.size() + 1) % 64) header += ' ';
    header += '\n';
    const uint16_t length = (uint16_t) header.size();
    std::ofstream file(path, std::ios::binary);
    file.write("\x93NUMPY\x01\x00", 8);
    file.write((const char *) &length, 2);
    file.write(header.data(), header.size());
    file.write((const char *) data, bytes);
    if (!file) throw std::runtime_error("cannot write " + path.string());
}

static void write_bytes(const fs::path & path, const std::string & bytes) {
    std::ofstream file(path, std::ios::binary);
    file.write(bytes.data(), bytes.size());
    if (!file) throw std::runtime_error("cannot write " + path.string());
}

// A song's files go to <name>.part first, so an interrupted write never looks finished.
template <class F> static void atomic_write(const fs::path & path, F && write) {
    const fs::path part = path.string() + ".part";
    write(part);
    fs::rename(part, path);
}

static std::string str(yyjson_val * obj, const char * key) {
    const char * s = yyjson_get_str(yyjson_obj_get(obj, key));
    return s ? s : "";
}

int main(int argc, char ** argv) {
    std::map<std::string, std::string> opt;
    for (int i = 1; i + 1 < argc; i += 2) opt[argv[i] + 2] = argv[i + 1];
    for (const char * need : { "lm", "dit", "decoder", "prompts", "out" }) {
        if (!opt.count(need)) {
            fprintf(stderr, "usage: flash-corpus --lm F --dit F --decoder F --prompts F --out DIR [--first N] [--limit N]\n");
            return 2;
        }
    }
    const char * lm = opt["lm"].c_str(), *dit = opt["dit"].c_str(), *decoder = opt["decoder"].c_str();
    const fs::path out = opt["out"];
    for (const char * sub : { "audio", "tokens", "latents" }) fs::create_directories(out / sub);
    FlashTokenizer tokenizer;
    if (!flash_tokenizer_load(&tokenizer, lm)) {
        fprintf(stderr, "cannot load the tokenizer from %s\n", lm);
        return 2;
    }

    std::set<std::string> done;
    {
        std::ifstream manifest(out / "manifest.jsonl");
        for (std::string line; std::getline(manifest, line);) {
            yyjson_doc * doc = yyjson_read(line.data(), line.size(), 0);
            if (doc) done.insert(str(yyjson_doc_get_root(doc), "id"));
            yyjson_doc_free(doc);
        }
    }
    const size_t first = opt.count("first") ? std::stoul(opt["first"]) : 0;
    const size_t limit = opt.count("limit") ? std::stoul(opt["limit"]) : (size_t) -1;
    std::ifstream prompts(opt["prompts"]);
    if (!prompts) {
        fprintf(stderr, "cannot read %s\n", opt["prompts"].c_str());
        return 2;
    }

    std::atomic<bool> cancel{ false };
    size_t index = 0, rendered = 0, failures = 0, skipped = 0;
    double hours = 0;
    for (std::string line; std::getline(prompts, line); ++index) {
        if (index < first || line.empty()) continue;
        if (rendered >= limit || fs::exists(out / "STOP")) break;
        yyjson_doc * doc = yyjson_read(line.data(), line.size(), 0);
        if (!doc) {
            fprintf(stderr, "prompt line %zu is not JSON\n", index);
            return 2;
        }
        yyjson_val * p  = yyjson_doc_get_root(doc);
        const std::string id = str(p, "id");
        if (done.count(id)) {
            skipped++;
            yyjson_doc_free(doc);
            continue;
        }
        flash::Request request;
        // Keep corpus renders reproducible across changes to the app default.
        request.sampler  = "ab3";
        request.steps    = 15;
        request.caption  = str(p, "caption");
        request.lyrics   = str(p, "lyrics");
        request.duration = yyjson_get_num(yyjson_obj_get(p, "seconds"));
        request.seed     = yyjson_get_uint(yyjson_obj_get(p, "seed"));
        request.depth    = yyjson_obj_get(p, "depth") ? (int) yyjson_get_int(yyjson_obj_get(p, "depth")) : 2;
        request.lora     = str(p, "lora");
        if (yyjson_obj_get(p, "lora_scale")) request.lora_scale = (float) yyjson_get_num(yyjson_obj_get(p, "lora_scale"));
        request.dit_lora = str(p, "dit_lora");
        if (yyjson_obj_get(p, "dit_lora_scale")) request.dit_lora_scale = (float) yyjson_get_num(yyjson_obj_get(p, "dit_lora_scale"));

        flash::SongPipeline pipeline(tokenizer, cancel, [](flash::Stage, int, int) {});
        using clock = std::chrono::steady_clock;
        const auto secs = [](clock::time_point a, clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
        try {
            flash::Result result;
            const auto t0     = clock::now();
            const auto music  = pipeline.compose(request, lm, result);
            const auto t1     = clock::now();
            const auto latent = pipeline.denoise(request, result.plan, music, dit);
            const auto t2     = clock::now();
            result.wav        = pipeline.decode(latent, (int) music.size(), decoder);
            const auto t3     = clock::now();

            const size_t frames = music.size();
            atomic_write(out / "tokens" / (id + ".npy"), [&](const fs::path & f) {
                write_npy(f, "<i4", { frames }, music.data(), frames * 4);
            });
            atomic_write(out / "latents" / (id + ".npy"), [&](const fs::path & f) {
                write_npy(f, "<f4", { frames, 128 }, latent.data(), latent.size() * 4);
            });
            atomic_write(out / "audio" / (id + ".wav"), [&](const fs::path & f) { write_bytes(f, result.wav); });

            const double audio_seconds = (double) frames / flash::token_rate;
            yyjson_mut_doc * m  = yyjson_mut_doc_new(nullptr);
            yyjson_mut_val * o  = yyjson_mut_obj(m);
            yyjson_mut_doc_set_root(m, o);
            const auto s = [&](const char * k, const std::string & v) { yyjson_mut_obj_add_strcpy(m, o, k, v.c_str()); };
            const auto d = [&](const char * k, double v) { yyjson_mut_obj_add_real(m, o, k, v); };
            s("id", id);
            s("group", str(p, "group"));
            s("caption", request.caption);
            s("lyrics", request.lyrics);
            s("lyrics_language", str(p, "lang"));
            yyjson_mut_obj_add_bool(m, o, "instrumental", flash::instrumental(request.lyrics));
            yyjson_mut_obj_add_uint(m, o, "seed", request.seed);
            yyjson_mut_obj_add_int(m, o, "depth", request.depth);
            d("seconds_requested", request.duration);
            s("plan_caption", result.plan.caption);
            s("plan_bpm", result.plan.bpm);
            s("plan_key", result.plan.key);
            s("plan_timesig", result.plan.metre);
            s("plan_language", result.plan.language);
            d("plan_duration", result.plan.duration);
            s("abc", result.score);
            yyjson_mut_obj_add_uint(m, o, "n_tokens", frames);
            d("audio_seconds", audio_seconds);
            d("render_s_lm", secs(t0, t1));
            d("render_s_dit", secs(t1, t2));
            d("render_s_decode", secs(t2, t3));
            s("recipe", "flash-bf16 lm-depth" + std::to_string(request.depth) +
                            " dit-" + request.sampler + "-" + std::to_string(request.steps) + " decoder");
            s("music_end", result.music_end);  // stop token, "length" or "context"
            if (!request.lora.empty()) {
                s("lora", request.lora);
                d("lora_scale", request.lora_scale);
            }
            if (!request.dit_lora.empty()) {
                s("dit_lora", request.dit_lora);
                d("dit_lora_scale", request.dit_lora_scale);
            }
            s("audio", "audio/" + id + ".wav");
            s("tokens", "tokens/" + id + ".npy");
            s("latents", "latents/" + id + ".npy");
            char * json = yyjson_mut_write(m, 0, nullptr);
            {
                std::ofstream manifest(out / "manifest.jsonl", std::ios::app);
                manifest << json << "\n";
                manifest.flush();
                if (!manifest) throw std::runtime_error("cannot append to the manifest");
            }
            free(json);
            yyjson_mut_doc_free(m);
            done.insert(id);
            rendered++;
            failures = 0;
            hours += audio_seconds / 3600;
            printf("%s: %.0f s audio in %.1f s (lm %.1f, dit %.1f, decode %.1f), abc %zu chars, %.2f h so far\n", id.c_str(),
                   audio_seconds, secs(t0, t3), secs(t0, t1), secs(t1, t2), secs(t2, t3), result.score.size(), hours);
        } catch (const std::exception & error) {
            fprintf(stderr, "%s failed: %s\n", id.c_str(), error.what());
            std::ofstream(out / "errors.log", std::ios::app) << id << ": " << error.what() << "\n";
            if (++failures >= 5) {
                fprintf(stderr, "five failures in a row, stopping\n");
                return 1;
            }
        }
        yyjson_doc_free(doc);
        fflush(stdout);
    }
    printf("done: %zu rendered, %zu already done, %.2f h of audio this run\n", rendered, skipped, hours);
    return 0;
}
