// flash-roundtrip: render audio from GIVEN music tokens through the Flash DiT and decoder, using the
// prompt and plan a corpus song was made with. For listening to a token head's predictions next to
// the original (HOTSTEP-1512).
//
//   flash-roundtrip --lm lm.gguf --dit dit.gguf --decoder decoder.gguf --corpus DIR --id fc00019
//                   --tokens tokens.i32 --wav out.wav [--dit-lora adapter.safetensors] [--dit-lora-scale 1.0]
//
// tokens.i32: raw little-endian int32, one per frame (0-based music vocabulary, 25 per second).
// Everything but the tokens (caption, lyrics, seed, plan) comes from DIR/manifest.jsonl.

#include <cstdio>
#include <fstream>
#include <map>
#include <string>
#include <vector>
#include <atomic>

#include "../src/flash/flash-contract.h"
#include "../src/flash/audio-decoder.h"
#include "../src/flash/dit-generate.h"
#include "../src/flash/flash-stream.h"
#include "../src/flash/lm.h"
#include "../src/flash/sampler.h"
#include "../src/audio-io.h"
#include "../src/prompt.h"
#include "yyjson.h"

// denoise and decode are private; same trick as flash-corpus.
#define private public
#include "../src/flash/flash-pipeline.h"
#undef private

static std::string str(yyjson_val * obj, const char * key) {
    const char * s = yyjson_get_str(yyjson_obj_get(obj, key));
    return s ? s : "";
}

int main(int argc, char ** argv) {
    std::map<std::string, std::string> opt;
    for (int i = 1; i + 1 < argc; i += 2) opt[argv[i] + 2] = argv[i + 1];
    for (const char * need : { "lm", "dit", "decoder", "corpus", "id", "tokens", "wav" }) {
        if (!opt.count(need)) {
            fprintf(stderr, "usage: flash-roundtrip --lm F --dit F --decoder F --corpus DIR --id ID --tokens F.i32 --wav OUT.wav\n");
            return 2;
        }
    }
    std::ifstream tk(opt["tokens"], std::ios::binary | std::ios::ate);
    if (!tk) { fprintf(stderr, "cannot read %s\n", opt["tokens"].c_str()); return 2; }
    std::vector<int32_t> music((size_t) tk.tellg() / 4);
    tk.seekg(0);
    tk.read((char *) music.data(), music.size() * 4);
    if (music.empty()) { fprintf(stderr, "no tokens\n"); return 2; }

    yyjson_val * song = nullptr;
    yyjson_doc * doc  = nullptr;
    std::ifstream manifest(opt["corpus"] + "/manifest.jsonl");
    for (std::string line; !song && std::getline(manifest, line);) {
        yyjson_doc * d = yyjson_read(line.data(), line.size(), 0);
        if (d && str(yyjson_doc_get_root(d), "id") == opt["id"]) { doc = d; song = yyjson_doc_get_root(d); }
        else yyjson_doc_free(d);
    }
    if (!song) { fprintf(stderr, "id %s not in the manifest\n", opt["id"].c_str()); return 2; }

    FlashTokenizer tokenizer;
    if (!flash_tokenizer_load(&tokenizer, opt["lm"].c_str())) { fprintf(stderr, "cannot load the tokenizer\n"); return 2; }
    flash::Request request;
    request.caption  = str(song, "caption");
    request.lyrics   = str(song, "lyrics");
    request.duration = yyjson_get_num(yyjson_obj_get(song, "seconds_requested"));
    request.seed     = yyjson_get_uint(yyjson_obj_get(song, "seed"));
    flash::Plan plan;
    plan.caption  = str(song, "plan_caption");
    plan.bpm      = str(song, "plan_bpm");
    plan.key      = str(song, "plan_key");
    plan.metre    = str(song, "plan_timesig");
    plan.language = str(song, "plan_language");
    plan.duration = yyjson_get_num(yyjson_obj_get(song, "plan_duration"));

    std::atomic<bool> cancel{ false };
    try {
        if (opt.count("dit-lora")) {
            request.dit_lora = opt["dit-lora"];
            if (opt.count("dit-lora-scale")) request.dit_lora_scale = std::stof(opt["dit-lora-scale"]);
        }
        flash::SongPipeline pipeline(tokenizer, cancel, [](flash::Stage, int, int) {});
        const auto latent = pipeline.denoise(request, plan, music, opt["dit"].c_str());
        const std::string wav = pipeline.decode(latent, (int) music.size(), opt["decoder"].c_str());
        std::ofstream(opt["wav"], std::ios::binary).write(wav.data(), wav.size());
        printf("%s: %zu tokens -> %s\n", opt["id"].c_str(), music.size(), opt["wav"].c_str());
    } catch (const std::exception & e) {
        fprintf(stderr, "failed: %s\n", e.what());
        return 1;
    }
    yyjson_doc_free(doc);
    return 0;
}
