// flash-quant: importance matrix and listening renders for the ACE Music Flash quant ladder.
//
//   flash-quant --mode collect --lm lm.gguf --dit dit.gguf --decoder decoder.gguf
//               --prompts flash-quant-prompts.json --out flash.imatrix.gguf [--set calib]
//   flash-quant --mode render  --lm ... --dit ... --decoder ... --prompts ... --wav-dir DIR
//               [--set heldout] [--tag NAME]
//
// Both modes run each prompt of the set through the app's own pipeline (plan, score, music,
// full-context DiT, decoder) with the prompt's caption, lyrics, seconds, depth and seed.
// collect: every matmul of the LM and DiT adds its input's squares to the imatrix, through
//   the schedulers' eval callback. The looped LM core is counted once per visit, and the LM
//   runs single tokens through the scheduler so generated tokens count too. One file serves
//   both models: quantize.cpp looks entries up by tensor name, and the two files share none.
//   Collect on the F16 files.
// render: writes <wav-dir>/<id>[-<tag>].wav per prompt and prints the time per song.

#include "../src/flash/flash-pipeline.h"
#include "../src/yue2/yue2-imatrix.h"
#include "yyjson.h"

#include <chrono>
#include <cstdio>
#include <map>
#include <string>

static void allow_tensors(const char * path) {
    gguf_init_params params = { true, nullptr };
    gguf_context *   ctx    = gguf_init_from_file(path, params);
    if (!ctx) {
        fprintf(stderr, "cannot read %s\n", path);
        exit(2);
    }
    for (int64_t i = 0; i < gguf_get_n_tensors(ctx); i++) {
        g_yue2_imatrix.allow.insert(gguf_get_tensor_name(ctx, i));
    }
    gguf_free(ctx);
}

int main(int argc, char ** argv) {
    std::map<std::string, std::string> opt;
    for (int i = 1; i + 1 < argc; i += 2) opt[argv[i] + 2] = argv[i + 1];
    const std::string mode = opt["mode"];
    const bool        collect = mode == "collect";
    if ((!collect && mode != "render") || !opt.count("lm") || !opt.count("dit") || !opt.count("decoder") ||
        !opt.count("prompts") || (collect ? !opt.count("out") : !opt.count("wav-dir"))) {
        fprintf(stderr, "usage: flash-quant --mode collect|render --lm F --dit F --decoder F --prompts F "
                        "(--out F | --wav-dir DIR) [--set calib|heldout] [--tag NAME]\n");
        return 2;
    }
    const char * lm = opt["lm"].c_str(), *dit = opt["dit"].c_str(), *decoder = opt["decoder"].c_str();
    FlashTokenizer tokenizer;
    if (!flash_tokenizer_load(&tokenizer, lm)) {
        fprintf(stderr, "cannot load the tokenizer from %s\n", lm);
        return 2;
    }
    if (collect) {
        allow_tensors(lm);
        allow_tensors(dit);
        g_yue2_imatrix.armed = true;
        flash_eval_callback  = yue2_imatrix_eval_cb;
        flash_eval_data      = &g_yue2_imatrix;
    }

    yyjson_doc * doc = yyjson_read_file(opt["prompts"].c_str(), 0, nullptr, nullptr);
    yyjson_val * set = doc ? yyjson_obj_get(yyjson_doc_get_root(doc), opt.count("set") ? opt["set"].c_str() :
                                                                       collect ? "calib" : "heldout") : nullptr;
    if (!yyjson_is_arr(set)) {
        fprintf(stderr, "cannot read the prompt set from %s\n", opt["prompts"].c_str());
        return 2;
    }
    std::atomic<bool> cancel{ false };
    size_t            i, n;
    yyjson_val *      p;
    yyjson_arr_foreach(set, i, n, p) {
        const std::string id = yyjson_get_str(yyjson_obj_get(p, "id"));
        flash::Request    request;
        request.caption  = yyjson_get_str(yyjson_obj_get(p, "caption"));
        request.lyrics   = yyjson_get_str(yyjson_obj_get(p, "lyrics"));
        request.duration = yyjson_get_num(yyjson_obj_get(p, "seconds"));
        request.seed     = yyjson_get_uint(yyjson_obj_get(p, "seed"));
        request.depth    = yyjson_obj_get(p, "depth") ? (int) yyjson_get_int(yyjson_obj_get(p, "depth")) : 2;
        flash::SongPipeline pipeline(tokenizer, cancel, [](flash::Stage, int, int) {});
        const auto          started = std::chrono::steady_clock::now();
        flash::Result       result;
        try {
            result = pipeline.render(request, lm, dit, decoder);
        } catch (const std::exception & error) {
            fprintf(stderr, "%s failed: %s\n", id.c_str(), error.what());
            return 1;
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        if (collect) {
            g_yue2_imatrix.runs++;
            g_yue2_imatrix.sources.push_back(id);
            printf("%s: %.1f s, score %zu chars, %zu tensors, %lld rows so far\n", id.c_str(), seconds,
                   result.score.size(), g_yue2_imatrix.ent.size(), (long long) yue2_imatrix_total_rows());
        } else {
            const std::string path = opt["wav-dir"] + "/" + id + (opt.count("tag") ? "-" + opt["tag"] : "") + ".wav";
            FILE *            file = fopen(path.c_str(), "wb");
            if (!file || fwrite(result.wav.data(), 1, result.wav.size(), file) != result.wav.size()) {
                fprintf(stderr, "cannot write %s\n", path.c_str());
                return 1;
            }
            fclose(file);
            printf("%s: %.1f s render, %.1f s of audio, score %zu chars -> %s\n", id.c_str(), seconds,
                   result.plan.duration, result.score.size(), path.c_str());
        }
        fflush(stdout);
    }
    yyjson_doc_free(doc);
    if (!collect) return 0;

    printf("imatrix: %zu of %zu tensors usable, %lld matmuls, skipped type %lld stride %lld shape %lld, "
           "bad rows %lld\n",
           yue2_imatrix_usable(), g_yue2_imatrix.ent.size(), (long long) g_yue2_imatrix.nodes,
           (long long) g_yue2_imatrix.skipped_type, (long long) g_yue2_imatrix.skipped_stride,
           (long long) g_yue2_imatrix.skipped_shape, (long long) g_yue2_imatrix.bad_rows);
    std::string err;
    if (!yue2_imatrix_save(opt["out"], &err, "ace-music-flash", "ACE Music Flash LM + DiT imatrix")) {
        fprintf(stderr, "save failed: %s\n", err.c_str());
        return 1;
    }
    printf("wrote %s\n", opt["out"].c_str());
    return 0;
}
