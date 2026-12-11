// flash-audio-probe: parity gates of the Flash DiT and audio decoder against the oracle fixtures
//
//   flash-audio-probe --fixtures DIR --dit dit.gguf --decoder decoder.gguf [--out DIR]
//                     [--expected DIR] [--stage all|dit|decoder|stream]
//
// DIR is the audio fixture folder written by engine/tools/flash-fixtures/capture_audio.py.
// --expected reads the oracle outputs (first_eval/velocity.npy, window1.npy, window2.npy,
// full.npy, pcm.npy) from another folder, such as the oracle rerun on the same backend; the
// inputs, the overlap and the decoder's latent still come from DIR.
// Runs, in order: the first velocity of window 1, window 1 (16 evaluations), window 2 with
// the oracle's 256 overlap frames redone, the full-context latent, then the decoder from the
// oracle's full latent. Prints the SNR of each against the oracle, and the scheduler's
// placement of every graph. Exit 1 if a gate misses or any graph node runs on the CPU.
// GGML_BACKEND picks the device (CUDA0, MTL0, ...).
//
// --stage stream renders full_music_tokens.npy as the streaming pipeline does, one token at a
// time, and writes to --out each window's latent (window<k>.npy) and decoded samples before
// stitching (window<k>_pcm.npy), the stitched audio (stream_pcm.npy) and windows.json. With
// --expected, each window must reach 40 dB against <expected>/window<k>.npy (written by
// flash-fixtures/stream_oracle.py), and the stitched audio's SNR is printed.

#include "../src/flash/audio-decoder.h"
#include "../src/flash/dit-generate.h"
#include "../src/flash/flash-stream.h"
#include "yyjson.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

// Little-endian float32 or integer .npy, C order, flattened.
struct Npy {
    std::vector<int64_t> shape;
    std::vector<float>   f;
    std::vector<int32_t> i;
};

static Npy npy_load(const std::string & path) {
    FILE * file = fopen(path.c_str(), "rb");
    if (!file) {
        fprintf(stderr, "FATAL: cannot open %s\n", path.c_str());
        exit(2);
    }
    unsigned char head[12];
    size_t        length = 0;
    bool          ok     = fread(head, 1, 10, file) == 10;
    length               = head[8] | ((size_t) head[9] << 8);
    if (ok && head[6] > 1) {
        ok = fread(head + 10, 1, 2, file) == 2;
        length |= ((size_t) head[10] << 16) | ((size_t) head[11] << 24);
    }
    std::string header(length, '\0');
    ok = ok && fread(&header[0], 1, length, file) == length;
    Npy    a;
    size_t count = 1;
    for (size_t at = header.find('(', header.find("'shape'")) + 1; ok;) {
        char *    end;
        long long v = strtoll(header.c_str() + at, &end, 10);
        if (end == header.c_str() + at) break;
        a.shape.push_back(v);
        count *= (size_t) v;
        at = (size_t) (end - header.c_str()) + 1;
    }
    if (header.find("'<f4'") != std::string::npos) {
        a.f.resize(count);
        ok = ok && fread(a.f.data(), 4, count, file) == count;
    } else if (header.find("'<i4'") != std::string::npos) {
        a.i.resize(count);
        ok = ok && fread(a.i.data(), 4, count, file) == count;
    } else if (header.find("'<i8'") != std::string::npos) {
        std::vector<int64_t> wide(count);
        ok = ok && fread(wide.data(), 8, count, file) == count;
        for (int64_t v : wide) a.i.push_back((int32_t) v);
    } else {
        ok = false;
    }
    fclose(file);
    if (!ok) {
        fprintf(stderr, "FATAL: unsupported or short .npy %s\n", path.c_str());
        exit(2);
    }
    return a;
}

static void npy_save(const std::string & path, const std::vector<float> & data, int64_t rows) {
    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(rows) + ", " +
                         std::to_string((int64_t) data.size() / rows) + "), }";
    header.append(63 - (10 + header.size()) % 64, ' ');
    header.push_back('\n');
    FILE *              file   = fopen(path.c_str(), "wb");
    const unsigned char pre[] = { 0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, (unsigned char) (header.size() & 0xff),
                                  (unsigned char) (header.size() >> 8) };
    fwrite(pre, 1, sizeof(pre), file);
    fwrite(header.data(), 1, header.size(), file);
    fwrite(data.data(), 4, data.size(), file);
    fclose(file);
}

// 20 log10(|ref| / |x - ref|) in float64, as upstream's check_pytorch_audio.py.
static double snr_db(const std::vector<float> & x, const std::vector<float> & ref, double * max_abs) {
    if (x.size() != ref.size()) return -INFINITY;
    double signal = 0, error = 0;
    *max_abs = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        const double d = (double) x[i] - ref[i];
        signal += (double) ref[i] * ref[i];
        error += d * d;
        *max_abs = std::max(*max_abs, std::fabs(d));
    }
    if (!std::isfinite(error)) return -INFINITY;
    return error == 0 ? INFINITY : 10 * std::log10(signal / error);
}

static int failures = 0;

static void gate(const char * name, const std::vector<float> & x, const std::vector<float> & ref, double min_db,
                 double seconds) {
    double     max_abs;
    const double db   = snr_db(x, ref, &max_abs);
    const bool   pass = min_db <= 0 || db >= min_db;
    printf("gate %-12s snr=%7.2f dB  max_abs=%.3g  bound=%s  %.3f s  %s\n", name, db, max_abs,
           min_db > 0 ? (std::to_string((int) min_db) + " dB").c_str() : "info", seconds,
           min_db <= 0 ? "INFO" : pass ? "PASS" : "FAIL");
    failures += !pass;
}

// No silent CPU fallback: every computed node of the graph must sit on a GPU backend. On a
// CPU-only backend every node counts as a CPU node, so the gate fails there too.
static void placement(const char * name, ggml_backend_sched_t sched, ggml_cgraph * graph, const BackendPair & bp) {
    std::map<std::string, int> cpu;
    int                        on_cpu = 0;
    const int                  n      = ggml_graph_n_nodes(graph);
    for (int i = 0; i < n; i++) {
        ggml_tensor * t = ggml_graph_node(graph, i);
        if (!bp.has_gpu || ggml_backend_sched_get_tensor_backend(sched, t) == bp.cpu_backend) {
            cpu[ggml_op_desc(t)]++;
            on_cpu++;
        }
    }
    printf("placement %-8s nodes=%d splits=%d cpu_nodes=%d backend=%s", name, n,
           ggml_backend_sched_get_n_splits(sched), on_cpu, ggml_backend_name(bp.backend));
    for (auto & [op, count] : cpu) printf(" %s=%d", op.c_str(), count);
    printf("\n");
    failures += on_cpu > 0;
}

int main(int argc, char ** argv) {
    std::map<std::string, std::string> opt;
    for (int i = 1; i + 1 < argc; i += 2) opt[argv[i] + 2] = argv[i + 1];
    if (!opt.count("fixtures") || !opt.count("dit") || !opt.count("decoder")) {
        fprintf(stderr, "usage: %s --fixtures DIR --dit dit.gguf --decoder decoder.gguf [--out DIR]\n", argv[0]);
        return 2;
    }
    const std::string dir = opt["fixtures"] + "/", out = opt.count("out") ? opt["out"] + "/" : "";
    const std::string expect = opt.count("expected") ? opt["expected"] + "/" : dir;
    const std::string stage  = opt.count("stage") ? opt["stage"] : "all";
    auto              save = [&](const char * name, const std::vector<float> & data, int64_t rows) {
        if (!out.empty()) npy_save(out + name, data, rows);
    };
    using clock = std::chrono::steady_clock;
    auto since  = [](clock::time_point t) { return std::chrono::duration<double>(clock::now() - t).count(); };

    yyjson_doc * doc = yyjson_read_file((dir + "request.json").c_str(), 0, nullptr, nullptr);
    if (!doc) {
        fprintf(stderr, "FATAL: cannot read %srequest.json\n", dir.c_str());
        return 2;
    }
    const uint64_t seed = yyjson_get_uint(yyjson_obj_get(yyjson_doc_get_root(doc), "seed"));
    yyjson_doc_free(doc);

    if (stage == "stream") {
        flash::Dit dit;
        flash::dit_load(&dit, opt["dit"].c_str());
        flash::AudioDecoder dec = {};
        flash::audio_decoder_load(&dec, opt["decoder"].c_str());
        const auto prompt_ids = npy_load(dir + "prompt_ids.npy").i, lyric_ids = npy_load(dir + "lyric_ids.npy").i;
        const auto tokens = npy_load(dir + "full_music_tokens.npy").i;
        flash::StreamAudio audio{ &dit, &dec, {}, flash::Timeline(16), nullptr, [] {}, nullptr };
        audio.base.prompt  = flash::dit_encode_text(&dit, dit.prompt, dit.prompt_embed, prompt_ids.data(), (int) prompt_ids.size());
        audio.base.lyric   = flash::dit_encode_text(&dit, dit.lyric, dit.lyric_embed, lyric_ids.data(), (int) lyric_ids.size());
        audio.base.seed    = seed;
        audio.base.sampler = "ab3";
        audio.base.steps   = 15;
        std::vector<float> stitched;
        auto t = clock::now();
        double first_audio = -1;
        audio.emit = [&](const std::vector<float> & samples) {
            if (first_audio < 0) first_audio = since(t);
            stitched.insert(stitched.end(), samples.begin(), samples.end());
        };
        std::string windows = "[";
        int count = 0;
        audio.on_window = [&](const flash::StreamWindow & w, const std::vector<float> & latent) {
            const int64_t start = audio.timeline.pcm_start(w);
            const auto    pcm   = flash::audio_decoder_decode(&dec, latent.data(), w.end - w.start, start, false);
            const std::string name = "window" + std::to_string(++count);
            save((name + ".npy").c_str(), latent, w.end - w.start);
            save((name + "_pcm.npy").c_str(), pcm, (int64_t) pcm.size() / 2);
            windows += std::string(count > 1 ? "," : "") + "{\"start\":" + std::to_string(w.start) + ",\"end\":" +
                       std::to_string(w.end) + ",\"overlap\":" + std::to_string(w.overlap) + ",\"redo\":" +
                       std::to_string(w.redo) + ",\"final\":" + (w.final ? "true" : "false") +
                       ",\"pcm_start\":" + std::to_string(start) + "}";
            if (opt.count("expected")) {
                gate(name.c_str(), latent, npy_load(expect + name + ".npy").f, 40, 0);
            }
        };
        std::vector<int32_t> music;
        for (int32_t token : tokens) {
            music.push_back(token);
            audio.feed(music, false);
        }
        audio.feed(music, true);
        const double total = since(t);
        save("stream_pcm.npy", stitched, (int64_t) stitched.size() / 2);
        if (!out.empty()) {
            FILE * file = fopen((out + "windows.json").c_str(), "wb");
            fprintf(file, "%s]\n", windows.c_str());
            fclose(file);
        }
        printf("stream windows=%d samples=%zu (tokens %zu x 1920) first_audio=%.2f s total=%.2f s\n", count,
               stitched.size() / 2, tokens.size(), first_audio, total);
        failures += stitched.size() / 2 != tokens.size() * 1920;
        if (opt.count("expected")) {
            double max_abs = 0;
            const double snr = snr_db(stitched, npy_load(expect + "stream_pcm.npy").f, &max_abs);
            printf("stream_pcm snr=%.2f dB max_abs=%.3g (reported, no bound)\n", snr, max_abs);
        }
        flash::audio_decoder_free(&dec);
        flash::dit_free(&dit);
    } else if (stage != "decoder") {
        flash::Dit dit;
        flash::dit_load(&dit, opt["dit"].c_str());
        // The text graphs are freed inside the encoder, so their placement is read from the hook.
        dit.on_text_graph = [&](const char * name, ggml_backend_sched_t sched, ggml_cgraph * graph) {
            placement(name, sched, graph, dit.backends);
        };
        const auto prompt_ids = npy_load(dir + "prompt_ids.npy").i, lyric_ids = npy_load(dir + "lyric_ids.npy").i;
        auto       t          = clock::now();
        flash::DitRequest base;
        base.prompt = flash::dit_encode_text(&dit, dit.prompt, dit.prompt_embed, prompt_ids.data(), (int) prompt_ids.size());
        base.lyric  = flash::dit_encode_text(&dit, dit.lyric, dit.lyric_embed, lyric_ids.data(), (int) lyric_ids.size());
        const double encode_seconds = since(t);
        // The scaled FP16 retry runs only when the first lyric encoding overflows; build it once
        // regardless so its placement is checked on every backend. Its output is not used.
        flash::dit_encode_text_once(&dit, dit.lyric, dit.lyric_embed, lyric_ids.data(), (int) lyric_ids.size(), true);
        gate("prompt_enc", base.prompt, npy_load(dir + "first_eval/prompt.npy").f, 0, encode_seconds);
        gate("lyric_enc", base.lyric, npy_load(dir + "first_eval/lyric.npy").f, 0, encode_seconds);
        base.seed         = seed;
        base.redo         = 0;
        base.full_context = false;

        // First velocity: one Euler step from t = 1 returns noise - velocity (upstream's --dump).
        flash::DitRequest one = base;
        one.music_tokens      = npy_load(dir + "window1_music_tokens.npy").i;
        one.sampler           = "euler";
        one.steps             = 1;
        t                     = clock::now();
        std::vector<float> first = flash::dit_generate(&dit, one);
        const double       first_seconds = since(t);
        const auto         noise = flash::dit_seeded_noise(768, seed);
        for (size_t i = 0; i < first.size(); i++) first[i] = noise[i] - first[i];
        placement("dit-768", dit.sched, dit.graph, dit.backends);
        gate("first_eval", first, npy_load(expect + "first_eval/velocity.npy").f, 60, first_seconds);
        save("first_velocity.npy", first, 768);

        flash::DitRequest w1 = base;
        w1.music_tokens      = one.music_tokens;
        w1.sampler           = "ab3";
        w1.steps             = 15;
        dit.evaluations      = 0;
        t                    = clock::now();
        const auto window1   = flash::dit_generate(&dit, w1);
        gate("window1", window1, npy_load(expect + "window1.npy").f, 40, since(t));
        save("window1.npy", window1, 768);

        flash::DitRequest w2 = w1;
        w2.music_tokens      = npy_load(dir + "window2_music_tokens.npy").i;
        w2.reference         = npy_load(dir + "overlap.npy").f;
        w2.redo              = 256;
        t                    = clock::now();
        const auto window2   = flash::dit_generate(&dit, w2);
        gate("window2", window2, npy_load(expect + "window2.npy").f, 40, since(t));
        save("window2.npy", window2, 768);

        flash::DitRequest full = w1;
        full.music_tokens      = npy_load(dir + "full_music_tokens.npy").i;
        full.noise             = npy_load(dir + "full_noise.npy").f;
        full.full_context      = true;
        t                      = clock::now();
        const auto latent      = flash::dit_generate(&dit, full);
        const double full_seconds = since(t);
        placement("dit-full", dit.sched, dit.graph, dit.backends);
        gate("full", latent, npy_load(expect + "full.npy").f, 40, full_seconds);
        save("full.npy", latent, (int64_t) full.music_tokens.size());
        printf("dit evaluations=%d backbone=%.3f s (%.4f s per evaluation)\n", dit.evaluations, dit.seconds_backbone,
               dit.seconds_backbone / std::max(dit.evaluations, 1));
        flash::dit_free(&dit);
    }

    if (stage != "dit" && stage != "stream") {
        // The decoder reads the oracle's latent so its gate is independent of the DiT's.
        flash::AudioDecoder dec = {};
        flash::audio_decoder_load(&dec, opt["decoder"].c_str());
        const Npy reference = npy_load(dir + "full.npy");
        auto      t         = clock::now();
        const auto pcm      = flash::audio_decoder_decode(&dec, reference.f.data(), (int) reference.shape[0], 0, false);
        const double decode_seconds = since(t);
        placement("decoder", dec.sched, dec.graph, dec.backends);
        gate("decoder", pcm, npy_load(expect + "pcm.npy").f, 60, decode_seconds);
        printf("decoder graph=%.3f s istft=%.3f s\n", dec.seconds_graph, dec.seconds_istft);
        save("pcm.npy", pcm, (int64_t) pcm.size() / 2);
        flash::audio_decoder_free(&dec);
    }

    printf("FLASH AUDIO PROBE: %s (%d failing)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
