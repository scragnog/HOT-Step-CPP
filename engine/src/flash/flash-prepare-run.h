#pragma once
// flash/flash-prepare-run.h — `ace-train flash-prepare`: a labelled album folder -> Flash LM training
// songs in the corpus layout `flash-lm-train` reads (manifest.jsonl + tokens/<id>.npy, and the head's
// top 8 per frame in topk/<id>.ids.npy and topk/<id>.probs.npy for --soft). An optional registry
// encoder also writes the stereo song's DiT target in latents/<id>.npy. The encoder GGUF's architecture
// picks the port: Roman V2 (flash-spec-encoder.h) or MS2 (flash-ms2-encoder.h), which needs the Flash
// decoder (--decoder) for its bass patch and never falls back to Roman.
//
//   ace-train flash-prepare --dataset <dataset.json or its folder> --out <dir>
//                           --mert <yue2-tok-*.gguf> --head <flash-token-head-*.gguf> [--ffmpeg <path>]
//                           [--latent-encoder <id> --model-registry <json> --models <dir>
//                            [--decoder <flash-decoder.gguf>] [--no-bass-patch]]
//                           [--plan-lm <flash-lm.gguf> [--plan-depth 2]]
//
// The native port of prepare_album.py's select, stage, tokens and manifest steps (engine/tools/
// flash-encoder). Per song:
//
//   decode to 48 kHz stereo (WAV/MP3 natively, the rest through ffmpeg), cut to whole 1920-sample
//   frames and round to 16 bits, as stage's WAVs are; mono, 24 kHz, MERT with the head's blocks
//   tapped (yue2-tokenize --dump-mert-blocks); the Flash token head (flash-token-head.h); one token
//   per latent frame, the last repeated or the tail cut when MERT's T25 is one off.
//
// Songs come from the dataset's samples, in order, skipping excluded ones and ones with no caption;
// ids are a01, a02, ... Each manifest line carries the caption, lyrics and plan fields as select
// wrote them (bpm and time signature in Python's str() form), because the trainer rebuilds the
// prompt from them. A row's `abc` score (the server writes the song's ABC sidecar there) is copied
// as it is, and flash-lm-train trains with and on it. A missing or undecodable audio file stops
// the run: a skipped song would move the held-out split, which is by id. A relative audio_path is the dataset folder's. --out must not
// exist yet. ffmpeg runs from an argument vector, never through a shell.
//
// --plan-lm: the base Flash LM writes each song's plan with the code generation runs
// (SongPipeline::write_plan), under the chat prompt the trainer rebuilds (use_abc: false), with
// the dataset's bpm, duration, key and time signature given (a blank one is not) and its own
// caption and language. Plan sampling as generation's defaults, no adapter, the song's manifest
// seed. The manifest keeps the plan verbatim in plan_text, which flash-lm-train puts in front of
// the music, and its parsed fields in plan_*; the DiT trainer reads plan_caption. All plans are
// written and the LM freed before MERT and the head load. A song the LM cannot plan in five
// attempts stops the run, as a missing audio file does.

#include "audio-resample.h"
#include "hot-step-fsutf8.h"
#include "train/preprocess-io.h"
#include "train/yue2-preprocess-run.h"  // yp_read_native_48k, audio_io_read_wav_buf
#include "yue2/yue2-mert.h"
#include "flash/flash-token-head.h"
#include "flash/flash-spec-encoder.h"
#include "flash/flash-ms2-encoder.h"
#include "flash/flash-pipeline.h"
#include "yyjson.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>
#ifndef _WIN32
#    include <spawn.h>
#    include <sys/wait.h>
extern char ** environ;
#endif

struct FlashPrepareArgs {
    std::string dataset, out, mert, head, ffmpeg = "ffmpeg";
    std::string latent_encoder, model_registry, models, decoder;
    bool        no_bass_patch = false;  // MS2 trunk only, for parity checks
    std::string plan_lm;
    int         plan_depth = 2;
    int         seed = 1528;
};

static std::string flash_prepare_latent_encoder_path(const FlashPrepareArgs & a, std::string & err) {
    std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)> doc(
        yyjson_read_file(a.model_registry.c_str(), 0, nullptr, nullptr), yyjson_doc_free);
    auto * files = doc ? yyjson_obj_get(yyjson_doc_get_root(doc.get()), "files") : nullptr;
    if (!yyjson_is_arr(files)) {
        err = "cannot read files[] from model registry: " + a.model_registry;
        return {};
    }
    size_t i, n;
    yyjson_val * entry;
    yyjson_arr_foreach(files, i, n, entry) {
        if (!yyjson_equals_str(yyjson_obj_get(entry, "id"), a.latent_encoder.c_str())) continue;
        const char * filename = yyjson_get_str(yyjson_obj_get(entry, "filename"));
        const char * subdir = yyjson_get_str(yyjson_obj_get(entry, "subdir"));
        if (!yyjson_equals_str(yyjson_obj_get(entry, "role"), "flash") ||
            !yyjson_equals_str(yyjson_obj_get(entry, "variant"), "latent-encoder") || !filename || !*filename) {
            err = "registry entry is not a Flash latent encoder: " + a.latent_encoder;
            return {};
        }
        const auto file = std::filesystem::u8path(filename);
        const auto folder = std::filesystem::u8path(subdir ? subdir : "");
        if (file.filename() != file || file.extension() != ".gguf" ||
            folder.filename() != folder || folder == "." || folder == "..") {
            err = "invalid latent encoder install path for registry ID: " + a.latent_encoder;
            return {};
        }
        const auto path = (std::filesystem::u8path(a.models) / folder / file).u8string();
        if (pm_file_exists(path)) return path;
        err = "install latent encoder " + a.latent_encoder + " first: " + path;
        return {};
    }
    err = "unknown latent encoder registry ID: " + a.latent_encoder;
    return {};
}

// general.architecture of a GGUF, empty when it cannot be read.
static std::string flash_prepare_gguf_arch(const std::string & path) {
    gguf_context * g = gguf_init_from_file(path.c_str(), { /*no_alloc=*/true, /*ctx=*/nullptr });
    if (!g) return {};
    const int64_t key = gguf_find_key(g, "general.architecture");
    std::string arch = key >= 0 && gguf_get_kv_type(g, key) == GGUF_TYPE_STRING ? gguf_get_val_str(g, key) : "";
    gguf_free(g);
    return arch;
}

// Python's str(x or "") of a JSON value: strings as they are, integers bare, floats with a ".0"
// when integral (repr), falsy values empty.
static std::string flash_prepare_pystr(yyjson_val * v) {
    char buf[64];
    if (yyjson_is_str(v)) return yyjson_get_str(v);
    if (yyjson_is_int(v) && yyjson_get_sint(v)) {
        snprintf(buf, sizeof(buf), "%lld", (long long) yyjson_get_sint(v));
        return buf;
    }
    if (yyjson_is_real(v) && yyjson_get_real(v) != 0.0) {
        const double d = yyjson_get_real(v);
        if (d == std::floor(d) && std::fabs(d) < 1e16) {
            snprintf(buf, sizeof(buf), "%.1f", d);
            return buf;
        }
        for (int p = 1; p <= 17; p++) {
            snprintf(buf, sizeof(buf), "%.*g", p, d);
            if (strtod(buf, nullptr) == d) break;
        }
        return buf;
    }
    return "";
}

// A C-order .npy of `rows` x `cols` (cols 0: one dimension) 4-byte values, dtype "<i4" or "<f4".
static bool flash_prepare_write_npy(const std::string & path, const char * descr, size_t rows, size_t cols, const void * data) {
    std::string h = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': (" + std::to_string(rows) +
                    (cols ? ", " + std::to_string(cols) + ")" : ",)") + ", }";
    while ((10 + h.size() + 1) % 64) h += ' ';
    h += '\n';
    std::string bytes = std::string("\x93NUMPY\x01\x00", 8);
    bytes += (char) (h.size() & 255);
    bytes += (char) (h.size() >> 8);
    bytes += h;
    bytes.append((const char *) data, rows * std::max<size_t>(cols, 1) * 4);
    return pm_write_atomic(path, bytes);
}

// Run a program with an argument vector, no shell in between, so nothing in a dataset's file names is
// ever parsed as a command. Returns its exit code, -1 when it cannot start.
static int flash_prepare_spawn(const std::vector<std::string> & args) {
#ifdef _WIN32
    // One command line in the quoting the MSVC runtime's argv parser undoes (ffmpeg's included).
    std::wstring line;
    for (const std::string & a8 : args) {
        const std::wstring a = hs_widen(a8);
        line += line.empty() ? L"\"" : L" \"";
        size_t bs = 0;
        for (wchar_t c : a) {
            if (c == L'\\') {
                bs++;
                continue;
            }
            line.append(c == L'"' ? bs * 2 + 1 : bs, L'\\');
            line += c;
            bs = 0;
        }
        line.append(bs * 2, L'\\');
        line += L'"';
    }
    STARTUPINFOW        si = { sizeof(si) };
    PROCESS_INFORMATION pi = {};
    if (!CreateProcessW(nullptr, line.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi)) {
        return -1;
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return (int) code;
#else
    std::vector<char *> argv;
    for (const std::string & a : args) argv.push_back(const_cast<char *>(a.c_str()));
    argv.push_back(nullptr);
    pid_t pid = 0;
    int   st  = 0;
    if (posix_spawnp(&pid, argv[0], nullptr, nullptr, argv.data(), environ) != 0 || waitpid(pid, &st, 0) != pid) {
        return -1;
    }
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
#endif
}

// Anything ffmpeg reads -> planar 48 kHz stereo, through a float WAV in `tmp_wav`. "file:" keeps a name
// that looks like a protocol ("concat:...") or an option a plain file.
static float * flash_prepare_ffmpeg(const std::string & ffmpeg, const std::string & src, const std::string & tmp_wav,
                                    int * T48, std::string * err) {
    const int rc = flash_prepare_spawn({ ffmpeg, "-y", "-v", "error", "-i", "file:" + src, "-ac", "2", "-ar", "48000",
                                         "-c:a", "pcm_f32le", "-f", "wav", "file:" + tmp_wav });
    std::string bytes;
    if (FILE * f = rc == 0 ? hs_fopen(tmp_wav, "rb") : nullptr) {
        char buf[1 << 16];
        for (size_t got; (got = fread(buf, 1, sizeof(buf), f)) > 0;) bytes.append(buf, got);
        fclose(f);
    }
    if (rc != 0 || bytes.empty()) {
        *err = rc == -1 ? "cannot start " + ffmpeg : "ffmpeg exit " + std::to_string(rc);
        return nullptr;
    }
    int     sr     = 0;
    float * planar = audio_io_read_wav_buf((const uint8_t *) bytes.data(), bytes.size(), T48, &sr);
    if (planar && sr != 48000) {
        free(planar);
        planar = nullptr;
    }
    if (!planar) *err = "cannot read ffmpeg's 48 kHz output";
    return planar;
}

static int flash_prepare_run(const FlashPrepareArgs & a) {
    if (!yue2_tok_tf32_disabled()) {
        fprintf(stderr, "[flash-prepare] REFUSING: NVIDIA_TF32_OVERRIDE is not \"0\" (MERT and the head were gated with TF32 off)\n");
        return 1;
    }
    std::string err, encoder_path;
    bool        ms2 = false;
    if (!a.latent_encoder.empty()) {
        encoder_path = flash_prepare_latent_encoder_path(a, err);
        if (encoder_path.empty()) {
            fprintf(stderr, "[flash-prepare] %s\n", err.c_str());
            return 1;
        }
        const std::string arch = flash_prepare_gguf_arch(encoder_path);
        ms2 = arch == "flash-ms2-encoder";
        if (!ms2 && arch != "flash-spec-encoder") {
            fprintf(stderr, "[flash-prepare] cannot use latent encoder %s: unsupported architecture \"%s\"\n", encoder_path.c_str(), arch.c_str());
            return 1;
        }
        if (ms2 && (a.decoder.empty() || !pm_file_exists(a.decoder))) {
            fprintf(stderr, "[flash-prepare] MS2 needs the Flash decoder, install flash-decoder-f16 (decoder not found: %s)\n",
                    a.decoder.empty() ? "no --decoder given" : a.decoder.c_str());
            return 1;
        }
        // audio_decoder_load exits on a file it cannot read, so the header is checked before --out is claimed.
        if (ms2 && flash_prepare_gguf_arch(a.decoder) != "ace-music-flash-audio-decoder") {
            fprintf(stderr, "[flash-prepare] cannot use %s as the Flash decoder: not a Flash decoder GGUF; install flash-decoder-f16\n",
                    a.decoder.c_str());
            return 1;
        }
        if (!ms2 && a.no_bass_patch) {
            fprintf(stderr, "[flash-prepare] cannot use --no-bass-patch: only the MS2 encoder has a bass patch\n");
            return 1;
        }
    }
    std::string dataset = a.dataset;
    std::error_code ec;
    if (std::filesystem::is_directory(std::filesystem::u8path(dataset), ec)) dataset += "/dataset.json";
    yyjson_read_err rerr = {};
    yyjson_doc *    doc  = yyjson_read_file(dataset.c_str(), 0, nullptr, &rerr);
    yyjson_val *    arr  = doc ? yyjson_obj_get(yyjson_doc_get_root(doc), "samples") : nullptr;
    if (!yyjson_is_arr(arr)) {
        fprintf(stderr, "[flash-prepare] %s: %s\n", dataset.c_str(), doc ? "no samples[] array" : rerr.msg);
        yyjson_doc_free(doc);
        return 1;
    }
    const std::string base = dataset.substr(0, dataset.find_last_of("/\\") == std::string::npos ? 0 : dataset.find_last_of("/\\"));

    struct Song { std::string id, audio; yyjson_val * s; };
    int rc = 0;
    std::vector<Song> songs;
    size_t            i, n;
    yyjson_val *      s;
    yyjson_arr_foreach(arr, i, n, s) {
        const char * cap = yyjson_get_str(yyjson_obj_get(s, "caption"));
        const char * ap  = yyjson_get_str(yyjson_obj_get(s, "audio_path"));
        if (yyjson_get_bool(yyjson_obj_get(s, "excluded")) || !cap || !*cap || !ap || !*ap) continue;
        // A relative path is the dataset folder's, never the working directory's.
        std::string audio = ap;
        if (!std::filesystem::u8path(audio).has_root_path() && !base.empty()) audio = base + "/" + audio;
        if (!pm_file_exists(audio)) {
            fprintf(stderr, "[flash-prepare] audio not found: %s\n", ap);
            yyjson_doc_free(doc);
            return 1;
        }
        songs.push_back({ "", audio, s });
    }
    if (songs.empty()) {
        fprintf(stderr, "[flash-prepare] %s: no usable samples (each needs audio_path and a caption)\n", dataset.c_str());
        yyjson_doc_free(doc);
        return 1;
    }
    const int width = std::max(2, (int) std::to_string(songs.size()).size());
    for (size_t k = 0; k < songs.size(); k++) {
        char id[32];
        snprintf(id, sizeof(id), "a%0*zu", width, k + 1);
        songs[k].id = id;
    }
    // Claim --out with one directory create, as flash-lm-train does: a run never writes into a folder
    // another run (or an earlier, published one) owns, so tokens and manifest always come from one run.
    {
        std::string out = a.out;
        while (out.size() > 1 && (out.back() == '/' || out.back() == '\\') && out[out.size() - 2] != ':') out.pop_back();
        const std::filesystem::path p = std::filesystem::u8path(out);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path(), ec);
        if (!std::filesystem::create_directory(p, ec)) {
            fprintf(stderr, "[flash-prepare] %s already exists or cannot be created; give each run a new --out\n", a.out.c_str());
            yyjson_doc_free(doc);
            return 1;
        }
    }

    // --plan-lm: every plan first, then the LM goes before MERT and the head load.
    std::vector<std::string> plan_texts(songs.size());
    std::vector<flash::Plan> plans(songs.size());
    if (!a.plan_lm.empty()) {
        const char * raw_trigger = yyjson_get_str(yyjson_obj_get(yyjson_doc_get_root(doc), "trigger"));
        const std::string trigger = raw_trigger ? raw_trigger : "";
        FlashTokenizer tokenizer;
        if (!flash_tokenizer_load(&tokenizer, a.plan_lm.c_str())) {
            fprintf(stderr, "[flash-prepare] cannot read the tokenizer of %s\n", a.plan_lm.c_str());
            yyjson_doc_free(doc);
            return 1;
        }
        std::atomic<bool>   cancel{ false };
        flash::SongPipeline pipeline(tokenizer, cancel, [](flash::Stage, int, int) {});
        FlashLM             lm{};
        // The chat prompt is cut at 4,096 code points; generation reserves the same for it.
        if (!flash_lm_load(&lm, a.plan_lm.c_str(), (int) GGML_PAD(flash::plan_limit + 4608, 256), a.plan_depth)) {
            fprintf(stderr, "[flash-prepare] cannot load the plan LM %s\n", a.plan_lm.c_str());
            yyjson_doc_free(doc);
            return 1;
        }
        const auto planner = pipeline.plan_recipe(flash::Request{}.plan_sampling);
        for (size_t k = 0; k < songs.size() && !rc; k++) {
            yyjson_val * row = songs[k].s;
            std::map<std::string, std::string> given;
            const auto give = [&](const char * field, const std::string & v) {
                if (!v.empty()) given[field] = v;
            };
            const char * key = yyjson_get_str(yyjson_obj_get(row, "keyscale"));
            const double seconds = yyjson_get_num(yyjson_obj_get(row, "duration"));
            give("bpm", flash_prepare_pystr(yyjson_obj_get(row, "bpm")));
            give("duration", seconds > 0 ? flash::duration_text(seconds) : "");
            give("keyscale", key ? key : "");
            give("timesignature", flash_prepare_pystr(yyjson_obj_get(row, "timesignature")));
            const char * lyr = yyjson_get_str(yyjson_obj_get(row, "lyrics"));
            const auto   t0  = std::chrono::steady_clock::now();
            try {
                std::map<std::string, flash::PlanField> fields;
                plan_texts[k] = pipeline.write_plan(
                    lm, flash::chat_prompt(yyjson_get_str(yyjson_obj_get(row, "caption")), lyr ? lyr : "", false), planner,
                    given, (uint64_t) (a.seed + (int) k), fields, plans[k], /*compose_rule=*/false);
                auto & caption = plans[k].caption;
                if (!trigger.empty() && caption != trigger && caption.compare(0, trigger.size() + 2, trigger + ", ") != 0) {
                    caption = caption.empty() ? trigger : trigger + ", " + caption;
                    flash::replace_plan_caption(plan_texts[k], fields, caption);
                }
            } catch (const std::exception & e) {
                fprintf(stderr, "[flash-prepare] %s: plan failed: %s\n", songs[k].id.c_str(), e.what());
                rc = 1;
                break;
            }
            fprintf(stderr, "[flash-prepare] plan %s: %zu-char caption, language \"%s\", %d given, %.1f s\n",
                    songs[k].id.c_str(), plans[k].caption.size(), plans[k].language.c_str(), (int) given.size(),
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        flash_lm_free(&lm);
        if (rc) {
            yyjson_doc_free(doc);
            return rc;
        }
    }

    static Yue2MertModel m;
    static FlashTokHead  head;
    // MS2 borrows the decoder's weights; the guard outlives the encoder, so the decoder is freed last.
    struct DecoderGuard {
        flash::AudioDecoder m{};
        bool                loaded = false;
        ~DecoderGuard() { if (loaded) flash::audio_decoder_free(&m); }
    } decoder;
    flash::SpecEncoder encoder;
    flash::Ms2Encoder  ms2_encoder;
    if (ms2) {
        flash::audio_decoder_load(&decoder.m, a.decoder.c_str());
        decoder.loaded = true;
    }
    if (!encoder_path.empty() &&
        !(ms2 ? ms2_encoder.load(encoder_path, &decoder.m, err) : encoder.load(encoder_path, err))) {
        fprintf(stderr, "[flash-prepare] cannot load the latent encoder: %s\n", err.c_str());
        yyjson_doc_free(doc);
        return 1;
    }
    if (!yue2_mert_load(&m, a.mert, /*want_blocks=*/true, &err) || !flash_tok_head_load(a.head, &head, &err)) {
        fprintf(stderr, "[flash-prepare] %s\n", err.c_str());
        yyjson_doc_free(doc);
        return 1;
    }
    Yue2MertEncodeOptions opt;
    opt.taps_head_input = true;
    for (int b : head.blocks) {
        if (b < 0 || b > (int) m.w.blk.size() - 1) {
            fprintf(stderr, "[flash-prepare] the head reads MERT block %d; the model has %zu\n", b, m.w.blk.size());
            return 1;
        }
        if (b != 20) opt.tap_blocks.push_back(b);  // block 20 is the head-input features themselves
    }
    pm_mkdir_p(a.out + "/tokens");
    pm_mkdir_p(a.out + "/topk");
    if (!encoder_path.empty() && !pm_mkdir_p(a.out + "/latents")) {
        fprintf(stderr, "[flash-prepare] cannot create %s/latents\n", a.out.c_str());
        yyjson_doc_free(doc);
        return 1;
    }
    const std::string tmp_wav = a.out + "/.decode.wav";
    Yue2MertEncGraph  g;
    std::string       manifest;
    const auto        t_run = std::chrono::steady_clock::now();
    double            audio_s = 0;
    for (const Song & song : songs) {
        const auto t0  = std::chrono::steady_clock::now();
        const std::string ext = pm_ext_of(song.audio);
        int     T48 = 0;
        float * planar = nullptr;
        if (ext == ".wav" || ext == ".mp3") {
            planar = yp_read_native_48k(song.audio, &T48);
        } else {
            planar = flash_prepare_ffmpeg(a.ffmpeg, song.audio, tmp_wav, &T48, &err);
        }
        const int64_t frames = T48 / 1920;
        if (!planar || frames < 1) {
            fprintf(stderr, "[flash-prepare] %s: cannot decode %s %s\n", song.id.c_str(), song.audio.c_str(), err.c_str());
            free(planar);
            rc = 1;
            break;
        }
        // stage's WAV: whole frames, 16 bits (round half to even, as torch.round).
        std::vector<float> mono((size_t) (frames * 1920));
        auto q16 = [](float x) { return (float) std::nearbyint(std::min(std::max(x, -1.0f), 32767.0f / 32768) * 32768) / 32768; };
        for (size_t t = 0; t < mono.size(); t++) {
            const float l = q16(planar[t]), r = q16(planar[T48 + t]);
            mono[t] = 0.5f * (l + r);
            planar[t] = l;
            planar[T48 + t] = r;
        }
        const std::string latent_file = "latents/" + song.id + ".npy";
        if (!encoder_path.empty()) {
            std::vector<float> latent;
            const bool encoded = ms2 ? ms2_encoder.encode(planar, planar + T48, (int) frames, latent, err, !a.no_bass_patch)
                                     : encoder.encode(planar, planar + T48, (int) frames, latent, err);
            if (!encoded ||
                !flash_prepare_write_npy(a.out + "/" + latent_file, "<f4", (size_t) frames, encoder.channels, latent.data())) {
                fprintf(stderr, "[flash-prepare] %s: latent encode or write failed: %s\n", song.id.c_str(), err.c_str());
                free(planar);
                rc = 1;
                break;
            }
        }
        free(planar);
        int     n24 = 0;
        float * r   = audio_resample(mono.data(), (int) mono.size(), 48000, (int) m.cfg.sample_rate, 1, &n24);
        Yue2MertEncodeResult res;
        const bool ok = r && n24 > 0 && yue2_mert_encode(m, &g, r, n24, opt, &res, &err);
        free(r);
        if (!ok || std::llabs(res.T25 - frames) > 1) {
            fprintf(stderr, "[flash-prepare] %s: MERT failed: %s\n", song.id.c_str(),
                    ok ? ("T25 " + std::to_string(res.T25) + " for " + std::to_string(frames) + " frames").c_str() : err.c_str());
            rc = 1;
            break;
        }
        std::vector<const float *> feats;
        for (size_t b = 0, t = 0; b < head.blocks.size(); b++) {
            feats.push_back(head.blocks[b] == 20 ? res.feat.data() : res.taps[t++].data());
        }
        constexpr int64_t    K = 8;  // top-k for flash-lm-train --soft, as prepare_album.py tokens --topk 8
        std::vector<int32_t> ids;
        std::vector<float>   probs;
        if (!flash_tok_head_predict(&head, feats, res.T25, K, &ids, &probs, &err)) {
            fprintf(stderr, "[flash-prepare] %s: head: %s\n", song.id.c_str(), err.c_str());
            rc = 1;
            break;
        }
        // One row per latent frame, the last repeated or the tail cut (prepare_album.tokens).
        ids.resize((size_t) (frames * K), 0);
        probs.resize((size_t) (frames * K), 0.0f);
        for (int64_t t = res.T25; t < frames; t++) {
            std::copy_n(ids.begin() + (res.T25 - 1) * K, K, ids.begin() + t * K);
            std::copy_n(probs.begin() + (res.T25 - 1) * K, K, probs.begin() + t * K);
        }
        std::vector<int32_t> tok((size_t) frames);
        for (int64_t t = 0; t < frames; t++) tok[(size_t) t] = ids[(size_t) (t * K)];
        if (!flash_prepare_write_npy(a.out + "/tokens/" + song.id + ".npy", "<i4", tok.size(), 0, tok.data()) ||
            !flash_prepare_write_npy(a.out + "/topk/" + song.id + ".ids.npy", "<i4", (size_t) frames, K, ids.data()) ||
            !flash_prepare_write_npy(a.out + "/topk/" + song.id + ".probs.npy", "<f4", (size_t) frames, K, probs.data())) {
            fprintf(stderr, "[flash-prepare] cannot write the token files of %s under %s\n", song.id.c_str(), a.out.c_str());
            rc = 1;
            break;
        }

        // The manifest line, field for field as select + manifest wrote it.
        yyjson_mut_doc * md = yyjson_mut_doc_new(nullptr);
        yyjson_mut_val * o  = yyjson_mut_obj(md);
        yyjson_mut_doc_set_root(md, o);
        const std::string caption = yyjson_get_str(yyjson_obj_get(song.s, "caption"));
        const char *      lyr     = yyjson_get_str(yyjson_obj_get(song.s, "lyrics"));
        const char *      key     = yyjson_get_str(yyjson_obj_get(song.s, "keyscale"));
        const char *      lang    = yyjson_get_str(yyjson_obj_get(song.s, "language"));
        std::string       language = lang ? lang : "english";
        if (language == "english") language = "en";
        yyjson_mut_obj_add_strcpy(md, o, "id", song.id.c_str());
        yyjson_mut_obj_add_strcpy(md, o, "caption", caption.c_str());
        yyjson_mut_obj_add_strcpy(md, o, "lyrics", lyr ? lyr : "");
        const size_t k = (size_t) (&song - songs.data());
        if (!plan_texts[k].empty()) {
            const flash::Plan & p = plans[k];
            yyjson_mut_obj_add_strcpy(md, o, "plan_text", plan_texts[k].c_str());
            yyjson_mut_obj_add_strcpy(md, o, "plan_caption", p.caption.c_str());
            yyjson_mut_obj_add_strcpy(md, o, "plan_language", p.language.c_str());
            yyjson_mut_obj_add_strcpy(md, o, "plan_bpm", p.bpm.c_str());
            yyjson_mut_obj_add_strcpy(md, o, "plan_key", p.key.c_str());
            yyjson_mut_obj_add_strcpy(md, o, "plan_timesig", p.metre.c_str());
            yyjson_mut_obj_add_real(md, o, "plan_duration", p.duration);
        } else {
            yyjson_mut_obj_add_strcpy(md, o, "plan_caption", caption.c_str());
            yyjson_mut_obj_add_strcpy(md, o, "plan_language", language.c_str());
            yyjson_mut_obj_add_strcpy(md, o, "plan_bpm", flash_prepare_pystr(yyjson_obj_get(song.s, "bpm")).c_str());
            yyjson_mut_obj_add_strcpy(md, o, "plan_key", key ? key : "");
            yyjson_mut_obj_add_strcpy(md, o, "plan_timesig", flash_prepare_pystr(yyjson_obj_get(song.s, "timesignature")).c_str());
            yyjson_mut_obj_add_real(md, o, "plan_duration", yyjson_get_num(yyjson_obj_get(song.s, "duration")));
        }
        // The dataset's score, as the trainer puts it between <abc> and </abc>; none, none.
        const char * abc = yyjson_get_str(yyjson_obj_get(song.s, "abc"));
        if (abc && *abc) yyjson_mut_obj_add_strcpy(md, o, "abc", abc);
        yyjson_mut_obj_add_strcpy(md, o, "audio", song.audio.c_str());
        yyjson_mut_obj_add_strcpy(md, o, "tokens", ("tokens/" + song.id + ".npy").c_str());
        yyjson_mut_obj_add_int(md, o, "n_tokens", frames);
        yyjson_mut_obj_add_strcpy(md, o, "topk_ids", ("topk/" + song.id + ".ids.npy").c_str());
        yyjson_mut_obj_add_strcpy(md, o, "topk_probs", ("topk/" + song.id + ".probs.npy").c_str());
        if (!encoder_path.empty()) {
            yyjson_mut_obj_add_strcpy(md, o, "latents", latent_file.c_str());
            yyjson_mut_obj_add_strcpy(md, o, "latent_encoder", a.latent_encoder.c_str());
        }
        yyjson_mut_obj_add_int(md, o, "seed", a.seed + (int) k);
        char * line = yyjson_mut_write(md, 0, nullptr);
        manifest += std::string(line) + "\n";
        free(line);
        yyjson_mut_doc_free(md);

        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        audio_s += frames / 25.0;
        fprintf(stderr, "[flash-prepare] %s %lld tokens (MERT %lld) %.1f s audio in %.1f s\n", song.id.c_str(),
                (long long) frames, (long long) res.T25, frames / 25.0, ms / 1000);
    }
    hs_remove(tmp_wav);
    yue2_mert_enc_graph_free(&g);
    flash_tok_head_free(&head);
    yue2_mert_free(&m);
    yyjson_doc_free(doc);
    if (rc) return rc;
    if (!pm_write_atomic(a.out + "/manifest.jsonl", manifest)) {
        fprintf(stderr, "[flash-prepare] cannot write %s/manifest.jsonl\n", a.out.c_str());
        return 1;
    }
    fprintf(stderr, "[flash-prepare] %zu songs, %.1f min of audio in %.1f s -> %s/manifest.jsonl\n", songs.size(), audio_s / 60,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_run).count(), a.out.c_str());
    return 0;
}
