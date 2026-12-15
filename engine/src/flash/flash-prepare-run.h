#pragma once
// flash/flash-prepare-run.h — `ace-train flash-prepare`: a labelled album folder -> Flash LM training
// songs in the corpus layout `flash-lm-train` reads (manifest.jsonl + tokens/<id>.npy, and the head's
// top 8 per frame in topk/<id>.ids.npy and topk/<id>.probs.npy for --soft).
//
//   ace-train flash-prepare --dataset <dataset.json or its folder> --out <dir>
//                           --mert <yue2-tok-*.gguf> --head <flash-token-head-*.gguf> [--ffmpeg <path>]
//
// The native port of prepare_album.py's select, stage, tokens and manifest steps (engine/tools/
// flash-encoder) for the LM only: no latents. Per song:
//
//   decode to 48 kHz stereo (WAV/MP3 natively, the rest through ffmpeg), cut to whole 1920-sample
//   frames and round to 16 bits, as stage's WAVs are; mono, 24 kHz, MERT with the head's blocks
//   tapped (yue2-tokenize --dump-mert-blocks); the Flash token head (flash-token-head.h); one token
//   per latent frame, the last repeated or the tail cut when MERT's T25 is one off.
//
// Songs come from the dataset's samples, in order, skipping excluded ones and ones with no caption;
// ids are a01, a02, ... Each manifest line carries the caption, lyrics and plan fields as select
// wrote them (bpm and time signature in Python's str() form), because the trainer rebuilds the
// prompt from them. A missing or undecodable audio file stops the run: a skipped song would move
// the held-out split, which is by id.

#include "audio-resample.h"
#include "hot-step-fsutf8.h"
#include "train/preprocess-io.h"
#include "train/yue2-preprocess-run.h"  // yp_read_native_48k / yp_read_ffmpeg
#include "yue2/yue2-mert.h"
#include "flash/flash-token-head.h"
#include "yyjson.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

struct FlashPrepareArgs {
    std::string dataset, out, mert, head, ffmpeg = "ffmpeg";
    int         seed = 1528;
};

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

static int flash_prepare_run(const FlashPrepareArgs & a) {
    if (!yue2_tok_tf32_disabled()) {
        fprintf(stderr, "[flash-prepare] REFUSING: NVIDIA_TF32_OVERRIDE is not \"0\" (MERT and the head were gated with TF32 off)\n");
        return 1;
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
    std::vector<Song> songs;
    size_t            i, n;
    yyjson_val *      s;
    yyjson_arr_foreach(arr, i, n, s) {
        const char * cap = yyjson_get_str(yyjson_obj_get(s, "caption"));
        const char * ap  = yyjson_get_str(yyjson_obj_get(s, "audio_path"));
        if (yyjson_get_bool(yyjson_obj_get(s, "excluded")) || !cap || !*cap || !ap || !*ap) continue;
        std::string audio = ap;
        if (!pm_file_exists(audio) && !base.empty() && pm_file_exists(base + "/" + audio)) audio = base + "/" + audio;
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

    static Yue2MertModel m;
    static FlashTokHead  head;
    std::string          err;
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
    const std::string tmp_wav = a.out + "/.decode.wav";
    Yue2MertEncGraph  g;
    std::string       manifest;
    const auto        t_run = std::chrono::steady_clock::now();
    double            audio_s = 0;
    int               rc = 0;
    for (const Song & song : songs) {
        const auto t0  = std::chrono::steady_clock::now();
        const std::string ext = pm_ext_of(song.audio);
        int     T48 = 0;
        float * planar = nullptr;
        if (ext == ".wav" || ext == ".mp3") {
            planar = yp_read_native_48k(song.audio, &T48);
        } else {
            planar = yp_read_ffmpeg(a.ffmpeg, song.audio, tmp_wav, 48000, &T48, &err);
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
        for (size_t t = 0; t < mono.size(); t++) mono[t] = 0.5f * (q16(planar[t]) + q16(planar[T48 + t]));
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
        std::string       language = lang && *lang ? lang : "english";
        if (language == "english") language = "en";
        yyjson_mut_obj_add_strcpy(md, o, "id", song.id.c_str());
        yyjson_mut_obj_add_strcpy(md, o, "caption", caption.c_str());
        yyjson_mut_obj_add_strcpy(md, o, "lyrics", lyr ? lyr : "");
        yyjson_mut_obj_add_strcpy(md, o, "plan_caption", caption.c_str());
        yyjson_mut_obj_add_strcpy(md, o, "plan_language", language.c_str());
        yyjson_mut_obj_add_strcpy(md, o, "plan_bpm", flash_prepare_pystr(yyjson_obj_get(song.s, "bpm")).c_str());
        yyjson_mut_obj_add_strcpy(md, o, "plan_key", key ? key : "");
        yyjson_mut_obj_add_strcpy(md, o, "plan_timesig", flash_prepare_pystr(yyjson_obj_get(song.s, "timesignature")).c_str());
        yyjson_mut_obj_add_real(md, o, "plan_duration", yyjson_get_num(yyjson_obj_get(song.s, "duration")));
        yyjson_mut_obj_add_strcpy(md, o, "audio", song.audio.c_str());
        yyjson_mut_obj_add_strcpy(md, o, "tokens", ("tokens/" + song.id + ".npy").c_str());
        yyjson_mut_obj_add_int(md, o, "n_tokens", frames);
        yyjson_mut_obj_add_strcpy(md, o, "topk_ids", ("topk/" + song.id + ".ids.npy").c_str());
        yyjson_mut_obj_add_strcpy(md, o, "topk_probs", ("topk/" + song.id + ".probs.npy").c_str());
        yyjson_mut_obj_add_int(md, o, "seed", a.seed + (int) (&song - songs.data()));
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
