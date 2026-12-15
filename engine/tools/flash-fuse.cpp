// flash-fuse: Flash music tokens from the token head and the base LM together.
//
// The head reads audio and proposes its top-k ids per frame (manifest topk_ids / topk_probs, as
// prepare_album.py tokens writes them). The base LM reads the song's prompt (the music prefix
// flash-lm-train rebuilds) and then its own earlier picks. Each frame takes the candidate with the
// best  wh * log p_head + wl * logit_LM  and feeds it back, so the LM sees fused context only.
// wl 0 reproduces the head's top pick; wh 0 is the LM alone re-ranking the head's candidates.
//
// Usage: flash-fuse --lm <lm.gguf> --dir <manifest dir> --out <dir> [--k 16] [--wh 1] [--wl 1]
//                   [--depth 2] [--out-k 8] [--limit 0]
// Writes <out>/tokens/<id>.npy (the picks), <out>/topk/<id>.{ids,probs}.npy (the fused posterior's
// top --out-k over the candidates, column 0 = the pick, for flash-lm-train --soft),
// <out>/manifest.jsonl (the input lines, paths renamed to those files) and <out>/fuse.json.
// The manifest's own tokens are the reference every agreement count is scored against: the true
// tokens for corpus songs, the head's top pick for an album.

#include "../src/train/flash-lm-train-run.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static bool write_npy(const fs::path & path, const char * descr, size_t rows, size_t cols, const void * data,
                      size_t bytes) {
    const std::string dims = cols ? std::to_string(rows) + ", " + std::to_string(cols) : std::to_string(rows) + ",";
    std::string header = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': (" + dims + "), }";
    while ((10 + header.size() + 1) % 64) header += ' ';
    header += '\n';
    const uint16_t length = (uint16_t) header.size();
    std::ofstream  file(path, std::ios::binary);
    file.write("\x93NUMPY\x01\x00", 8);
    file.write((const char *) &length, 2);
    file.write(header.data(), header.size());
    file.write((const char *) data, bytes);
    return (bool) file;
}

struct FuseSong {
    std::string          id, line;  // line: the manifest JSON, for the output manifest
    std::vector<int>     prefix;
    std::vector<int32_t> ref, cand;  // ref [T]; cand [T, K] music ids
    std::vector<float>   prob;       // [T, K]
    int                  K = 0;
};

int main(int argc, char ** argv) {
    std::string lm, dir, out;
    int         k = 16, depth = 2, out_k = 8, limit = 0;
    float       wh = 1.0f, wl = 1.0f;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (i + 1 >= argc) {
            fprintf(stderr, "flash-fuse: %s needs a value\n", a.c_str());
            return 2;
        }
        const char * v = argv[++i];
        if (a == "--lm") lm = v;
        else if (a == "--dir") dir = v;
        else if (a == "--out") out = v;
        else if (a == "--k") k = atoi(v);
        else if (a == "--wh") wh = (float) atof(v);
        else if (a == "--wl") wl = (float) atof(v);
        else if (a == "--depth") depth = atoi(v);
        else if (a == "--out-k") out_k = atoi(v);
        else if (a == "--limit") limit = atoi(v);
        else {
            fprintf(stderr, "flash-fuse: unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (lm.empty() || dir.empty() || out.empty() || k < 1 || out_k < 1 || out_k > k) {
        fprintf(stderr, "usage: flash-fuse --lm <lm.gguf> --dir <manifest dir> --out <dir> [--k 16] [--wh 1] [--wl 1]\n"
                        "                  [--depth 2] [--out-k 8] [--limit 0]\n");
        return 2;
    }
    std::error_code ec;
    if (!fs::create_directories(fs::path(out) / "tokens", ec) || !fs::create_directories(fs::path(out) / "topk", ec)) {
        fprintf(stderr, "flash-fuse: %s already exists or cannot be created; give each run a new --out\n", out.c_str());
        return 1;
    }

    FlashTokenizer tok;
    if (!flash_tokenizer_load(&tok, lm.c_str())) {
        fprintf(stderr, "flash-fuse: cannot read the tokenizer from %s\n", lm.c_str());
        return 1;
    }
    const auto first_it = tok.bpe.vocab.find("<|00000|>"), last_it = tok.bpe.vocab.find("<|32767|>");
    if (first_it == tok.bpe.vocab.end() || last_it == tok.bpe.vocab.end()) {
        fprintf(stderr, "flash-fuse: the tokenizer has no music tokens\n");
        return 1;
    }
    const int music_first = first_it->second, music_count = last_it->second - first_it->second + 1;

    // ── songs ──
    std::vector<FuseSong> songs;
    size_t                longest = 0;
    {
        std::ifstream f(fs::path(dir) / "manifest.jsonl");
        if (!f) {
            fprintf(stderr, "flash-fuse: no manifest.jsonl in %s\n", dir.c_str());
            return 1;
        }
        for (std::string line; std::getline(f, line) && (!limit || (int) songs.size() < limit);) {
            yyjson_doc * doc = yyjson_read(line.data(), line.size(), 0);
            if (!doc) {
                continue;
            }
            yyjson_val *      o = yyjson_doc_get_root(doc);
            FuseSong          s;
            std::vector<char> ids, ps;
            std::string       hi, hp;
            s.id   = flash_train_str(o, "id");
            s.line = line;
            const bool ok =
                flash_train_read_npy_i32(dir + "/" + flash_train_str(o, "tokens"), &s.ref) && !s.ref.empty() &&
                flash_train_read_npy(dir + "/" + flash_train_str(o, "topk_ids"), "'<i4'", &ids, &hi) &&
                flash_train_read_npy(dir + "/" + flash_train_str(o, "topk_probs"), "'<f4'", &ps, &hp) &&
                ids.size() == ps.size() && ids.size() % (4 * s.ref.size()) == 0 &&
                hi.find("'fortran_order': False") != std::string::npos &&
                hp.find("'fortran_order': False") != std::string::npos;
            s.K = ok ? (int) (ids.size() / (4 * s.ref.size())) : 0;
            if (!ok || s.K < k) {
                fprintf(stderr, "flash-fuse: %s: tokens or C-order top-k [T, >= %d] missing or unreadable\n",
                        s.id.c_str(), k);
                yyjson_doc_free(doc);
                return 1;
            }
            s.cand.resize(ids.size() / 4);
            s.prob.resize(ps.size() / 4);
            memcpy(s.cand.data(), ids.data(), ids.size());
            memcpy(s.prob.data(), ps.data(), ps.size());
            for (int32_t t : s.cand) {
                if (t < 0 || t >= music_count) {
                    fprintf(stderr, "flash-fuse: %s: a top-k id is outside the music tokens\n", s.id.c_str());
                    return 1;
                }
            }
            s.prefix = flash_tokenizer_encode(&tok, flash_train_music_prefix(o, true));  // the score in, as the corpus was made
            longest  = std::max(longest, s.prefix.size() + s.ref.size());
            yyjson_doc_free(doc);
            songs.push_back(std::move(s));
        }
    }
    if (songs.empty()) {
        fprintf(stderr, "flash-fuse: no songs\n");
        return 1;
    }

    // ── model ──
    FlashLM   m;
    const int ctx = (int) GGML_PAD(longest + 1, 256);
    if (!flash_lm_load(&m, lm.c_str(), ctx, depth)) {
        return 1;
    }
    printf("flash-fuse: %zu songs, k %d, wh %g, wl %g, depth %d, cache %d tokens\n", songs.size(), k, wh, wl, depth, ctx);

    std::vector<float> logits(music_count);
    // agreement with the reference: fused pick, head top pick, the reference among the k
    // candidates, the LM's best candidate and the LM's free top pick (both in fused context)
    size_t      n_all = 0, c_fused = 0, c_head = 0, c_cover = 0, c_lm = 0, c_free = 0, c_changed = 0;
    double      ms_all = 0;
    std::string report = "{\"k\": " + std::to_string(k) + ", \"wh\": " + std::to_string(wh) +
                         ", \"wl\": " + std::to_string(wl) + ", \"depth\": " + std::to_string(depth) + ", \"songs\": [";
    std::ofstream manifest(fs::path(out) / "manifest.jsonl", std::ios::binary);
    for (size_t si = 0; si < songs.size(); si++) {
        FuseSong &           s = songs[si];
        const int            T = (int) s.ref.size();
        std::vector<int32_t> pick(T), top_id((size_t) T * out_k);
        std::vector<float>   top_p((size_t) T * out_k);
        size_t               n_fused = 0, n_head = 0, n_cover = 0, n_lm = 0, n_free = 0, n_changed = 0;
        Timer                timer;
        flash_lm_reset(&m);
        if (!flash_lm_decode(&m, s.prefix.data(), (int) s.prefix.size(), music_first, music_count, logits.data())) {
            fprintf(stderr, "flash-fuse: %s: prefix decode failed\n", s.id.c_str());
            return 1;
        }
        std::vector<float> score(k), post(k);
        std::vector<int>   order(k);
        for (int t = 0; t < T; t++) {
            const int32_t * c    = s.cand.data() + (size_t) t * s.K;
            const float *   p    = s.prob.data() + (size_t) t * s.K;
            int             best = 0, lm_best = 0;
            for (int j = 0; j < k; j++) {
                score[j] = wh * logf(std::max(p[j], 1e-30f)) + wl * logits[c[j]];
                best     = score[j] > score[best] ? j : best;
                lm_best  = logits[c[j]] > logits[c[lm_best]] ? j : lm_best;
                n_cover += c[j] == s.ref[t];
            }
            const int free_best = (int) (std::max_element(logits.begin(), logits.end()) - logits.begin());
            pick[t]             = c[best];
            n_fused += pick[t] == s.ref[t];
            n_head += c[0] == s.ref[t];
            n_lm += c[lm_best] == s.ref[t];
            n_free += free_best == s.ref[t];
            n_changed += best != 0;
            // fused posterior over the candidates, its top out_k with the pick first
            double z = 0;
            for (int j = 0; j < k; j++) {
                post[j] = expf(score[j] - score[best]);
                z += post[j];
                order[j] = j;
            }
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return post[a] > post[b]; });
            std::stable_partition(order.begin(), order.end(), [&](int j) { return j == best; });
            for (int j = 0; j < out_k; j++) {
                top_id[(size_t) t * out_k + j] = c[order[j]];
                top_p[(size_t) t * out_k + j]  = (float) (post[order[j]] / z);
            }
            if (t + 1 < T) {
                const int id = music_first + pick[t];
                if (!flash_lm_decode(&m, &id, 1, music_first, music_count, logits.data())) {
                    fprintf(stderr, "flash-fuse: %s: decode failed at frame %d\n", s.id.c_str(), t);
                    return 1;
                }
            }
        }
        const double ms = timer.ms();
        const fs::path ids_path = fs::path("topk") / (s.id + ".ids.npy"), probs_path = fs::path("topk") / (s.id + ".probs.npy");
        const fs::path tok_path = fs::path("tokens") / (s.id + ".npy");
        if (!write_npy(fs::path(out) / tok_path, "<i4", T, 0, pick.data(), pick.size() * 4) ||
            !write_npy(fs::path(out) / ids_path, "<i4", T, out_k, top_id.data(), top_id.size() * 4) ||
            !write_npy(fs::path(out) / probs_path, "<f4", T, out_k, top_p.data(), top_p.size() * 4)) {
            fprintf(stderr, "flash-fuse: cannot write %s's files\n", s.id.c_str());
            return 1;
        }
        {
            yyjson_doc *     doc = yyjson_read(s.line.data(), s.line.size(), 0);
            yyjson_mut_doc * md  = yyjson_doc_mut_copy(doc, nullptr);
            yyjson_mut_val * root = yyjson_mut_doc_get_root(md);
            const std::string a = tok_path.generic_string(), b = ids_path.generic_string(), c = probs_path.generic_string();
            yyjson_mut_obj_put(root, yyjson_mut_strcpy(md, "tokens"), yyjson_mut_strcpy(md, a.c_str()));
            yyjson_mut_obj_put(root, yyjson_mut_strcpy(md, "topk_ids"), yyjson_mut_strcpy(md, b.c_str()));
            yyjson_mut_obj_put(root, yyjson_mut_strcpy(md, "topk_probs"), yyjson_mut_strcpy(md, c.c_str()));
            char * text = yyjson_mut_write(md, 0, nullptr);
            manifest << text << "\n";
            free(text);
            yyjson_mut_doc_free(md);
            yyjson_doc_free(doc);
        }
        auto pct = [&](size_t n) { return 100.0 * (double) n / T; };
        printf("%s: %d frames, fused %.2f%%, head %.2f%%, top-%d holds it %.2f%%, LM best candidate %.2f%%, "
               "LM free %.2f%%, changed %.2f%%, %.0f tok/s\n", s.id.c_str(), T, pct(n_fused), pct(n_head), k,
               pct(n_cover), pct(n_lm), pct(n_free), pct(n_changed), T / (ms / 1000.0));
        fflush(stdout);
        char row[512];
        snprintf(row, sizeof(row),
                 "%s{\"id\": \"%s\", \"frames\": %d, \"fused\": %zu, \"head\": %zu, \"cover\": %zu, \"lm_best\": %zu, "
                 "\"lm_free\": %zu, \"changed\": %zu, \"ms\": %.0f}", si ? ", " : "", s.id.c_str(), T, n_fused, n_head,
                 n_cover, n_lm, n_free, n_changed, ms);
        report += row;
        n_all += T, c_fused += n_fused, c_head += n_head, c_cover += n_cover, c_lm += n_lm, c_free += n_free;
        c_changed += n_changed, ms_all += ms;
    }
    auto pct = [&](size_t n) { return 100.0 * (double) n / (double) n_all; };
    char tail[512];
    snprintf(tail, sizeof(tail),
             "], \"frames\": %zu, \"fused\": %.4f, \"head\": %.4f, \"cover\": %.4f, \"lm_best\": %.4f, \"lm_free\": %.4f, "
             "\"changed\": %.4f, \"tok_per_s\": %.1f}\n", n_all, pct(c_fused), pct(c_head), pct(c_cover), pct(c_lm),
             pct(c_free), pct(c_changed), n_all / (ms_all / 1000.0));
    report += tail;
    std::ofstream(fs::path(out) / "fuse.json", std::ios::binary) << report;
    printf("TOTAL %zu frames of %zu songs: fused %.2f%%, head %.2f%%, top-%d holds it %.2f%%, LM best candidate %.2f%%, "
           "LM free %.2f%%, changed %.2f%%, %.0f tok/s\n", n_all, songs.size(), pct(c_fused), pct(c_head), k, pct(c_cover),
           pct(c_lm), pct(c_free), pct(c_changed), n_all / (ms_all / 1000.0));
    flash_lm_free(&m);
    return manifest ? 0 : 1;
}
