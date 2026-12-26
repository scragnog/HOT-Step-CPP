#pragma once
// flash/flash-rerank-run.h — `ace-train flash-rerank`: the base Flash LM re-ranks the music tokens the
// token head guessed for a prepared corpus (flash-prepare-run.h).
//
//   ace-train flash-rerank --lm <flash-lm.gguf> --corpus <dir> [--strength 3]
//
// The head hears the audio and names 8 tokens a frame. The LM reads the song's prompt (the music
// prefix flash-lm-train rebuilds: caption, lyrics, plan and score) and then its own earlier picks. Each
// frame takes the candidate with the best  log p_head + strength * logit_LM  and feeds it back, so
// the LM never sees a token that was not picked. The scores therefore have to be in the manifest first.
//
// Writes rerank/<id>.npy (the picks) and rerank/<id>.{ids,probs}.npy (the candidates by their joint
// probability, the pick in column 0, for flash-lm-train --soft), then points the manifest at them and
// records the strength in every row's `rerank`. The manifest goes last and in one replace, so a run
// stopped early leaves the corpus as it was. The head's own files stay in tokens/ and topk/.

#include "flash/flash-prepare-run.h"
#include "train/flash-lm-train-run.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

struct FlashRerankArgs {
    std::string lm, corpus;
    float       strength = 3.0f;
};

struct FlashRerankSong {
    std::string          id, line;  // line: its manifest row
    std::vector<int>     prefix;
    std::vector<int32_t> cand;  // [T, K] music tokens, the head's best first
    std::vector<float>   prob;  // [T, K]
    int                  T = 0, K = 0;
};

static int flash_rerank_run(const FlashRerankArgs & a) {
    const int      depth = 2;  // core loop visits, as at generation
    FlashTokenizer tok;
    if (!flash_tokenizer_load(&tok, a.lm.c_str())) {
        fprintf(stderr, "[flash-rerank] cannot read the tokenizer of %s\n", a.lm.c_str());
        return 1;
    }
    const auto first_it = tok.bpe.vocab.find("<|00000|>"), last_it = tok.bpe.vocab.find("<|32767|>");
    if (first_it == tok.bpe.vocab.end() || last_it == tok.bpe.vocab.end()) {
        fprintf(stderr, "[flash-rerank] cannot use %s: its tokenizer has no music tokens\n", a.lm.c_str());
        return 1;
    }
    const int music_first = first_it->second, music_count = last_it->second - first_it->second + 1;

    std::vector<FlashRerankSong> songs;
    size_t                       longest = 0;
    {
        std::ifstream f(a.corpus + "/manifest.jsonl", std::ios::binary);
        if (!f) {
            fprintf(stderr, "[flash-rerank] cannot read %s/manifest.jsonl\n", a.corpus.c_str());
            return 1;
        }
        for (std::string line; std::getline(f, line);) {
            if (line.find_first_not_of(" \t\r") == std::string::npos) {
                continue;
            }
            yyjson_doc *      doc = yyjson_read(line.data(), line.size(), 0);
            yyjson_val *      o   = yyjson_doc_get_root(doc);
            FlashRerankSong   s;
            std::vector<char> ids, ps;
            std::string       hi, hp, problem;
            s.id = flash_train_str(o, "id");
            s.T  = (int) yyjson_get_int(yyjson_obj_get(o, "n_tokens"));
            if (s.id.empty() || s.T < 1) {
                problem = "a manifest row has no id or no n_tokens";
            } else if (yyjson_obj_get(o, "rerank")) {
                problem = "cannot re-rank tokens that were re-ranked already; prepare the album again";
            } else if (!flash_train_read_npy(a.corpus + "/" + flash_train_str(o, "topk_ids"), "'<i4'", &ids, &hi) ||
                       !flash_train_read_npy(a.corpus + "/" + flash_train_str(o, "topk_probs"), "'<f4'", &ps, &hp) ||
                       ids.empty() || ids.size() != ps.size() || ids.size() % (4 * (size_t) s.T) ||
                       hi.find("'fortran_order': False") == std::string::npos ||
                       hp.find("'fortran_order': False") == std::string::npos) {
                problem = "cannot read its top-k files as C-order [n_tokens, k]";
            } else {
                s.K = (int) (ids.size() / (4 * (size_t) s.T));
                s.cand.resize(ids.size() / 4);
                s.prob.resize(ps.size() / 4);
                memcpy(s.cand.data(), ids.data(), ids.size());
                memcpy(s.prob.data(), ps.data(), ps.size());
                if (std::any_of(s.cand.begin(), s.cand.end(), [&](int32_t t) { return t < 0 || t >= music_count; })) {
                    problem = "cannot use its top-k files: an id is not a music token";
                }
                s.prefix = flash_tokenizer_encode(&tok, flash_train_music_prefix(o, true));
                longest  = std::max(longest, s.prefix.size() + (size_t) s.T);
            }
            yyjson_doc_free(doc);
            if (!problem.empty()) {
                fprintf(stderr, "[flash-rerank] %s: %s\n", s.id.c_str(), problem.c_str());
                return 1;
            }
            s.line = std::move(line);
            songs.push_back(std::move(s));
        }
    }
    if (songs.empty() || !pm_mkdir_p(a.corpus + "/rerank")) {
        fprintf(stderr, "[flash-rerank] %s\n", songs.empty() ? "cannot re-rank: no songs" : "cannot create the rerank folder");
        return 1;
    }

    FlashLM m;
    if (!flash_lm_load(&m, a.lm.c_str(), (int) GGML_PAD(longest + 1, 256), depth)) {
        fprintf(stderr, "[flash-rerank] cannot load the Flash LM %s\n", a.lm.c_str());
        return 1;
    }
    std::vector<float> logits(music_count);
    std::string        manifest;
    size_t             frames = 0, moved = 0;
    Timer              total;
    int                rc = 0;
    for (size_t si = 0; si < songs.size() && !rc; si++) {
        const FlashRerankSong & s = songs[si];
        const int               K = s.K;
        std::vector<int32_t>    pick(s.T), top_id((size_t) s.T * K);
        std::vector<float>      top_p((size_t) s.T * K), score(K), post(K);
        std::vector<int>        order(K);
        size_t                  changed = 0;
        Timer                   timer;
        flash_lm_reset(&m);
        bool ok = flash_lm_decode(&m, s.prefix.data(), (int) s.prefix.size(), music_first, music_count, logits.data());
        for (int t = 0; ok && t < s.T; t++) {
            const int32_t * c    = s.cand.data() + (size_t) t * K;
            const float *   p    = s.prob.data() + (size_t) t * K;
            int             best = 0;
            for (int j = 0; j < K; j++) {
                score[j] = logf(std::max(p[j], 1e-30f)) + a.strength * logits[c[j]];
                best     = score[j] > score[best] ? j : best;
            }
            pick[t] = c[best];
            changed += best != 0;
            double z = 0;
            for (int j = 0; j < K; j++) {
                post[j] = expf(score[j] - score[best]);
                z += post[j];
                order[j] = j;
            }
            // Two scores close enough to share a probability must still leave the pick in column 0.
            std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return post[x] > post[y]; });
            std::stable_partition(order.begin(), order.end(), [&](int j) { return j == best; });
            for (int j = 0; j < K; j++) {
                top_id[(size_t) t * K + j] = c[order[j]];
                top_p[(size_t) t * K + j]  = (float) (post[order[j]] / z);
            }
            if (t % 500 == 0) {
                fprintf(stderr, "[flash-rerank] %s %d/%d (song %zu of %zu)\n", s.id.c_str(), t, s.T, si + 1, songs.size());
            }
            const int id = music_first + pick[t];
            ok           = t + 1 == s.T || flash_lm_decode(&m, &id, 1, music_first, music_count, logits.data());
        }
        if (!ok) {
            fprintf(stderr, "[flash-rerank] %s: the Flash LM failed to decode\n", s.id.c_str());
            rc = 1;
            break;
        }
        const std::string tok_file = "rerank/" + s.id + ".npy", ids_file = "rerank/" + s.id + ".ids.npy",
                          probs_file = "rerank/" + s.id + ".probs.npy";
        if (!flash_prepare_write_npy(a.corpus + "/" + tok_file, "<i4", (size_t) s.T, 0, pick.data()) ||
            !flash_prepare_write_npy(a.corpus + "/" + ids_file, "<i4", (size_t) s.T, K, top_id.data()) ||
            !flash_prepare_write_npy(a.corpus + "/" + probs_file, "<f4", (size_t) s.T, K, top_p.data())) {
            fprintf(stderr, "[flash-rerank] cannot write the token files of %s under %s\n", s.id.c_str(), a.corpus.c_str());
            rc = 1;
            break;
        }
        yyjson_doc *     doc = yyjson_read(s.line.data(), s.line.size(), 0);
        yyjson_mut_doc * md  = yyjson_doc_mut_copy(doc, nullptr);
        yyjson_mut_val * row = yyjson_mut_doc_get_root(md);
        const auto       put = [&](const char * k, yyjson_mut_val * v) { yyjson_mut_obj_put(row, yyjson_mut_strcpy(md, k), v); };
        put("tokens", yyjson_mut_strcpy(md, tok_file.c_str()));
        put("topk_ids", yyjson_mut_strcpy(md, ids_file.c_str()));
        put("topk_probs", yyjson_mut_strcpy(md, probs_file.c_str()));
        put("rerank", yyjson_mut_real(md, a.strength));
        char * text = yyjson_mut_write(md, 0, nullptr);
        manifest += std::string(text) + "\n";
        free(text);
        yyjson_mut_doc_free(md);
        yyjson_doc_free(doc);
        frames += (size_t) s.T;
        moved += changed;
        fprintf(stderr, "[flash-rerank] %s %d tokens, %.1f%% changed, %.0f tokens/s (song %zu of %zu done)\n", s.id.c_str(), s.T,
                100.0 * (double) changed / s.T, s.T / (timer.ms() / 1000.0), si + 1, songs.size());
    }
    flash_lm_free(&m);
    if (rc) {
        return rc;
    }
    if (!pm_write_atomic(a.corpus + "/manifest.jsonl", manifest)) {
        fprintf(stderr, "[flash-rerank] cannot write %s/manifest.jsonl\n", a.corpus.c_str());
        return 1;
    }
    fprintf(stderr, "[flash-rerank] %zu songs, %zu tokens, %.1f%% changed at strength %g in %.1f s\n", songs.size(), frames,
            100.0 * (double) moved / (double) frames, a.strength, total.ms() / 1000.0);
    return 0;
}
