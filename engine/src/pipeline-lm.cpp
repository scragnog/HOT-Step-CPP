// pipeline-lm.cpp: ACE-Step LM pipeline implementation
//
// Wraps Qwen3 LM for caption enrichment and audio code generation.
// Supports GGML, TRT (raw NvInfer), and TRT-LLM (Executor) backends.

#include "pipeline-lm.h"

#include "hot-step-build-flags.h"
#include "bpe.h"
#include "metadata-fsm.h"
#include "model-store.h"
#include "artist-token-runtime.h"
#include "lm-cfg-extras.h"      // LmCfgExtras, lm_cfg_blend_extras
#include "lm-adapter.h"         // LMLora complete: the prefix half of a unified adapter
#include "lm-prefix-runtime.h"  // qw3lm_seed_prefix
#include "prompt.h"
#include "qwen3-lm.h"
#include "sampling.h"
#include "timer.h"

#ifdef HOT_STEP_TRT
#include "lm-trt.h"
#endif

#ifdef HOT_STEP_TRTLLM
#include "lm-trtllm.h"
#endif

#include <algorithm>
#include <unordered_set>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <filesystem>

struct AceLm {
    ModelStore * store;
    AceLmParams  params;
    ModelKey     lm_key;
    int          audio_code_hz = 5;  // from the config, for the TensorRT paths that load no Qwen3LM

    // Speculative decoding: lightweight draft model (0.6B)
    // Loaded once, kept resident, bypasses ModelStore.
    Qwen3LM    draft;
    bool       draft_loaded;

#ifdef HOT_STEP_TRT
    // TRT LM (alternative to GGML path)
    LmTrt      lm_trt;
    bool       use_trt = false;
#endif

#ifdef HOT_STEP_TRTLLM
    // TRT-LLM Executor (high-performance alternative)
    LmTrtLlm   lm_trtllm;
    bool        use_trtllm = false;
#endif
};

// ── Dispatch wrappers: GGML vs TRT ─────────────────────────────────────────
// These allow the pipeline to call a single API regardless of backend.
// When TRT is active, the GGML model pointer is unused (nullptr).

// The prompt-side half of the artist token. Returns an inactive descriptor when
// no token is loaded, in which case lm_append_user_span keeps its single joined
// append and the ids are byte-identical to a run without the feature.
static AceArtistToken lm_art_spec() {
    AceArtistToken a;
    if (art_rt().loaded) {
        a.k           = art_rt().k;
        a.placeholder = art_rt().placeholder;
    }
    return a;
}

#ifdef HOT_STEP_TRT

static bool s_use_trt = false;  // set during ace_lm_load, read during generate
static LmTrt * s_trt_ctx = nullptr;
#endif

#ifdef HOT_STEP_TRTLLM
static bool s_use_trtllm = false;
static LmTrtLlm * s_trtllm_ctx = nullptr;
#endif

// Safe vocab_size accessor: works with either GGML (m != null) or TRT (m == null)
static inline int lm_vocab_size(Qwen3LM * m) {
#ifdef HOT_STEP_TRT
    if (s_use_trt) return LM_TRT_VOCAB;
#endif
    return m->cfg.vocab_size;
}

// KV columns one sequence may use.
static inline int lm_max_seq(Qwen3LM * m) {
#ifdef HOT_STEP_TRT
    if (s_use_trt) return s_trt_ctx->max_seq_len;
#endif
    return m->cfg.max_seq_len;
}

// KV columns lm_seed_prefix fills ahead of the prompt.
static inline int lm_prefix_len(Qwen3LM * m) {
#ifdef HOT_STEP_TRT
    if (s_use_trt) return 0;
#endif
    return qw3lm_has_prefix(m) ? m->lora->pfx_n : 0;
}

static void lm_prompt_too_long(int prompt_len, int max_seq) {
    lm_set_error("the prompt takes " + std::to_string(prompt_len) + " tokens and the LM's context holds " +
                 std::to_string(max_seq) + ", which leaves no room for the song. Shorten the lyrics or the caption.");
}

// False, with the reason for the job, when a prompt leaves no room for the song or
// is more than a raw TensorRT engine reads in one pass.
static bool lm_prompt_fits(Qwen3LM * m, int prompt_len) {
    if (prompt_len >= lm_max_seq(m)) {
        lm_prompt_too_long(prompt_len, lm_max_seq(m));
        return false;
    }
#ifdef HOT_STEP_TRT
    if (s_use_trt && prompt_len > LM_TRT_MAX_INPUT) {
        lm_set_error("the prompt takes " + std::to_string(prompt_len) + " tokens and this LM's TensorRT engine reads " +
                     std::to_string(LM_TRT_MAX_INPUT) + " at most. Shorten the lyrics or the caption.");
        return false;
    }
#endif
    return true;
}

// A TRT-LLM engine loads no Qwen3LM and only writes the codes of one song. Every
// other step needs the model, or the TensorRT engine that stands in for it.
static bool lm_has_model(Qwen3LM * m) {
#ifdef HOT_STEP_TRT
    if (s_use_trt) return true;
#endif
    if (!m) {
        lm_set_error("this LM's TensorRT-LLM engine writes one song at a time, from complete metadata. Send one song "
                     "with its lyrics, BPM, key, time signature and duration and turn the LM caption off, or pick a "
                     "GGUF LM.");
    }
    return m != nullptr;
}

// Safe partial head check: TRT never has a partial GPU head (slicing is in C++)
static inline bool lm_has_partial_head(Qwen3LM * m) {
#ifdef HOT_STEP_TRT
    if (s_use_trt) return false;
#endif
    return m && m->lm_head_phase2 != NULL;
}

static inline void lm_reset_kv(Qwen3LM * m, int kv_set) {
#ifdef HOT_STEP_TRT
    if (s_use_trt) { lm_trt_reset_kv(s_trt_ctx, kv_set); return; }
#endif
    qw3lm_reset_kv(m, kv_set);
}

static inline void lm_copy_kv(Qwen3LM * m, int src, int dst) {
#ifdef HOT_STEP_TRT
    if (s_use_trt) { lm_trt_copy_kv(s_trt_ctx, src, dst); return; }
#endif
    qw3lm_copy_kv(m, src, dst);
}

// Seed a KV set with the adapter's trained prefix (prefix tuning), if it has
// one. Called for Phase-2 COND sets only: Phase 1 never trained with a prefix,
// and the CFG uncond branch must stay clean for guidance to steer.
static inline void lm_seed_prefix(Qwen3LM * m, int kv_set) {
#ifdef HOT_STEP_TRT
    if (s_use_trt) {
        if (qw3lm_has_prefix(m)) {
            static bool said = false;
            if (!said) {
                said = true;
                fprintf(stderr, "%s", "[LM-Prefix] TRT LM path: prefix not supported, ignored");
                fputc(10, stderr);
            }
        }
        return;
    }
#endif
    qw3lm_seed_prefix(m, kv_set);
}

static inline void lm_forward(Qwen3LM * m, const int * tokens, int n, int kv_set, float * logits) {
#ifdef HOT_STEP_TRT
    if (s_use_trt) { lm_trt_forward(s_trt_ctx, tokens, n, kv_set, logits, 0); return; }
#endif
    qw3lm_forward(m, tokens, n, kv_set, logits);
    // A non-finite prefill poisons the KV cache, so every later token is noise.
    if (n > 1 && !std::all_of(logits, logits + lm_vocab_size(m), [](float x) { return std::isfinite(x); })) {
        fprintf(stderr, "[LM] ERROR: prefill logits are not finite (backend %s); the LM output will be garbage\n",
                ggml_backend_name(m->backend));
    }
}

static inline void lm_forward_batch(Qwen3LM * m, const int * tokens, const int * sets,
                                     int N, float * logits, int lm_offset = 0, int lm_count = 0) {
#ifdef HOT_STEP_TRT
    if (s_use_trt) {
        // TRT: partial_offset maps to lm_offset
        lm_trt_forward_batch(s_trt_ctx, tokens, sets, N, logits, lm_offset);
        return;
    }
#endif
    qw3lm_forward_batch(m, tokens, sets, N, logits, lm_offset, lm_count);
}

// Batched Phase 1: N text generations with shared prompt, different seeds.
// No CFG. Each element gets its own FSM state and RNG.
// Returns N generated text strings.
static std::vector<std::string> generate_phase1_batch(Qwen3LM *                m,
                                                      BPETokenizer *           bpe,
                                                      const std::vector<int> & prompt_tokens,
                                                      int                      max_new_tokens,
                                                      float                    temperature,
                                                      float                    top_p,
                                                      int                      top_k,
                                                      uint32_t                 base_seed,
                                                      int                      N,
                                                      MetadataFSM *            fsm_template,
                                                      bool                     lyrics_mode,
                                                      float                    cfg_scale         = 1.0f,
                                                      const std::vector<int> * uncond_tokens     = nullptr,
                                                      bool                     stop_at_reasoning = false,
                                                      bool (*cancel)(void *)                     = nullptr,
                                                      void * cancel_data                         = nullptr) {
    int  V       = lm_vocab_size(m);
    bool use_cfg = cfg_scale > 1.0f && uncond_tokens && !uncond_tokens->empty();

    const int prompt_len = (int) std::max(prompt_tokens.size(), use_cfg ? uncond_tokens->size() : 0);
    if (!lm_prompt_fits(m, prompt_len)) {
        return {};
    }
    max_new_tokens = std::min(max_new_tokens, lm_max_seq(m) - prompt_len);

    // KV sets: cond [0..N-1], uncond [N..2N-1] if CFG
    for (int i = 0; i < N; i++) {
        lm_reset_kv(m, i);
    }
    if (use_cfg) {
        for (int i = 0; i < N; i++) {
            lm_reset_kv(m, N + i);
        }
    }

    // Prefill cond once, set 0, copy to 1..N-1
    Timer              t_prefill;
    std::vector<float> prefill_logits(V);
    lm_forward(m, prompt_tokens.data(), (int) prompt_tokens.size(), 0, prefill_logits.data());
    for (int i = 1; i < N; i++) {
        lm_copy_kv(m, 0, i);
    }

    // Prefill uncond once, set N, copy to N+1..2N-1
    std::vector<float> prefill_logits_uncond(V);
    if (use_cfg) {
        lm_forward(m, uncond_tokens->data(), (int) uncond_tokens->size(), N, prefill_logits_uncond.data());
        for (int i = 1; i < N; i++) {
            lm_copy_kv(m, N, N + i);
        }
    }

    fprintf(stderr, "[LM-Phase1] Prefill %.0fms, %zu tokens, N=%d, CFG=%.2f\n", t_prefill.ms(), prompt_tokens.size(), N,
            cfg_scale);

    // Per-element state
    struct P1Seq {
        std::mt19937     rng;
        MetadataFSM      fsm;
        std::vector<int> gen_tokens;
        int              last_token;
        bool             codes_phase;
        bool             done;
    };

    std::vector<P1Seq> seqs(N);

    // Sample first token from shared prefill logits
    for (int i = 0; i < N; i++) {
        seqs[i].rng.seed(base_seed + i);
        if (fsm_template) {
            seqs[i].fsm = *fsm_template;
        }
        seqs[i].codes_phase = false;
        seqs[i].done        = false;

        std::vector<float> lg(prefill_logits);
        if (use_cfg) {
            for (int v = 0; v < V; v++) {
                lg[v] = prefill_logits_uncond[v] + cfg_scale * (lg[v] - prefill_logits_uncond[v]);
            }
        }
        if (fsm_template && fsm_template->enabled) {
            seqs[i].fsm.apply_mask(lg.data());
        }

        int tok = sample_top_k_p(lg.data(), V, temperature, top_p, top_k, seqs[i].rng);

        if (tok == TOKEN_IM_END) {
            seqs[i].done = true;
        } else {
            if (fsm_template && fsm_template->enabled) {
                seqs[i].fsm.update(tok);
            }
            if (tok == TOKEN_THINK_END) {
                seqs[i].codes_phase = true;
                if (stop_at_reasoning) {
                    seqs[i].done = true;
                }
            }
            seqs[i].gen_tokens.push_back(tok);
        }
        seqs[i].last_token = tok;
    }

    // KV set arrays + merged CFG arrays
    std::vector<int> cond_sets(N), uncond_sets(N);
    for (int i = 0; i < N; i++) {
        cond_sets[i]   = i;
        uncond_sets[i] = N + i;
    }

    // Batched decode
    Timer              t_decode;
    std::vector<float> logits_cond(V * N);
    std::vector<float> logits_uncond(V * N);
    std::vector<int>   tokens(N);

    // CFG: single forward with 2*N (cond + uncond)
    int                N2 = use_cfg ? 2 * N : N;
    std::vector<int>   tokens_2n(N2), sets_2n(N2);
    std::vector<float> logits_2n((size_t) V * N2);
    if (use_cfg) {
        for (int i = 0; i < N; i++) {
            sets_2n[i]     = cond_sets[i];
            sets_2n[N + i] = uncond_sets[i];
        }
    }

    int n_active = N;
    for (int i = 0; i < N; i++) {
        if (seqs[i].done) {
            n_active--;
        }
    }

    for (int step = 0; step < max_new_tokens && n_active > 0; step++) {
        if (cancel && cancel(cancel_data)) {
            fprintf(stderr, "[LM-Phase1] Cancelled at step %d\n", step);
            return {};
        }
        for (int i = 0; i < N; i++) {
            tokens[i] = seqs[i].last_token;
        }

        if (use_cfg) {
            // Single batched forward: cond[0..N-1] + uncond[N..2N-1]
            for (int i = 0; i < N; i++) {
                tokens_2n[i]     = tokens[i];
                tokens_2n[N + i] = tokens[i];
            }
            lm_forward_batch(m, tokens_2n.data(), sets_2n.data(), N2, logits_2n.data());
            memcpy(logits_cond.data(), logits_2n.data(), (size_t) V * N * sizeof(float));
            memcpy(logits_uncond.data(), logits_2n.data() + (size_t) V * N, (size_t) V * N * sizeof(float));
        } else {
            lm_forward_batch(m, tokens.data(), cond_sets.data(), N, logits_cond.data());
        }

        for (int i = 0; i < N; i++) {
            if (seqs[i].done) {
                continue;
            }

            float * lc = logits_cond.data() + (size_t) i * V;

            // CFG combine
            if (use_cfg) {
                float * lu = logits_uncond.data() + (size_t) i * V;
                for (int v = 0; v < V; v++) {
                    lc[v] = lu[v] + cfg_scale * (lc[v] - lu[v]);
                }
            }

            // FSM mask (before </think>)
            if (fsm_template && seqs[i].fsm.enabled && !seqs[i].codes_phase) {
                seqs[i].fsm.apply_mask(lc);
            }

            // After </think>: audio code constraint unless lyrics_mode
            if (seqs[i].codes_phase && !lyrics_mode) {
                for (int v = TOKEN_IM_END + 1; v < AUDIO_CODE_BASE; v++) {
                    lc[v] = -1e9f;
                }
            }

            int tok;
            if (seqs[i].codes_phase && !lyrics_mode) {
                // Restricted sampling: only [TOKEN_IM_END..V)
                int V_eff = V - TOKEN_IM_END;
                tok = sample_top_k_p(lc + TOKEN_IM_END, V_eff, temperature, top_p, top_k, seqs[i].rng) + TOKEN_IM_END;
            } else {
                tok = sample_top_k_p(lc, V, temperature, top_p, top_k, seqs[i].rng);
            }

            if (tok == TOKEN_IM_END) {
                seqs[i].done = true;
                n_active--;
            } else {
                if (seqs[i].fsm.enabled && !seqs[i].codes_phase) {
                    seqs[i].fsm.update(tok);
                }
                if (tok == TOKEN_THINK_END && !seqs[i].codes_phase) {
                    seqs[i].codes_phase = true;
                    if (stop_at_reasoning) {
                        seqs[i].gen_tokens.push_back(tok);
                        seqs[i].done = true;
                        n_active--;
                        continue;
                    }
                }
                seqs[i].gen_tokens.push_back(tok);
            }
            seqs[i].last_token = tok;
        }

        if ((step + 1) % 100 == 0) {
            double elapsed = t_decode.ms() / 1000.0;
            fprintf(stderr, "[LM-Phase1] Step %d, %d active, %.1f tok/s\n", step + 1, n_active,
                    (double) (step + 1) * N / elapsed);
        }
    }

    fprintf(stderr, "[LM-Phase1] Decode %.0fms\n", t_decode.ms());

    // Decode tokens to text
    std::vector<std::string> results(N);
    for (int i = 0; i < N; i++) {
        results[i] = bpe_decode(*bpe, seqs[i].gen_tokens);
        fprintf(stderr, "[LM-Phase1 Batch%d] seed=%u, %zu tokens\n", i, base_seed + i, seqs[i].gen_tokens.size());
    }
    return results;
}

// ── Anti-loop: windowed repetition penalty over recently emitted audio codes ──
//
// Loops became reachable once planner-LM adapters started sharpening the code
// distribution toward one artist's statistics. Three modes, all inert at
// penalty == 1.0, all leaving slot 0 (im_end) untouched so the penalty can
// never provoke an early stop.
//
// The hard part is that a "token" here is a 200 ms frame drawn from a 64k FSQ
// codebook, and musical structure IS code reuse — bars, phrase restatement,
// sustained textures. A penalty that keys on code identity alone cannot
// distinguish "the chorus restates the verse groove" from "stuck in a loop",
// which is why upstream ACE-Step locks this at 1.0 and why PRESENCE costs
// structure at any strength that actually breaks loops.
enum LmRepMode {
    LM_REP_PRESENCE  = 0,  // legacy, default
    LM_REP_FREQUENCY = 1,
    LM_REP_DRY       = 2,
};

// Occurrence cap for FREQUENCY. A sustained pad can hold one code for seconds;
// without a cap its penalty would grow without bound and the texture would be
// forcibly broken. 8 occurrences = 1.6 s at 5 Hz.
#define LM_REP_FREQ_MAX_COUNT 8

// Exponent cap for DRY, so a pathological match length cannot overflow powf().
#define LM_REP_DRY_MAX_EXP 24

// Longest suffix DRY will try to match. Bounds the per-step scan at
// O(window * LM_REP_DRY_MAX_MATCH); anything past this is already maximally
// penalised, so extending the search buys nothing.
#define LM_REP_DRY_MAX_MATCH 64

struct CodeRepPenalty {
    float penalty     = 1.0f;
    int   window      = 64;
    int   mode        = LM_REP_PRESENCE;
    float dry_base    = 1.75f;
    int   dry_min_len = 6;
};

// Opt-in code-phase sampling extras: min-p after top-p, and the CFG
// refinements in lm-cfg-extras.h. All off = the existing behaviour.
struct LmCodeSampling {
    float       min_p = 0.0f;
    LmCfgExtras cfg;
};

// CFG over the compact [EOS, code 0..N) view with the extras, written straight
// into `compact`. The plain path blends in place on the full rows instead.
static void lm_cfg_compact_extras(const float * lc, const float * lu, int eos_idx, int code_offset, float cfg_scale,
                                  const LmCfgExtras & x, float * compact) {
    static thread_local std::vector<float> c, u;
    c.resize(AUDIO_CODE_COUNT + 1);
    u.resize(AUDIO_CODE_COUNT + 1);
    c[0] = lc[eos_idx];
    u[0] = lu[eos_idx];
    for (int k = 0; k < AUDIO_CODE_COUNT; k++) {
        c[k + 1] = lc[code_offset + k];
        u[k + 1] = lu[code_offset + k];
    }
    lm_cfg_blend_extras(c.data(), u.data(), c.size(), cfg_scale, x, compact);
}

static int lm_rep_mode_from_name(const std::string & name) {
    if (name == "frequency") {
        return LM_REP_FREQUENCY;
    }
    if (name == "dry") {
        return LM_REP_DRY;
    }
    // "presence", "" and anything unrecognised fall back to the legacy mode:
    // an unknown string must never silently change the sound.
    if (!name.empty() && name != "presence") {
        fprintf(stderr, "[LM-Rep] WARNING unknown lm_rep_mode \"%s\", using \"presence\"\n", name.c_str());
    }
    return LM_REP_PRESENCE;
}

// PRESENCE / FREQUENCY share HF-style scaling (positive logits divided,
// negative multiplied). DRY subtracts instead: division can only push a
// positive logit toward 0, which may still beat a genuinely-bad negative
// logit, and DRY needs to be able to actually bury a code.
static void apply_code_rep_penalty(float *                  compact_logits,
                                   const std::vector<int> & codes,
                                   const CodeRepPenalty &   rep) {
    if (rep.penalty <= 1.0f || codes.empty() || rep.window <= 0) {
        return;
    }
    const int n     = (int) codes.size();
    const int start = n > rep.window ? n - rep.window : 0;

    if (rep.mode == LM_REP_DRY) {
        // For every earlier position j in the window, measure how much of the
        // run-up to j matches the run-up to the write head. If the match is at
        // least dry_min_len long, then emitting codes[j] now would extend a
        // verbatim repeat, so penalise exactly that code — and nothing else.
        const int   min_len = rep.dry_min_len > 1 ? rep.dry_min_len : 1;
        // Map the shared 1.0-1.5 penalty slider onto DRY's multiplier, so that
        // 1.0 is off and 1.1 lands on llama.cpp's canonical default of 0.8.
        const float multiplier = (rep.penalty - 1.0f) * 8.0f;
        const float base       = rep.dry_base > 1.0f ? rep.dry_base : 1.75f;

        // Longest match found per candidate code — a code reachable from
        // several earlier positions should be penalised by its worst case, not
        // by whichever position happened to be scanned last.
        std::unordered_map<int, int> best_match;
        for (int j = start + 1; j < n; j++) {
            int L = 0;
            while (L < LM_REP_DRY_MAX_MATCH && j - 1 - L >= start && codes[j - 1 - L] == codes[n - 1 - L]) {
                L++;
                if (n - 1 - L < start) {
                    break;  // ran off the head of the window
                }
            }
            if (L < min_len) {
                continue;
            }
            auto it = best_match.find(codes[j]);
            if (it == best_match.end() || L > it->second) {
                best_match[codes[j]] = L;
            }
        }
        for (const auto & kv : best_match) {
            int   e = kv.second - min_len;
            float sub = multiplier * powf(base, (float) (e < LM_REP_DRY_MAX_EXP ? e : LM_REP_DRY_MAX_EXP));
            compact_logits[kv.first + 1] -= sub;
        }
        return;
    }

    if (rep.mode == LM_REP_FREQUENCY) {
        std::unordered_map<int, int> counts;
        for (int i = start; i < n; i++) {
            counts[codes[i]]++;
        }
        for (const auto & kv : counts) {
            int   c = kv.second < LM_REP_FREQ_MAX_COUNT ? kv.second : LM_REP_FREQ_MAX_COUNT;
            float p = powf(rep.penalty, (float) c);
            float & l = compact_logits[kv.first + 1];  // compact layout: [im_end, code_0, ...]
            l = l > 0.0f ? l / p : l * p;
        }
        return;
    }

    // PRESENCE (legacy): one flat penalty per distinct code in the window.
    std::unordered_set<int> seen;
    for (int i = start; i < n; i++) {
        seen.insert(codes[i]);
    }
    for (int c : seen) {
        float & l = compact_logits[c + 1];
        l = l > 0.0f ? l / rep.penalty : l * rep.penalty;
    }
}

// Batched Phase 2: N sequences with potentially different prompts.
// aces.size() == N: each element gets its own lyrics/metadata.
// aces.size() == 1: single prompt replicated for all N (prefill once, copy KV).
// Returns N code strings, or none on failure. Seeds = base_seed + 0, 1, ..., N-1,
// and every element gets the budget of the longest song. A mixed batch (requests
// from different jobs) passes `seeds` and `durations`: each element then keeps
// the seed, token budget and CFG cutoff it would have run alone. Either way an
// element stops when its own prompt and codes fill the KV cache.
static std::vector<std::string> run_phase2_batch(Qwen3LM *                      m,
                                                 BPETokenizer &                 bpe,
                                                 const std::vector<AcePrompt> & aces,
                                                 float                          temperature,
                                                 float                          top_p,
                                                 int                            top_k,
                                                 uint32_t                       base_seed,
                                                 int                            N,
                                                 float                          cfg_scale,
                                                 float                          cfg_cutoff_ratio,
                                                 const char *                   negative_prompt,
                                                 bool                           use_batch_cfg,
                                                 int                            audio_code_hz,
                                                 bool (*cancel)(void *),
                                                 void * cancel_data,
                                                 const CodeRepPenalty & rep = CodeRepPenalty(),
                                                 const LmCodeSampling & cs  = LmCodeSampling(),
                                                 const std::vector<uint32_t> * seeds     = nullptr,
                                                 const std::vector<float> *    durations = nullptr) {
    int  V             = lm_vocab_size(m);
    bool use_cfg       = cfg_scale > 1.0f;
    bool shared_prompt = ((int) aces.size() == 1);

    // Build per-element prompts
    std::vector<std::vector<int>> prompts(N), unconds(N);
    std::vector<int>              prompt_len(N);  // KV columns, the larger of cond and uncond
    float                         longest = aces[0].duration;
    for (int i = 0; i < N; i++) {
        const AcePrompt & a   = shared_prompt ? aces[0] : aces[i];
        std::string       cot = build_cot_yaml(a);
        if (i == 0) {
            fprintf(stderr, "[LM-Phase2] N=%d, CoT[0]:\n%s", N, cot.c_str());
        }
        AceArtistToken art_spec = lm_art_spec();
        prompts[i] = build_lm_prompt_with_cot(bpe, a, cot, &art_spec);
        if (use_cfg) {
            unconds[i] = build_lm_prompt_uncond_with_cot(bpe, a, negative_prompt);
        }
        prompt_len[i] = std::max((int) prompts[i].size() + lm_prefix_len(m), (int) unconds[i].size());
        longest       = std::max(longest, a.duration);
    }
    const std::vector<float> dur        = durations ? *durations : std::vector<float>(N, longest);
    const std::vector<int>   budget     = lm_row_budgets(dur, prompt_len, audio_code_hz, lm_max_seq(m));
    const int                max_tokens = *std::max_element(budget.begin(), budget.end());
    std::vector<int>         cfg_steps(N);  // from the song's length, whatever the cache leaves of it
    for (int i = 0; i < N; i++) {
        const int song = lm_duration_token_budget(dur[i], audio_code_hz);
        if (!lm_prompt_fits(m, prompt_len[i])) {
            return {};
        }
        if (budget[i] < song) {
            fprintf(stderr, "[LM-Phase2 Batch%d] WARNING: the KV cache (%d) leaves room for %d of %d codes\n", i,
                    lm_max_seq(m), budget[i], song);
        }
        cfg_steps[i] = (int) (song * cfg_cutoff_ratio);
    }
    auto seed_of = [&](int i) -> uint32_t { return seeds ? (*seeds)[i] : base_seed + i; };
    if (seeds) {
        fprintf(stderr, "[LM-Phase2] max_tokens: %d, CFG: %.2f, mixed batch, seeds:", max_tokens, cfg_scale);
        for (int i = 0; i < N; i++) {
            fprintf(stderr, " %u", seed_of(i));
        }
        fprintf(stderr, "\n");
    } else {
        fprintf(stderr, "[LM-Phase2] max_tokens: %d, CFG: %.2f, seeds: %u..%u\n", max_tokens, cfg_scale, base_seed,
                base_seed + N - 1);
    }
    if (cfg_cutoff_ratio < 1.0f) {
        fprintf(stderr, "[LM-Phase2] CFG cutoff: ratio=%.2f (CFG for first %d/%d tokens)\n",
                cfg_cutoff_ratio, (int)(max_tokens * cfg_cutoff_ratio), max_tokens);
    }

    // Reset all KV sets: cond [0..N-1], uncond [N..2N-1]
    for (int i = 0; i < N; i++) {
        lm_reset_kv(m, i);
        lm_seed_prefix(m, i);  // cond only; the uncond sets below stay clean
    }
    if (use_cfg) {
        for (int i = 0; i < N; i++) {
            lm_reset_kv(m, N + i);
        }
    }

    // Prefill: if shared prompt, prefill once + copy KV. Otherwise prefill each.
    Timer                           t_prefill;
    std::vector<std::vector<float>> prefill_logits_vec(N, std::vector<float>(V));

    if (shared_prompt) {
        lm_forward(m, prompts[0].data(), (int) prompts[0].size(), 0, prefill_logits_vec[0].data());
        for (int i = 1; i < N; i++) {
            lm_copy_kv(m, 0, i);
            prefill_logits_vec[i] = prefill_logits_vec[0];
        }
    } else {
        for (int i = 0; i < N; i++) {
            lm_forward(m, prompts[i].data(), (int) prompts[i].size(), i, prefill_logits_vec[i].data());
        }
    }

    // Prefill uncond
    std::vector<std::vector<float>> prefill_logits_uncond_vec(N, std::vector<float>(V));
    if (use_cfg) {
        if (shared_prompt) {
            lm_forward(m, unconds[0].data(), (int) unconds[0].size(), N, prefill_logits_uncond_vec[0].data());
            for (int i = 1; i < N; i++) {
                lm_copy_kv(m, N, N + i);
                prefill_logits_uncond_vec[i] = prefill_logits_uncond_vec[0];
            }
        } else {
            for (int i = 0; i < N; i++) {
                lm_forward(m, unconds[i].data(), (int) unconds[i].size(), N + i,
                              prefill_logits_uncond_vec[i].data());
            }
        }
    }

    double prefill_ms = t_prefill.ms();
    fprintf(stderr, "[LM-Phase2] Prefill %.0fms (%s)\n", prefill_ms,
            shared_prompt ? "shared, 1 cond + 1 uncond" : "individual, N cond + N uncond");

    // Per-sequence state
    struct BatchSeq {
        std::mt19937     rng;
        std::vector<int> audio_codes;
        int              last_token;
        bool             done;
    };

    std::vector<BatchSeq> seqs(N);

    // Sample first token from per-element prefill logits (N different seeds)
    for (int i = 0; i < N; i++) {
        seqs[i].rng.seed(seed_of(i));
        seqs[i].done = false;

        std::vector<float> lg(prefill_logits_vec[i]);  // copy
        if (use_cfg && cs.cfg.any()) {
            // Mask to EOS + codes first, so the extras see the same candidate
            // set the decode steps do.
            std::vector<float> lu(prefill_logits_uncond_vec[i]);
            for (int v = 0; v < AUDIO_CODE_BASE; v++) {
                if (v != TOKEN_IM_END) lg[v] = lu[v] = -INFINITY;
            }
            lm_cfg_blend_extras(lg.data(), lu.data(), (size_t) V, cfg_scale, cs.cfg, lg.data());
        } else if (use_cfg) {
            float * lu = prefill_logits_uncond_vec[i].data();
            for (int v = 0; v < V; v++) {
                lg[v] = lu[v] + cfg_scale * (lg[v] - lu[v]);
            }
        }
        // Only audio codes + EOS (codes_phase = true from start)
        for (int v = 0; v < AUDIO_CODE_BASE; v++) {
            if (v != TOKEN_IM_END) {
                lg[v] = -1e9f;
            }
        }

        int tok            = sample_top_k_p(lg.data(), V, temperature, top_p, top_k, seqs[i].rng, cs.min_p);
        seqs[i].last_token = tok;

        if (tok == TOKEN_IM_END) {
            seqs[i].done = true;
        } else if (tok >= AUDIO_CODE_BASE && tok < AUDIO_CODE_BASE + AUDIO_CODE_COUNT) {
            seqs[i].audio_codes.push_back(tok - AUDIO_CODE_BASE);
        }
    }

    // KV set arrays for batched forward
    std::vector<int> cond_sets(N), uncond_sets(N);
    for (int i = 0; i < N; i++) {
        cond_sets[i]   = i;
        uncond_sets[i] = N + i;
    }

    // Batched decode loop.
    // partial head: pre-extracted contiguous tensor for [TOKEN_IM_END..V) rows.
    // When unavailable (alloc failed): full vocab, slightly more compute, same result.
    Timer t_decode;
    bool  partial     = lm_has_partial_head(m);
    int   out_V       = partial ? (V - TOKEN_IM_END) : V;
    int   lm_offset   = partial ? TOKEN_IM_END : 0;
    int   lm_count    = partial ? (V - TOKEN_IM_END) : 0;
    int   eos_idx     = partial ? 0 : TOKEN_IM_END;
    int   code_offset = partial ? (AUDIO_CODE_BASE - TOKEN_IM_END) : AUDIO_CODE_BASE;

    // Pre-allocate batched arrays for the maximum possible size (N or 2*N for CFG)
    int                max_N2 = use_cfg ? 2 * N : N;
    std::vector<int>   batch_tokens(max_N2);
    std::vector<int>   batch_sets(max_N2);
    std::vector<float> batch_logits((size_t) out_V * max_N2);

    // This array maps the compact "active" index back to the original sequence index (0 to N-1)
    std::vector<int> active_to_orig(N);
    // Slot of each active element's uncond row, or -1 when it skips CFG this step.
    std::vector<int> unc_slot(N);

    // Tiny array for CPU sampling (EOS token + Audio Codes) to prevent sorting 150,000 text logits
    int                compact_V = AUDIO_CODE_COUNT + 1;
    std::vector<float> compact_logits(compact_V);

    int n_active = N;
    for (int i = 0; i < N; i++) {
        if (seqs[i].done) {
            n_active--;
        }
    }

    for (int step = 0; step < max_tokens && n_active > 0; step++) {
        if (cancel && cancel(cancel_data)) {
            fprintf(stderr, "[LM-Phase2] Cancelled at step %d\n", step);
            return {};
        }
        // An element past its own budget stops here. When all budgets are
        // equal this never fires: the loop itself ends at max_tokens.
        for (int i = 0; i < N; i++) {
            if (!seqs[i].done && step >= budget[i]) {
                seqs[i].done = true;
                n_active--;
            }
        }
        if (n_active == 0) {
            break;
        }

        // 1. DYNAMIC COMPACTION: cond rows for every active sequence first,
        // then uncond rows for those still under their CFG cutoff. With a
        // shared budget the cutoff is the same for all, so the uncond row of
        // active slot a sits at n_active + a, as it always has.
        int current_active = 0;
        for (int i = 0; i < N; i++) {
            if (!seqs[i].done) {
                active_to_orig[current_active] = i;  // Remember that this slot belongs to sequence 'i'
                batch_tokens[current_active]   = seqs[i].last_token;
                batch_sets[current_active]     = cond_sets[i];
                current_active++;
            }
        }
        int n_unc = 0;
        for (int a = 0; a < n_active; a++) {
            int i = active_to_orig[a];
            // CFG cutoff: stop doing CFG after this ratio of the element's steps
            bool cfg_i = use_cfg && (cfg_cutoff_ratio >= 1.0f || step < cfg_steps[i]);
            unc_slot[a] = cfg_i ? n_active + n_unc : -1;
            if (cfg_i) {
                batch_tokens[n_active + n_unc] = seqs[i].last_token;
                batch_sets[n_active + n_unc]   = uncond_sets[i];
                n_unc++;
            }
        }

        // 2. FORWARD PASS: GPU only computes attention for n_active sequences
        if (n_unc > 0 && !use_batch_cfg) {
            // Two separate forwards (cond, then uncond).
            // Workaround for backends where batched multi-sequence attention
            // produces wrong results (e.g. ROCm/gfx1201). Same logit layout.
            lm_forward_batch(m, batch_tokens.data(), batch_sets.data(), n_active, batch_logits.data(), lm_offset,
                                lm_count);
            lm_forward_batch(m, batch_tokens.data() + n_active, batch_sets.data() + n_active, n_unc,
                                batch_logits.data() + (size_t) n_active * out_V, lm_offset, lm_count);
        } else {
            lm_forward_batch(m, batch_tokens.data(), batch_sets.data(), n_active + n_unc, batch_logits.data(),
                                lm_offset, lm_count);
        }

        // 3. TARGETED CFG & LOGIT EXTRACTION
        for (int a = 0; a < n_active; a++) {
            int orig_i = active_to_orig[a];  // Map back to original sequence object

            // Pointer to the conditional logits for THIS active sequence
            float * lc = batch_logits.data() + (size_t) a * out_V;
            bool do_cfg_this_step = unc_slot[a] >= 0;

            if (do_cfg_this_step && cs.cfg.any()) {
                const float * lu = batch_logits.data() + (size_t) unc_slot[a] * out_V;
                lm_cfg_compact_extras(lc, lu, eos_idx, code_offset, cfg_scale, cs.cfg, compact_logits.data());
            } else {
                if (do_cfg_this_step) {
                    // Pointer to the unconditional logits for this sequence
                    float * lu = batch_logits.data() + (size_t) unc_slot[a] * out_V;

                    // Targeted CFG Math: Only apply it to EOS + Audio Codes. Skip the 150,000 text tokens!
                    lc[eos_idx] = lu[eos_idx] + cfg_scale * (lc[eos_idx] - lu[eos_idx]);  // EOS token
                    for (int c = 0; c < AUDIO_CODE_COUNT; c++) {
                        int idx = code_offset + c;
                        lc[idx] = lu[idx] + cfg_scale * (lc[idx] - lu[idx]);
                    }
                }

                // Extract ONLY the valid target tokens into the tiny compact array
                compact_logits[0] = lc[eos_idx];
                for (int c = 0; c < AUDIO_CODE_COUNT; c++) {
                    compact_logits[c + 1] = lc[code_offset + c];
                }
            }

            // Anti-loop: windowed repetition penalty over this sequence's recent codes
            apply_code_rep_penalty(compact_logits.data(), seqs[orig_i].audio_codes, rep);

            // CPU samples instantly because it only has to sort ~2049 items instead of 150,000+
            int compact_tok =
                sample_top_k_p(compact_logits.data(), compact_V, temperature, top_p, top_k, seqs[orig_i].rng, cs.min_p);

            // Map the sampled index back to global vocabulary ID
            int tok = (compact_tok == 0) ? TOKEN_IM_END : (AUDIO_CODE_BASE + compact_tok - 1);

            seqs[orig_i].last_token = tok;

            if (tok == TOKEN_IM_END) {
                seqs[orig_i].done = true;
            } else {
                seqs[orig_i].audio_codes.push_back(tok - AUDIO_CODE_BASE);
            }
        }

        // 4. UPDATE ACTIVE COUNT for the next loop iteration
        int next_active_count = 0;
        int total_codes       = 0;
        for (int i = 0; i < N; i++) {
            if (!seqs[i].done) {
                next_active_count++;
            }
            total_codes += (int) seqs[i].audio_codes.size();
        }
        n_active = next_active_count;

        if ((step + 1) % 50 == 0) {
            double elapsed = t_decode.ms() / 1000.0;
            fprintf(stderr, "[LM-Phase2] Step %d, %d active, %d total codes, %.1f tok/s\n", step + 1, n_active,
                    total_codes, (double) (step + 1) * N / elapsed);
        }
    }

    double decode_ms = t_decode.ms();
    fprintf(stderr, "[LM-Phase2] Decode %.0fms\n", decode_ms);

    // Build results
    std::vector<std::string> results(N);
    for (int i = 0; i < N; i++) {
        results[i] = codes_to_string(seqs[i].audio_codes);
        fprintf(stderr, "[LM-Phase2 Batch%d] seed=%u, %zu codes\n", i, seed_of(i), seqs[i].audio_codes.size());
    }
    return results;
}

// ── TRT-LLM Phase 2: single-step logits extraction + CFG ──────────────────
// Each forward call sends the FULL token sequence. The Executor creates an
// ephemeral KV cache per request. N=1 only — the Executor handles the
// cond/uncond scheduling internally for CFG.
//
// Flow:
//   1. Prefill + first token: forward full prompt, get logits, sample.
//   2. CFG decode: for each step, forward cond + uncond prompts (batch),
//      get logits, combine, sample audio-only.
//   3. Post-cutoff: continue without CFG (single forward per token).
//   4. Return codes_to_string(audio_codes).
#ifdef HOT_STEP_TRTLLM
static std::vector<std::string> run_phase2_trtllm(
    LmTrtLlm*             trtllm,
    BPETokenizer&          bpe,
    const AcePrompt&       ace,
    float                  temperature,
    float                  top_p,
    int                    top_k,
    uint32_t               seed,
    float                  cfg_scale,
    float                  cfg_cutoff_ratio,
    const char*            negative_prompt,
    int                    audio_code_hz,
    bool (*cancel)(void*),
    void* cancel_data,
    const CodeRepPenalty & rep = CodeRepPenalty(),
    const LmCodeSampling & cs  = LmCodeSampling()
) {
    int  V             = LM_TRTLLM_VOCAB;
    bool use_cfg       = cfg_scale > 1.0f;
    int  compact_V     = AUDIO_CODE_COUNT + 1;  // EOS + audio codes

    // Build prompts
    std::string cot = build_cot_yaml(ace);
    fprintf(stderr, "[LM-Phase2-TRTLLM] CoT:\n%s", cot.c_str());

    AceArtistToken art_spec = lm_art_spec();
        std::vector<int> cond_prompt = build_lm_prompt_with_cot(bpe, ace, cot, &art_spec);
    std::vector<int> uncond_prompt;
    if (use_cfg) {
        uncond_prompt = build_lm_prompt_uncond_with_cot(bpe, ace, negative_prompt);
    }

    const int prompt_len = (int) std::max(cond_prompt.size(), uncond_prompt.size());
    int max_tokens = lm_duration_token_budget(ace.duration, audio_code_hz, trtllm->max_seq_len, prompt_len);
    if (max_tokens == 0) {
        lm_prompt_too_long(prompt_len, trtllm->max_seq_len);
        return {};
    }
    int cfg_tokens = use_cfg ? (int)(lm_duration_token_budget(ace.duration, audio_code_hz) * cfg_cutoff_ratio) : 0;

    fprintf(stderr, "[LM-Phase2-TRTLLM] max_tokens=%d, cfg_scale=%.2f, cfg_cutoff=%d, prompt=%zu\n",
            max_tokens, cfg_scale, cfg_tokens, cond_prompt.size());

    // Growing token sequences (prompt + generated tokens)
    std::vector<int> cond_seq = cond_prompt;   // mutable: append generated tokens
    std::vector<int> uncond_seq = uncond_prompt; // mutable

    // Logits buffers
    std::vector<float> logits_cond(V);
    std::vector<float> logits_uncond(V);
    std::vector<float> compact(compact_V);

    std::mt19937 rng(seed);
    std::vector<int> audio_codes;

    Timer t_decode;

    for (int step = 0; step < max_tokens; step++) {
        if (cancel && cancel(cancel_data)) {
            fprintf(stderr, "[LM-Phase2-TRTLLM] Cancelled at step %d\n", step);
            return {};
        }

        bool do_cfg = use_cfg && (cfg_cutoff_ratio >= 1.0f || step < cfg_tokens);

        bool ok;
        if (do_cfg) {
            // CFG: forward both cond and uncond, get logits
            ok = lm_trtllm_forward_logits_cfg(
                trtllm,
                cond_seq.data(), (int)cond_seq.size(),
                uncond_seq.data(), (int)uncond_seq.size(),
                logits_cond.data(), logits_uncond.data(),
                seed + step
            );
            if (!ok) {
                fprintf(stderr, "[LM-Phase2-TRTLLM] CFG forward failed at step %d\n", step);
                return {};
            }

            // Targeted CFG: only combine EOS + audio code logits
            float* lc = logits_cond.data();
            float* lu = logits_uncond.data();
            if (cs.cfg.any()) {
                // Blend over the compact view, then write it back so the
                // extraction below picks it up unchanged.
                lm_cfg_compact_extras(lc, lu, TOKEN_IM_END, AUDIO_CODE_BASE, cfg_scale, cs.cfg, compact.data());
                lc[TOKEN_IM_END] = compact[0];
                for (int c = 0; c < AUDIO_CODE_COUNT; c++) lc[AUDIO_CODE_BASE + c] = compact[c + 1];
            } else {
                lc[TOKEN_IM_END] = lu[TOKEN_IM_END] + cfg_scale * (lc[TOKEN_IM_END] - lu[TOKEN_IM_END]);
                for (int c = 0; c < AUDIO_CODE_COUNT; c++) {
                    int idx = AUDIO_CODE_BASE + c;
                    lc[idx] = lu[idx] + cfg_scale * (lc[idx] - lu[idx]);
                }
            }
        } else {
            // No CFG: just forward cond
            ok = lm_trtllm_forward_logits(
                trtllm,
                cond_seq.data(), (int)cond_seq.size(),
                logits_cond.data(),
                temperature,
                seed + step
            );
            if (!ok) {
                fprintf(stderr, "[LM-Phase2-TRTLLM] Forward failed at step %d\n", step);
                return {};
            }
        }

        // Compact sampling: extract EOS + audio codes only
        compact[0] = logits_cond[TOKEN_IM_END];
        for (int c = 0; c < AUDIO_CODE_COUNT; c++) {
            compact[c + 1] = logits_cond[AUDIO_CODE_BASE + c];
        }

        // Anti-loop: windowed repetition penalty over recent codes
        apply_code_rep_penalty(compact.data(), audio_codes, rep);

        int compact_tok = sample_top_k_p(compact.data(), compact_V, temperature, top_p, top_k, rng, cs.min_p);
        int tok = (compact_tok == 0) ? TOKEN_IM_END : (AUDIO_CODE_BASE + compact_tok - 1);

        if (tok == TOKEN_IM_END) {
            break;
        }

        audio_codes.push_back(tok - AUDIO_CODE_BASE);

        // Append token to sequences for next step
        cond_seq.push_back(tok);
        if (use_cfg && do_cfg) {
            uncond_seq.push_back(tok);
        }

        // Progress logging
        if ((step + 1) % 20 == 0) {
            double elapsed = t_decode.ms() / 1000.0;
            fprintf(stderr, "[LM-Phase2-TRTLLM] Step %d, %zu codes, %.1f tok/s%s\n",
                    step + 1, audio_codes.size(),
                    (double)(step + 1) / elapsed,
                    do_cfg ? " (CFG)" : "");
        }
    }

    double decode_ms = t_decode.ms();
    fprintf(stderr, "[LM-Phase2-TRTLLM] %zu codes in %.0fms (%.1f tok/s), cfg_steps=%d\n",
            audio_codes.size(), decode_ms,
            (double)audio_codes.size() / (decode_ms / 1000.0),
            std::min((int)audio_codes.size(), cfg_tokens));

    return { codes_to_string(audio_codes) };
}
#endif // HOT_STEP_TRTLLM


// Speculative decoding: Phase 2 audio code generation with draft model.
// draft = 0.6B model (fast, no CFG), target = 4B model (verifies with CFG).
// N=1 only (no batched spec decode). Returns 1-element vector.
// Every code is sampled from the target, one draw each, as in run_phase2_batch.
// The same seed still gives another song: backends round a block of tokens
// differently from single ones, and one code is enough to part them.
static std::vector<std::string> run_phase2_speculative(Qwen3LM *      target,
                                                        Qwen3LM *      draft,
                                                        BPETokenizer & bpe,
                                                        const AcePrompt & ace,
                                                        float          temperature,
                                                        float          top_p,
                                                        int            top_k,
                                                        uint32_t       seed,
                                                        float          cfg_scale,
                                                        float          cfg_cutoff_ratio,
                                                        const char *   negative_prompt,
                                                        int            audio_code_hz,
                                                        bool (*cancel)(void *),
                                                        void * cancel_data) {
    int  V             = lm_vocab_size(target);
    bool use_cfg       = cfg_scale > 1.0f;

    // Build prompts
    std::string       cot    = build_cot_yaml(ace);
    AceArtistToken art_spec = lm_art_spec();
        std::vector<int>  prompt = build_lm_prompt_with_cot(bpe, ace, cot, &art_spec);
    std::vector<int>  uncond;
    if (use_cfg) {
        uncond = build_lm_prompt_uncond_with_cot(bpe, ace, negative_prompt);
    }
    // Both models hold the whole song in their own cache; the draft's is small and
    // has no prefix and no CFG prompt.
    const int target_len = std::max((int) prompt.size() + lm_prefix_len(target), (int) uncond.size());
    const int draft_len  = (int) prompt.size();
    const int song       = lm_duration_token_budget(ace.duration, audio_code_hz);
    const int cfg_steps  = (int) (song * cfg_cutoff_ratio);
    const int max_tokens =
        std::min(lm_duration_token_budget(ace.duration, audio_code_hz, lm_max_seq(target), target_len),
                 lm_duration_token_budget(ace.duration, audio_code_hz, draft->cfg.max_seq_len, draft_len));
    if (max_tokens == 0) {
        const bool draft_full = draft_len >= draft->cfg.max_seq_len;
        lm_prompt_too_long(draft_full ? draft_len : target_len, draft_full ? draft->cfg.max_seq_len : lm_max_seq(target));
        return {};
    }
    if (max_tokens < song) {
        fprintf(stderr, "[LM-Phase2] WARNING: the KV caches (target %d, draft %d) leave room for %d of %d codes\n",
                lm_max_seq(target), draft->cfg.max_seq_len, max_tokens, song);
    }

    fprintf(stderr, "[LM-Phase2] Speculative decode: draft=%dL/%d, target=%dL/%d, max_tokens=%d, CFG=%.2f\n",
            draft->cfg.n_layers, draft->cfg.hidden_size,
            target->cfg.n_layers, target->cfg.hidden_size,
            max_tokens, cfg_scale);

    // Reset KV caches: target cond=0, uncond=1; draft cond=0
    lm_reset_kv(target, 0);
    lm_seed_prefix(target, 0);  // cond only
    if (use_cfg) lm_reset_kv(target, 1);
    qw3lm_reset_kv(draft, 0);  // draft stays on GGML always

    // Prefill target (cond)
    Timer t_prefill;
    std::vector<float> prefill_logits(V);
    lm_forward(target, prompt.data(), (int) prompt.size(), 0, prefill_logits.data());

    // Prefill target (uncond)
    std::vector<float> prefill_logits_uncond(V);
    if (use_cfg) {
        lm_forward(target, uncond.data(), (int) uncond.size(), 1, prefill_logits_uncond.data());
    }

    // Prefill draft (cond only, no CFG)
    std::vector<float> draft_prefill_logits(V);
    qw3lm_forward(draft, prompt.data(), (int) prompt.size(), 0, draft_prefill_logits.data());

    fprintf(stderr, "[LM-Phase2] Prefill %.0fms (target cond+uncond + draft)\n", t_prefill.ms());

    // Sample first token from target's CFG-combined prefill logits
    std::mt19937 rng(seed);
    std::vector<int> audio_codes;
    int last_token;

    {
        std::vector<float> lg(prefill_logits);
        if (use_cfg) {
            for (int v = 0; v < V; v++) {
                lg[v] = prefill_logits_uncond[v] + cfg_scale * (lg[v] - prefill_logits_uncond[v]);
            }
        }
        for (int v = 0; v < AUDIO_CODE_BASE; v++) {
            if (v != TOKEN_IM_END) lg[v] = -1e9f;
        }
        int tok = sample_top_k_p(lg.data(), V, temperature, top_p, top_k, rng);
        last_token = tok;
        if (tok >= AUDIO_CODE_BASE && tok < AUDIO_CODE_BASE + AUDIO_CODE_COUNT) {
            audio_codes.push_back(tok - AUDIO_CODE_BASE);
        }
    }

    if (last_token == TOKEN_IM_END) {
        fprintf(stderr, "[LM-Phase2] EOS on first token\n");
        return { codes_to_string(audio_codes) };
    }

    // Partial LM head setup (same for both models)
    bool  t_partial   = lm_has_partial_head(target);
    int   t_out_V     = t_partial ? (V - TOKEN_IM_END) : V;
    int   t_lm_offset = t_partial ? TOKEN_IM_END : 0;
    int   t_lm_count  = t_partial ? (V - TOKEN_IM_END) : 0;
    int   t_eos_idx     = t_partial ? 0 : TOKEN_IM_END;
    int   t_code_offset = t_partial ? (AUDIO_CODE_BASE - TOKEN_IM_END) : AUDIO_CODE_BASE;

    int compact_V = AUDIO_CODE_COUNT + 1;

    // Adaptive K parameters
    int   K     = 8;
    int   K_MAX = 12;     // K_MIN effectively 6 via initial value; K only increases
    float alpha = 0.7f;   // rolling draft-match rate (not including correction tokens)

    // Statistics
    int total_matched     = 0;  // draft tokens that agreed with target
    int total_committed   = 0;  // tokens committed (matched + corrections)
    int total_drafted     = 0;
    int total_iterations  = 0;
    int total_target_fwd  = 0;
    double total_draft_ms = 0;
    double total_verify_ms = 0;

    Timer t_decode;

    while ((int) audio_codes.size() - 1 < max_tokens) {
        const int step = (int) audio_codes.size() - 1;  // the first code came from the prefill
        if (cancel && cancel(cancel_data)) {
            fprintf(stderr, "[LM-Phase2] Cancelled\n");
            return {};
        }

        // Save KV positions for rollback. The CFG prompt has its own length.
        const int target_saved_pos = target->kv_pos[0];
        const int uncond_saved_pos = target->kv_pos[1];
        const int draft_saved_pos  = draft->kv_pos[0];

        // ── 1. DRAFT: generate K tokens with 0.6B (no CFG) ──
        // Never past max_tokens, so neither cache can overflow, nor past the CFG
        // cutoff, which holds for a whole block.
        const bool do_cfg = use_cfg && (cfg_cutoff_ratio >= 1.0f || step < cfg_steps);
        int        block  = std::min(K, max_tokens - step);
        if (do_cfg && cfg_cutoff_ratio < 1.0f) {
            block = std::min(block, cfg_steps - step);
        }
        Timer t_draft_phase;
        int draft_last = last_token;
        std::vector<int>   draft_tokens(block);
        std::vector<float> draft_logits_buf(V);  // full vocab (qw3lm_forward always returns V)
        int actual_K = block;
        std::mt19937 draft_rng = rng;  // a copy: only the target's draws advance rng

        for (int k = 0; k < block; k++) {
            qw3lm_forward(draft, &draft_last, 1, 0, draft_logits_buf.data());

            // Extract compact logits (EOS + audio codes) from full vocab
            std::vector<float> compact(compact_V);
            compact[0] = draft_logits_buf[TOKEN_IM_END];
            for (int c = 0; c < AUDIO_CODE_COUNT; c++) {
                compact[c + 1] = draft_logits_buf[AUDIO_CODE_BASE + c];
            }

            int compact_tok = sample_top_k_p(compact.data(), compact_V, temperature, top_p, top_k, draft_rng);
            int tok = (compact_tok == 0) ? TOKEN_IM_END : (AUDIO_CODE_BASE + compact_tok - 1);

            draft_tokens[k] = tok;
            draft_last = tok;

            if (tok == TOKEN_IM_END) {
                // Draft predicted EOS — truncate to k+1
                actual_K = k + 1;
                break;
            }
        }
        total_drafted += actual_K;
        total_draft_ms += t_draft_phase.ms();

        // ── 2. VERIFY: forward the block through target (single pass) ──
        // The logits after a token judge the next one, so the input is last_token
        // and every draft but the final one: what the draft model itself was fed.
        std::vector<int> verify_tokens(1, last_token);
        verify_tokens.insert(verify_tokens.end(), draft_tokens.begin(), draft_tokens.begin() + actual_K - 1);
        Timer t_verify_phase;
        std::vector<float> target_cond_logits((size_t) t_out_V * actual_K);
        qw3lm_forward_verify(target, verify_tokens.data(), actual_K, 0, target_cond_logits.data(),
                             t_lm_offset, t_lm_count);

        // Target unconditional forward (for CFG)
        std::vector<float> target_uncond_logits;
        if (do_cfg) {
            target_uncond_logits.resize((size_t) t_out_V * actual_K);
            qw3lm_forward_verify(target, verify_tokens.data(), actual_K, 1, target_uncond_logits.data(),
                                 t_lm_offset, t_lm_count);
            total_target_fwd += 2;
        } else {
            total_target_fwd += 1;
        }
        total_verify_ms += t_verify_phase.ms();

        // ── 3. ACCEPT/REJECT: compare draft vs target ──
        int n_matched   = 0;  // draft tokens that agreed with target
        int n_committed = 0;  // total tokens to commit (matched + 1 correction)
        bool hit_eos = false;

        for (int k = 0; k < actual_K; k++) {
            float * lc = target_cond_logits.data() + (size_t) k * t_out_V;

            // CFG combine for this position
            if (do_cfg) {
                float * lu = target_uncond_logits.data() + (size_t) k * t_out_V;
                lc[t_eos_idx] = lu[t_eos_idx] + cfg_scale * (lc[t_eos_idx] - lu[t_eos_idx]);
                for (int c = 0; c < AUDIO_CODE_COUNT; c++) {
                    int idx = t_code_offset + c;
                    lc[idx] = lu[idx] + cfg_scale * (lc[idx] - lu[idx]);
                }
            }

            // Compact sampling (EOS + audio codes)
            std::vector<float> compact(compact_V);
            compact[0] = lc[t_eos_idx];
            for (int c = 0; c < AUDIO_CODE_COUNT; c++) {
                compact[c + 1] = lc[t_code_offset + c];
            }

            int compact_tok = sample_top_k_p(compact.data(), compact_V, temperature, top_p, top_k, rng);
            int target_tok  = (compact_tok == 0) ? TOKEN_IM_END : (AUDIO_CODE_BASE + compact_tok - 1);

            if (target_tok == draft_tokens[k]) {
                // ACCEPT: draft and target agree
                n_matched++;
                n_committed++;
                if (target_tok == TOKEN_IM_END) {
                    hit_eos = true;
                    break;
                }
                audio_codes.push_back(target_tok - AUDIO_CODE_BASE);
            } else {
                // REJECT: use target's correction token, stop
                n_committed++;  // correction token counts for KV advance, NOT for alpha
                if (target_tok == TOKEN_IM_END) {
                    hit_eos = true;
                    break;
                }
                audio_codes.push_back(target_tok - AUDIO_CODE_BASE);
                break;
            }
        }

        total_matched += n_matched;
        total_committed += n_committed;
        total_iterations++;

        // Update last_token for next iteration
        if (!audio_codes.empty()) {
            last_token = AUDIO_CODE_BASE + audio_codes.back();
        } else {
            last_token = TOKEN_IM_END;
        }

        // ── 4. KV CACHE ROLLBACK ──
        // All processed actual_K tokens. Kept: last_token and the committed ones but
        // the newest, which is the next block's last_token.
        target->kv_pos[0] = target_saved_pos + n_committed;
        if (do_cfg) {
            target->kv_pos[1] = uncond_saved_pos + n_committed;
        }
        // Draft: rollback to match
        draft->kv_pos[0] = draft_saved_pos + n_committed;

        // ── 5. ADAPTIVE K ──
        // Track match rate (not including correction tokens)
        float match_rate = (float) n_matched / actual_K;
        alpha = 0.9f * alpha + 0.1f * match_rate;
        if (alpha > 0.85f) {
            K = std::min(K + 1, K_MAX);
        }
        // Don't decrease K below K_MIN — better to waste some draft than degenerate

        // Check for EOS
        if (hit_eos) break;

        // Progress logging
        if (total_iterations % 20 == 0) {
            double elapsed = t_decode.ms() / 1000.0;
            float avg_match = total_drafted > 0 ? (float) total_matched / total_drafted : 0;
            fprintf(stderr, "[LM-Phase2] %d codes, K=%d, α=%.2f, match=%.0f%%, %.1f tok/s, draft=%.0f/verify=%.0fms\n",
                    (int) audio_codes.size(), K, alpha, avg_match * 100,
                    (double) audio_codes.size() / elapsed,
                    total_draft_ms / total_iterations, total_verify_ms / total_iterations);
        }
    }

    double decode_ms = t_decode.ms();
    float avg_match = total_drafted > 0 ? (float) total_matched / total_drafted : 0;
    float tokens_per_iter = total_iterations > 0 ? (float) audio_codes.size() / total_iterations : 0;
    fprintf(stderr, "[LM-Phase2] Speculative decode: %zu codes in %.0fms (%.1f tok/s)\n",
            audio_codes.size(), decode_ms, (double) audio_codes.size() / (decode_ms / 1000.0));
    fprintf(stderr, "[LM-Phase2]   iterations=%d, drafted=%d, matched=%d (%.0f%%), per_iter=%.1f\n",
            total_iterations, total_drafted, total_matched, avg_match * 100, tokens_per_iter);
    fprintf(stderr, "[LM-Phase2]   target_fwd=%d (vs %zu non-spec), final K=%d\n",
            total_target_fwd, audio_codes.size(), K);
    fprintf(stderr, "[LM-Phase2]   avg draft=%.1fms, avg verify=%.1fms per iteration\n",
            total_draft_ms / std::max(1, total_iterations),
            total_verify_ms / std::max(1, total_iterations));

    return { codes_to_string(audio_codes) };
}

// Public API

void ace_lm_default_params(AceLmParams * p) {
    p->model_path       = NULL;
    p->max_seq          = 0;
    p->max_batch        = 1;
    p->use_fsm          = true;
    p->use_fa           = !HOT_STEP_FA_DISABLED;
    p->use_batch_cfg    = true;
    p->clamp_fp16       = false;
    p->draft_model_path = NULL;
    p->adapter_path     = NULL;
    p->adapter_scale    = 1.0f;
}

AceLm * ace_lm_load(ModelStore * store, const AceLmParams * params) {
    if (!store || !params || !params->model_path) {
        fprintf(stderr, "[Ace-LM] ERROR: store and model_path are required\n");
        return NULL;
    }

    lm_last_error.clear();
    AceLm * ctx = new AceLm();
    ctx->store  = store;
    ctx->params = *params;

    // The TensorRT paths below load no Qwen3LM, whose loader does this too.
    int trt_max_seq = params->max_seq;
    if (!ends_with_gguf(params->model_path)) {
        const Qwen3LMConfig cfg = qw3lm_load_config(params->model_path, true);
        ctx->audio_code_hz      = cfg.audio_code_hz;
        trt_max_seq             = lm_effective_max_seq(params->max_seq, cfg.max_seq_len);
        if (!lm_check_code_rate(ctx->audio_code_hz)) {
            delete ctx;
            return NULL;
        }
    }

    // KV sets sized for worst case: CFG needs 2x batch.
    ctx->lm_key.kind          = MODEL_LM;
    ctx->lm_key.path          = params->model_path;
    ctx->lm_key.max_seq       = params->max_seq;
    ctx->lm_key.n_kv_sets     = 2 * params->max_batch;
    // Planner-LM runtime LoRA: part of the key so adapter-bearing LMs cache
    // as distinct instances (and never alias the base LM).
    ctx->lm_key.adapter_path  = params->adapter_path ? params->adapter_path : "";
    ctx->lm_key.adapter_scale = params->adapter_scale;

    fprintf(stderr, "[Ace-LM] Ready: path=%s, max_seq=%s, max_batch=%d, fa=%s, fsm=%s\n", params->model_path,
            params->max_seq > 0 ? std::to_string(params->max_seq).c_str() : "model", params->max_batch, params->use_fa ? "yes" : "no", params->use_fsm ? "yes" : "no");
    if (!params->use_batch_cfg) {
        fprintf(stderr, "[Ace-LM] Batched CFG disabled (split N=1 forwards)\n");
    }
    if (params->clamp_fp16) {
        fprintf(stderr, "[Ace-LM] FP16 clamp enabled\n");
    }

    // ── TRT-LLM Executor detection (preferred — fastest path) ────────────────
    // If model_path/trtllm-engine-* exists, use TRT-LLM Executor. The Executor
    // handles KV cache, attention kernels, and scheduling internally.
    // Checked BEFORE raw TRT because the Executor path is faster.
#ifdef HOT_STEP_TRTLLM
    {
        std::string model_dir(params->model_path);
        // Look for a trtllm-engine directory (match any suffix like -RTX5090)
        std::string trtllm_dir;
        try {
            for (auto& entry : std::filesystem::directory_iterator(model_dir)) {
                if (entry.is_directory()) {
                    std::string name = entry.path().filename().string();
                    if (name.find("trtllm-engine") == 0) {
                        // Check for rank0.engine (the actual engine file)
                        auto engine_file = entry.path() / "rank0.engine";
                        if (std::filesystem::exists(engine_file)) {
                            trtllm_dir = entry.path().string();
                            break;
                        }
                    }
                }
            }
        } catch (...) {
            // Filesystem errors are non-fatal
        }

        if (!trtllm_dir.empty()) {
            fprintf(stderr, "[Ace-LM] TRT-LLM engine found at %s\n", trtllm_dir.c_str());
            if (lm_trtllm_load(&ctx->lm_trtllm, trtllm_dir.c_str(), trt_max_seq)) {
                ctx->use_trtllm = true;
                fprintf(stderr, "[Ace-LM] TRT-LLM Executor ready: max_seq=%d\n", ctx->lm_trtllm.max_seq_len);
            } else {
                fprintf(stderr, "[Ace-LM] WARNING: TRT-LLM init failed, falling back\n");
            }
        }
    }
#endif

    // ── Raw TRT detection (fallback if TRT-LLM not available) ───────────────
    // If model_path points to an ONNX export directory (e.g. models/onnx/lm-4B/),
    // use raw TRT inference instead of GGML. Skipped if TRT-LLM is already active.
#ifdef HOT_STEP_TRT
#ifdef HOT_STEP_TRTLLM
    if (!ctx->use_trtllm) {
#else
    {  // TRT-LLM disabled — always try TRT path
#endif
        std::string model_dir(params->model_path);
        std::string onnx_path = model_dir + "/lm_full.onnx";
        std::string engine_path = model_dir + "/lm_full.engine";

        FILE* probe = fopen(onnx_path.c_str(), "rb");
        if (probe) {
            fclose(probe);
            fprintf(stderr, "[Ace-LM] ONNX model found at %s — using TRT backend\n", onnx_path.c_str());

            // Build engine if it doesn't exist
            FILE* engine_probe = fopen(engine_path.c_str(), "rb");
            if (engine_probe) {
                fclose(engine_probe);
                fprintf(stderr, "[Ace-LM] TRT engine found, skipping build\n");
            } else {
                fprintf(stderr, "[Ace-LM] TRT engine not found, building...\n");
                if (!lm_trt_build(onnx_path.c_str(), engine_path.c_str(),
                                  trt_max_seq)) {
                    fprintf(stderr, "[Ace-LM] ERROR: TRT engine build failed\n");
                    delete ctx;
                    return NULL;
                }
            }

            // Load engine + refit weights from ONNX
            int n_kv = 2 * params->max_batch;
            if (!lm_trt_load(&ctx->lm_trt, engine_path.c_str(), onnx_path.c_str(),
                             trt_max_seq, n_kv)) {
                fprintf(stderr, "[Ace-LM] ERROR: TRT engine load failed\n");
                delete ctx;
                return NULL;
            }

            ctx->use_trt = true;
            fprintf(stderr, "[Ace-LM] TRT LM ready: %d KV sets, max_seq=%d\n",
                    n_kv, ctx->lm_trt.max_seq_len);
        }
    }
#endif

    // Speculative decoding: load draft model if path provided
    ctx->draft_loaded = false;
    if (params->draft_model_path && params->draft_model_path[0]) {
        fprintf(stderr, "[Ace-LM] Loading draft model for speculative decode: %s\n", params->draft_model_path);
        Timer t_draft;
        // Draft model: small KV cache (2048 max), 1 set (no CFG on draft)
        if (qw3lm_load(&ctx->draft, params->draft_model_path, 2048, 1)) {
            ctx->draft.use_flash_attn = params->use_fa;
            ctx->draft.clamp_fp16     = params->clamp_fp16;
            // Build partial LM head for Phase 2 audio codes
            qw3lm_build_partial_head(&ctx->draft, TOKEN_IM_END);
            ctx->draft_loaded = true;
            fprintf(stderr, "[Ace-LM] Draft model loaded: %dL H=%d, %.0fms\n",
                    ctx->draft.cfg.n_layers, ctx->draft.cfg.hidden_size, t_draft.ms());
        } else {
            fprintf(stderr, "[Ace-LM] WARNING: failed to load draft model, speculative decode disabled\n");
        }
    }

    return ctx;
}

// phase1_out: stop after phase 1 and hand back the enriched prompts (one per
// batch element, or one shared). Used by ace_lm_generate_multi; out may be
// null then.
static int lm_generate_impl(AceLm *                  ctx,
                            const AceRequest *       req,
                            int                      lm_batch_size,
                            AceRequest *             out,
                            const char *             dump_logits,
                            const char *             dump_tokens,
                            bool (*cancel)(void *),
                            void *                   cancel_data,
                            int                      mode,
                            std::vector<AcePrompt> * phase1_out) {
    lm_last_error.clear();
    if (!ctx || !req || (!out && !phase1_out) || lm_batch_size < 1) {
        return -1;
    }
    if (lm_batch_size > ctx->params.max_batch) {
        fprintf(stderr, "[Ace-LM] ERROR: lm_batch_size %d > max_batch %d\n", lm_batch_size, ctx->params.max_batch);
        return -1;
    }
    if (req->caption.empty()) {
        fprintf(stderr, "[Ace-LM] ERROR: caption is empty\n");
        return -1;
    }

    // Set TRT dispatch state for this generate call
#ifdef HOT_STEP_TRT
    s_use_trt = ctx->use_trt;
    s_trt_ctx = ctx->use_trt ? &ctx->lm_trt : nullptr;
#endif
#ifdef HOT_STEP_TRTLLM
    s_use_trtllm = ctx->use_trtllm;
    s_trtllm_ctx = ctx->use_trtllm ? &ctx->lm_trtllm : nullptr;
#endif

    // Acquire GPU LM from the store (GGML path). Skip when using TRT or TRT-LLM.
    Qwen3LM * model = nullptr;
    std::unique_ptr<ModelHandle> lm_guard;

    bool skip_ggml = false;
#ifdef HOT_STEP_TRT
    if (ctx->use_trt) skip_ggml = true;
#endif
#ifdef HOT_STEP_TRTLLM
    if (ctx->use_trtllm) skip_ggml = true;
#endif

    // Concept steering is a ggml-graph hook; the TRT/TRT-LLM engines are
    // prebuilt and have no equivalent injection point. Warn loudly rather than
    // silently generating unsteered audio — a silent no-op here is the exact
    // failure mode that made the adapter VRAM knob look dead for weeks.
    if (skip_ggml && g_hotstep_params.has_concepts("lm")) {
        fprintf(stderr,
                "[Concept] WARNING: LM concept steering requested but the LM is running on "
                "TensorRT — steering has no hook there and will NOT be applied. "
                "Disable the TRT LM path to use LM steering.\n");
    }

    if (!skip_ggml) {
        model = store_require_lm(ctx->store, ctx->lm_key);
        if (!model) {
            fprintf(stderr, "[Ace-LM] ERROR: store_require_lm failed\n");
            return -1;
        }
        lm_guard = std::make_unique<ModelHandle>(ctx->store, model);
    }

    // Runtime flags: safe to set on every require (cache-hit or fresh load).
    // These are GGML-specific; skip when TRT is active.
    if (model) {
        if (!ctx->params.use_fa) {
            model->use_flash_attn = false;
        }
        model->clamp_fp16 = ctx->params.clamp_fp16;

        // Fresh load only: allocate the partial LM head for phase2 audio codes.
        // Contiguous GPU tensor instead of ggml_view_2d on quantized weights.
        // Cached on the model itself, freed by qw3lm_free when the store evicts.
        if (!model->lm_head_buf) {
            qw3lm_build_partial_head(model, TOKEN_IM_END);
        }

        // Concept activation steering (CAA / TADA): stage this request's
        // "lm"-target vectors before any forward. Called on EVERY generate, not
        // just fresh loads — the model is cached across requests but steering is
        // per-request, so skipping this on a cache hit would leak the previous
        // request's concepts into an unsteered generation.
        qw3lm_steer_prepare(model);
    }

    // Vocab size: from GGML model or TRT/TRT-LLM constant
    int vocab_size;
    if (model) {
        vocab_size = model->cfg.vocab_size;
    }
#ifdef HOT_STEP_TRT
    else if (ctx->use_trt) {
        vocab_size = LM_TRT_VOCAB;
    }
#endif
#ifdef HOT_STEP_TRTLLM
    else if (ctx->use_trtllm) {
        vocab_size = LM_TRTLLM_VOCAB;
    }
#endif
    else {
        vocab_size = 217204; // fallback, shouldn't happen
    }

    // CPU-resident tokenizer and FSM template. Owned by the store, never
    // evicted. FSM must be copied before mutation since the template is shared.
    BPETokenizer * bpe = store_bpe(ctx->store, ctx->params.model_path);
    if (!bpe) {
        fprintf(stderr, "[Ace-LM] ERROR: store_bpe failed\n");
        return -1;
    }

    MetadataFSM * fsm_template = nullptr;
    if (ctx->params.use_fsm) {
        fsm_template = store_fsm(ctx->store, ctx->params.model_path, vocab_size);
        if (!fsm_template) {
            fprintf(stderr, "[Ace-LM] ERROR: store_fsm failed\n");
            return -1;
        }
    }

    // Local mutable FSM for this call. A copy is mandatory: force_field and
    // apply_mask mutate state that must not bleed across requests.
    MetadataFSM local_fsm;
    if (fsm_template) {
        local_fsm = *fsm_template;
    }

    Timer t_total;

    // mt19937 consumes the low 32 bits of lm_seed (resolved by caller).
    uint32_t seed = (uint32_t) req->lm_seed;

    // Resolve DiT seed (pass through to output for synth pipeline)
    long long dit_seed = req->seed;
    if (dit_seed < 0) {
        std::random_device rd;
        dit_seed = (int64_t) rd();
    }

    // Generation params from request
    float        temperature = req->lm_temperature;
    float        top_p       = req->lm_top_p;
    int          top_k       = req->lm_top_k;
    float        cfg_scale   = req->lm_cfg_scale;
    const char * neg_prompt  = req->lm_negative_prompt.c_str();

    // Copy request -> AcePrompt (internal LLM struct)
    AcePrompt ace      = {};
    ace.caption        = req->caption;
    ace.lyrics         = req->lyrics;
    ace.duration       = req->duration;
    ace.bpm            = req->bpm;
    ace.keyscale       = req->keyscale;
    ace.timesignature  = req->timesignature;
    ace.vocal_language = req->vocal_language;

    bool user_has_codes = !req->audio_codes.empty();
    bool need_lyrics    = ace.lyrics.empty();
    bool has_all_metas  = (ace.bpm > 0 && ace.duration > 0 && !ace.keyscale.empty() && !ace.timesignature.empty());
    bool need_fill      = need_lyrics || !has_all_metas;
    bool skip_codes     = (mode == LM_MODE_INSPIRE || mode == LM_MODE_FORMAT);

    std::vector<int>       prompt;
    std::vector<AcePrompt> aces;

    // ONE path: fill what's missing, then generate codes.
    // JSON is the instruction. Empty field = "fill it". Filled = "don't touch".
    if (user_has_codes && !skip_codes) {
        fprintf(stderr, "[LM-Generate] audio_codes present, skip LM\n");
    } else if (skip_codes || need_fill || req->use_cot_caption) {
        // inspire/format modes always run Phase 1 with their own instruction.
        // generate mode uses the inspire instruction when lyrics are empty.
        if (mode == LM_MODE_INSPIRE || (mode == LM_MODE_GENERATE && need_lyrics)) {
            std::string sys      = std::string("# Instruction\n") + LM_INSPIRE_INSTRUCTION + "\n";
            std::string user_msg = ace.caption;
            if (ace.lyrics == "[Instrumental]") {
                user_msg += "\n\ninstrumental: true";
            } else {
                user_msg += "\n\ninstrumental: false";
            }
            // Include vocal language in the text prompt so the LM has a
            // direct signal (the FSM also constrains it, but can desync
            // if the LM generates unexpected fields like "genres:").
            if (!ace.vocal_language.empty() && ace.vocal_language != "unknown") {
                user_msg += "\nlanguage: " + ace.vocal_language;
            }
            prompt = build_custom_prompt(*bpe, sys.c_str(), user_msg.c_str());
        } else if (mode == LM_MODE_FORMAT) {
            std::string sys      = std::string("# Instruction\n") + LM_FORMAT_INSTRUCTION + "\n";
            std::string user_msg = "# Caption\n" + ace.caption + "\n\n# Lyric\n" + ace.lyrics;
            prompt               = build_custom_prompt(*bpe, sys.c_str(), user_msg.c_str());
        } else {
            prompt = build_lm_prompt(*bpe, ace);
        }
        std::vector<int> uncond;

        // inspire/format always generate lyrics. generate mode: only when lyrics are empty.
        bool gen_lyrics = need_lyrics || skip_codes;

        // Disable CFG for ANY textual expansion (lyrics OR CoT reasoning),
        // as CFG distorts text logits and forces premature newlines.
        float fill_cfg   = (gen_lyrics || req->use_cot_caption) ? 1.0f : cfg_scale;
        float fill_top_p = top_p;
        int   fill_top_k = top_k;

        if (fill_cfg > 1.0f) {
            uncond = build_lm_prompt_uncond(*bpe, ace, neg_prompt);
        }

        local_fsm.reset();
        MetadataFSM * active_fsm = nullptr;

        if (ctx->params.use_fsm) {
            // FSM constrains CoT metadata (bpm/dur/key/lang/tsig).
            // CAPTION_VALUE is free-form (only blocks audio codes).
            // Lyrics after </think> are unconstrained.
            // Force user-provided values into the KV cache so the LM
            // generates lyrics and codes conditioned on the right metadata.

            // Caption lock (use_cot_caption=false): skip the caption zone
            // in CoT, the user-provided caption stays untouched and the LM
            // sees it via the user prompt block.
            // Inspire mode regenerates the caption from scratch, so the
            // lock is ignored there.
            local_fsm.skip_caption = !req->use_cot_caption && (mode != LM_MODE_INSPIRE);

            if (ace.bpm > 0) {
                local_fsm.force_field(*bpe, MetadataFSM::BPM_VALUE, std::to_string(ace.bpm));
            }
            if (ace.duration > 0) {
                local_fsm.force_field(*bpe, MetadataFSM::DURATION_VALUE, std::to_string((int) ace.duration));
            }
            if (!ace.keyscale.empty()) {
                local_fsm.force_field(*bpe, MetadataFSM::KEYSCALE_VALUE, ace.keyscale);
            }
            if (!ace.vocal_language.empty() && ace.vocal_language != "unknown") {
                local_fsm.force_field(*bpe, MetadataFSM::LANGUAGE_VALUE, ace.vocal_language);
            }
            if (!ace.timesignature.empty()) {
                local_fsm.force_field(*bpe, MetadataFSM::TIMESIG_VALUE, ace.timesignature);
            }
            active_fsm = &local_fsm;
        }

        const char * mode_name = skip_codes ? (mode == LM_MODE_INSPIRE ? "inspire" : "format") : "fill";
        fprintf(stderr, "[LM-Generate] mode=%s lyrics=%s metas=%s | %zu tokens, CFG: %.2f, N=%d\n", mode_name,
                gen_lyrics ? "generate" : "keep", has_all_metas ? "complete" : "fill gaps", prompt.size(), fill_cfg,
                lm_batch_size);

        if (!lm_has_model(model)) {
            return -1;
        }
        auto phase1_texts = generate_phase1_batch(model, bpe, prompt, 2048, temperature, fill_top_p, fill_top_k, seed,
                                                  lm_batch_size, active_fsm, gen_lyrics, fill_cfg,
                                                  uncond.empty() ? nullptr : &uncond, !gen_lyrics, cancel, cancel_data);
        if (phase1_texts.empty()) {
            return -1;
        }

        // inspire mode: empty base so the LM output overwrites everything.
        // format/generate: gap fill, user metadata preserved.
        AcePrompt parse_base = (mode == LM_MODE_INSPIRE) ? AcePrompt{} : ace;

        // Inspire ignores the caption lock end to end: sampling regenerates
        // and parsing accepts. Other modes honor the user flag.
        bool parse_use_cot_caption = (mode == LM_MODE_INSPIRE) ? true : req->use_cot_caption;
        parse_phase1_into_aces(phase1_texts, parse_base, aces, seed, mode_name, gen_lyrics, parse_use_cot_caption);

        // Degenerate-caption guard (2026-08-11). Phase-1 text sampling has no
        // repetition penalty (apply_code_rep_penalty is audio-codes only) and
        // the captions adapters learned to write are ~320 tokens long, so a
        // run occasionally collapses into a repeated chunk and/or emits
        // invalid UTF-8. That is not merely cosmetic: the enriched caption
        // becomes the DiT's text conditioning for the whole song, and bad
        // bytes used to make the entire LM result serialize as "[]".
        //
        // REJECT, never re-sample: changing Phase-1 sampling would move the
        // distribution every adapter calibration score was measured under. A
        // healthy caption takes this branch never and is bit-identical.
        for (auto & a : aces) {
            if (a.caption.empty() || a.caption == ace.caption) {
                continue;  // nothing generated here to distrust
            }
            std::string why;
            size_t      salvage = a.caption.size();
            if (!caption_is_degenerate(a.caption, &why, &salvage)) {
                continue;
            }
            if (!ace.caption.empty()) {
                fprintf(stderr, "[LM-Phase1] degenerate caption (%s) — restoring the request caption\n", why.c_str());
                a.caption = ace.caption;
            } else if (salvage > 0 && salvage < a.caption.size()) {
                // Nothing to restore (inspire mode / no user caption): keep the
                // clean prefix rather than shipping the loop into the DiT.
                fprintf(stderr, "[LM-Phase1] degenerate caption (%s) — truncating to the clean prefix (%zu/%zu bytes)\n",
                        why.c_str(), salvage, a.caption.size());
                a.caption.resize(salvage);
                while (!a.caption.empty() && isspace((unsigned char) a.caption.back())) {
                    a.caption.pop_back();
                }
            } else {
                fprintf(stderr, "[LM-Phase1] degenerate caption (%s) and nothing to fall back to — keeping it\n",
                        why.c_str());
            }
        }

        // Caption preservation: the LM may enrich the user caption, but
        // never silently delete it. If the merge ended up with an empty
        // caption while the request had one, restore the request value.
        if (!ace.caption.empty()) {
            for (auto & a : aces) {
                if (a.caption.empty()) {
                    a.caption = ace.caption;
                }
            }
        }

        int n_kv_reset = (fill_cfg > 1.0f) ? 2 * lm_batch_size : lm_batch_size;
        for (int i = 0; i < n_kv_reset; i++) {
            lm_reset_kv(model, i);
        }
    }

    if (aces.empty()) {
        aces = { ace };
    }
    if (phase1_out) {
        *phase1_out = std::move(aces);
        return 0;
    }

    // Debug: dump tokens/logits
    if (!user_has_codes && (dump_logits || dump_tokens)) {
        std::string cot        = build_cot_yaml(aces[0]);
        auto        dbg_prompt = build_lm_prompt_with_cot(*bpe, aces[0], cot);

        if (dump_tokens) {
            FILE * f = fopen(dump_tokens, "w");
            if (f) {
                for (size_t j = 0; j < dbg_prompt.size(); j++) {
                    fprintf(f, "%s%d", j ? "," : "", dbg_prompt[j]);
                }
                fprintf(f, "\n");
                fclose(f);
                fprintf(stderr, "[LM-Debug] Tokens -> %s (%zu)\n", dump_tokens, dbg_prompt.size());
            }
        }
        if (dump_logits && lm_has_model(model)) {
            if (!lm_prompt_fits(model, (int) dbg_prompt.size())) {
                return -1;
            }
            std::vector<float> dbg_logits(vocab_size);
            lm_forward(model, dbg_prompt.data(), (int) dbg_prompt.size(), 0, dbg_logits.data());
            FILE * f = fopen(dump_logits, "wb");
            if (f) {
                fwrite(dbg_logits.data(), sizeof(float), vocab_size, f);
                fclose(f);
                fprintf(stderr, "[LM-Debug] Logits -> %s (%d floats, argmax=%d)\n", dump_logits, vocab_size,
                        (int) (std::max_element(dbg_logits.begin(), dbg_logits.end()) - dbg_logits.begin()));
            }
            lm_reset_kv(model, 0);
        }
    }

    // Phase 2: generate audio codes (skip for inspire/format modes)
    std::vector<std::string> batch_codes(lm_batch_size);
    if (skip_codes) {
        fprintf(stderr, "[LM-Generate] %s mode, no audio code generation\n",
                mode == LM_MODE_INSPIRE ? "Inspire" : "Format");
    } else if (!user_has_codes) {
        LmCodeSampling cs;
        cs.min_p       = req->lm_min_p;
        cs.cfg.min_p   = req->lm_cfg_min_p;
        cs.cfg.logprob = req->lm_cfg_logprob;
        cs.cfg.rescale = req->lm_cfg_rescale;
        if (cs.min_p > 0.0f || cs.cfg.any()) {
            fprintf(stderr, "[LM-Sample] min_p=%.3f cfg_min_p=%.3f cfg_logprob=%d cfg_rescale=%.2f\n", cs.min_p,
                    cs.cfg.min_p, (int) cs.cfg.logprob, cs.cfg.rescale);
        }
        CodeRepPenalty rep;
        rep.penalty     = req->lm_rep_penalty;
        rep.window      = req->lm_rep_window;
        rep.mode        = lm_rep_mode_from_name(req->lm_rep_mode);
        rep.dry_base    = req->lm_dry_base;
        rep.dry_min_len = req->lm_dry_min_len;
        if (rep.penalty > 1.0f) {
            if (rep.mode == LM_REP_DRY) {
                fprintf(stderr, "[LM-Rep] mode=dry penalty=%.3f window=%d (%.1f s @5Hz) base=%.2f min_len=%d\n",
                        rep.penalty, rep.window, rep.window / 5.0f, rep.dry_base, rep.dry_min_len);
            } else {
                fprintf(stderr, "[LM-Rep] mode=%s penalty=%.3f window=%d (%.1f s @5Hz)\n",
                        rep.mode == LM_REP_FREQUENCY ? "frequency" : "presence", rep.penalty, rep.window,
                        rep.window / 5.0f);
            }
        }

        const int code_hz = model ? model->cfg.audio_code_hz : ctx->audio_code_hz;

        // TRT-LLM Executor: highest priority, N=1 only
#ifdef HOT_STEP_TRTLLM
        if (ctx->use_trtllm && lm_batch_size == 1) {
            const char * neg = (neg_prompt && neg_prompt[0]) ? neg_prompt : nullptr;
            batch_codes = run_phase2_trtllm(&ctx->lm_trtllm, *bpe, aces[0],
                                             temperature, top_p, top_k, seed, cfg_scale,
                                             req->lm_cfg_cutoff_ratio, neg, code_hz, cancel, cancel_data, rep, cs);
        } else
#endif
        // Speculative decode: draft model available + batch_size=1. The target is
        // checked on the GGML model, which a TensorRT LM does not load.
        if (ctx->draft_loaded && model && lm_batch_size == 1) {
            const char * neg = (neg_prompt && neg_prompt[0]) ? neg_prompt : nullptr;
            // The speculative path has never applied the repetition penalty:
            // draft and target sample from different distributions, and
            // penalising only one side breaks the acceptance test. Say so
            // rather than letting the knob silently do nothing.
            if (cs.min_p > 0.0f || cs.cfg.any()) {
                fprintf(stderr,
                        "[LM-Sample] WARNING speculative decode is active and does not support lm_min_p or the CFG "
                        "extras (lm_cfg_min_p / lm_cfg_logprob / lm_cfg_rescale) for the same reason; they are "
                        "IGNORED for this generation.\n");
            }
            if (rep.penalty > 1.0f) {
                fprintf(stderr,
                        "[LM-Rep] WARNING speculative decode is active (draft model loaded, batch=1) and does not "
                        "support the repetition penalty — it will be IGNORED for this generation. Unload the draft "
                        "model or use lm_batch_size > 1 to get it back.\n");
            }
            batch_codes = run_phase2_speculative(model, &ctx->draft, *bpe, aces[0],
                                                  temperature, top_p, top_k, seed, cfg_scale,
                                                  req->lm_cfg_cutoff_ratio, neg, code_hz, cancel, cancel_data);
        } else {
            if (!lm_has_model(model)) {
                return -1;
            }
            batch_codes = run_phase2_batch(model, *bpe, aces, temperature, top_p, top_k, seed, lm_batch_size, cfg_scale,
                                           req->lm_cfg_cutoff_ratio,
                                           neg_prompt, ctx->params.use_batch_cfg, code_hz, cancel, cancel_data, rep,
                                           cs);
        }
        if (batch_codes.empty()) {
            return -1;
        }
    } else {
        fprintf(stderr, "[LM-Generate] User audio_codes present, no code generation\n");
    }

    // Write N output requests
    for (int b = 0; b < lm_batch_size; b++) {
        out[b]                = *req;
        const AcePrompt & a   = aces[b < (int) aces.size() ? b : 0];
        out[b].caption        = a.caption;
        out[b].lyrics         = a.lyrics;
        out[b].bpm            = a.bpm;
        out[b].duration       = a.duration;
        out[b].keyscale       = a.keyscale;
        out[b].timesignature  = a.timesignature;
        out[b].vocal_language = a.vocal_language;
        if (!batch_codes[b].empty()) {
            out[b].audio_codes = batch_codes[b];
        }
        out[b].seed          = dit_seed + b;
        out[b].seed_b        = req->seed_b >= 0 ? req->seed_b + b : -1;
        out[b].lm_seed       = req->lm_seed + b;
        out[b].lm_batch_size = 1;  // each output is a standalone enriched request

        // Backend-driven flag: report what was actually applied. Inspire
        // always regenerates the caption regardless of the input lock,
        // so the response reflects the effective state and the UI toggle
        // updates itself to match reality.
        if (mode == LM_MODE_INSPIRE) {
            out[b].use_cot_caption = true;
        }
    }

    fprintf(stderr, "[Ace-LM] Total %.0fms | seed=%lld\n", t_total.ms(), dit_seed);
    return 0;
}

int ace_lm_generate(AceLm *            ctx,
                    const AceRequest * req,
                    int                lm_batch_size,
                    AceRequest *       out,
                    const char *       dump_logits,
                    const char *       dump_tokens,
                    bool (*cancel)(void *),
                    void * cancel_data,
                    int    mode) {
    return lm_generate_impl(ctx, req, lm_batch_size, out, dump_logits, dump_tokens, cancel, cancel_data, mode,
                            nullptr);
}

const char * ace_lm_batch_mismatch(const AceRequest * a, const AceRequest * b) {
#define LM_SAME(f)         \
    if (!(a->f == b->f)) { \
        return #f;         \
    }
    LM_SAME(lm_mode)
    LM_SAME(lm_model)
    LM_SAME(lm_adapter)
    LM_SAME(lm_adapter_scale)
    LM_SAME(lm_temperature)
    LM_SAME(lm_cfg_scale)
    LM_SAME(lm_cfg_cutoff_ratio)
    LM_SAME(lm_top_p)
    LM_SAME(lm_top_k)
    LM_SAME(lm_min_p)
    LM_SAME(lm_cfg_min_p)
    LM_SAME(lm_cfg_logprob)
    LM_SAME(lm_cfg_rescale)
    LM_SAME(lm_rep_penalty)
    LM_SAME(lm_rep_window)
    LM_SAME(lm_rep_mode)
    LM_SAME(lm_dry_base)
    LM_SAME(lm_dry_min_len)
    LM_SAME(lm_negative_prompt)
#undef LM_SAME
    return nullptr;
}

int ace_lm_generate_multi(AceLm *            ctx,
                          const AceRequest * reqs,
                          int                n_reqs,
                          AceRequest *       out,
                          bool (*cancel)(void *),
                          void * cancel_data) {
    if (!ctx || !reqs || !out || n_reqs < 1) {
        return -1;
    }
    std::vector<int> per(n_reqs);
    int              N = 0;
    for (int r = 0; r < n_reqs; r++) {
        per[r] = std::max(1, reqs[r].lm_batch_size);
        // Checked before adding, so a huge count cannot wrap the sum below the cap.
        if (per[r] > ctx->params.max_batch - N) {
            fprintf(stderr, "[Ace-LM] ERROR: mixed batch exceeds max_batch %d at request %d\n",
                    ctx->params.max_batch, r);
            return -1;
        }
        N += per[r];
        if (const char * f = ace_lm_batch_mismatch(&reqs[0], &reqs[r])) {
            fprintf(stderr, "[Ace-LM] ERROR: mixed batch request %d differs in %s\n", r, f);
            return -1;
        }
        if (!reqs[r].audio_codes.empty() || reqs[r].caption.empty()) {
            fprintf(stderr, "[Ace-LM] ERROR: mixed batch request %d has audio_codes or no caption\n", r);
            return -1;
        }
    }
    if (n_reqs == 1) {
        return ace_lm_generate(ctx, reqs, per[0], out, NULL, NULL, cancel, cancel_data, LM_MODE_GENERATE);
    }

    // TensorRT LMs and speculative decode only run one song at a time: run
    // each request on its own there, so it keeps the path it takes alone.
    bool one_by_one = ctx->draft_loaded;
#ifdef HOT_STEP_TRT
    one_by_one = one_by_one || ctx->use_trt;
#endif
#ifdef HOT_STEP_TRTLLM
    one_by_one = one_by_one || ctx->use_trtllm;
#endif
    if (one_by_one) {
        fprintf(stderr, "[Ace-LM] Mixed batch of %d requests runs one by one (TensorRT or draft LM)\n", n_reqs);
        for (int r = 0, o = 0; r < n_reqs; o += per[r], r++) {
            if (ace_lm_generate(ctx, &reqs[r], per[r], out + o, NULL, NULL, cancel, cancel_data, LM_MODE_GENERATE)) {
                return -1;
            }
        }
        return 0;
    }

    // Hold the LM across both phases: each phase-1 call requires it again,
    // and under EVICT_STRICT a release to zero would unload it in between.
    Qwen3LM * model = store_require_lm(ctx->store, ctx->lm_key);
    if (!model) {
        fprintf(stderr, "[Ace-LM] ERROR: store_require_lm failed\n");
        return -1;
    }
    ModelHandle lm_guard(ctx->store, model);
    Timer       t_total;

    // Phase 1 runs per request, through the same code a request takes alone.
    // ponytail: phase 1 is serial (about 1.5 s a song on a 3090 with lyrics
    // given); batch it too if songs without lyrics make it dominate.
    std::vector<AcePrompt> aces;
    std::vector<uint32_t>  seeds;
    std::vector<float>     durations;  // the longest song of each request, as run_phase2_batch takes it alone
    std::vector<int64_t>   dit_seeds(n_reqs);
    for (int r = 0; r < n_reqs; r++) {
        std::vector<AcePrompt> a;
        if (lm_generate_impl(ctx, &reqs[r], per[r], NULL, NULL, NULL, cancel, cancel_data, LM_MODE_GENERATE, &a)) {
            return -1;
        }
        dit_seeds[r] = reqs[r].seed;
        if (dit_seeds[r] < 0) {
            std::random_device rd;
            dit_seeds[r] = (int64_t) rd();
        }
        float longest = a[0].duration;
        for (const AcePrompt & e : a) {
            longest = std::max(longest, e.duration);
        }
        for (int b = 0; b < per[r]; b++) {
            aces.push_back(a[b < (int) a.size() ? b : 0]);
            seeds.push_back((uint32_t) reqs[r].lm_seed + (uint32_t) b);
            durations.push_back(longest);
        }
    }

    BPETokenizer * bpe = store_bpe(ctx->store, ctx->params.model_path);
    if (!bpe) {
        return -1;
    }
    const AceRequest & q = reqs[0];
    LmCodeSampling     cs;
    cs.min_p       = q.lm_min_p;
    cs.cfg.min_p   = q.lm_cfg_min_p;
    cs.cfg.logprob = q.lm_cfg_logprob;
    cs.cfg.rescale = q.lm_cfg_rescale;
    CodeRepPenalty rep;
    rep.penalty     = q.lm_rep_penalty;
    rep.window      = q.lm_rep_window;
    rep.mode        = lm_rep_mode_from_name(q.lm_rep_mode);
    rep.dry_base    = q.lm_dry_base;
    rep.dry_min_len = q.lm_dry_min_len;

    fprintf(stderr, "[LM-Generate] mixed batch: %d requests, %d songs\n", n_reqs, N);
    std::vector<std::string> codes =
        run_phase2_batch(model, *bpe, aces, q.lm_temperature, q.lm_top_p, q.lm_top_k, seeds[0], N, q.lm_cfg_scale,
                         q.lm_cfg_cutoff_ratio, q.lm_negative_prompt.c_str(), ctx->params.use_batch_cfg,
                         model->cfg.audio_code_hz, cancel, cancel_data, rep, cs, &seeds, &durations);
    if (codes.empty()) {
        return -1;
    }

    // The same outputs ace_lm_generate writes for each request alone.
    for (int r = 0, o = 0; r < n_reqs; o += per[r], r++) {
        for (int b = 0; b < per[r]; b++) {
            AceRequest &      x = out[o + b];
            const AcePrompt & a = aces[o + b];
            x                   = reqs[r];
            x.caption           = a.caption;
            x.lyrics            = a.lyrics;
            x.bpm               = a.bpm;
            x.duration          = a.duration;
            x.keyscale          = a.keyscale;
            x.timesignature     = a.timesignature;
            x.vocal_language    = a.vocal_language;
            if (!codes[o + b].empty()) {
                x.audio_codes = codes[o + b];
            }
            x.seed          = dit_seeds[r] + b;
            x.seed_b        = reqs[r].seed_b >= 0 ? reqs[r].seed_b + b : -1;
            x.lm_seed       = reqs[r].lm_seed + b;
            x.lm_batch_size = 1;
        }
    }
    fprintf(stderr, "[Ace-LM] Total %.0fms | mixed batch of %d\n", t_total.ms(), N);
    return 0;
}

std::string ace_lm_last_error() {
    return std::exchange(lm_last_error, {});
}

void ace_lm_free(AceLm * ctx) {
    if (!ctx) {
        return;
    }
#ifdef HOT_STEP_TRT
    if (ctx->use_trt) {
        lm_trt_free(&ctx->lm_trt);
        ctx->use_trt = false;
        s_use_trt = false;
        s_trt_ctx = nullptr;
        fprintf(stderr, "[Ace-LM] TRT LM freed\n");
    }
#endif
#ifdef HOT_STEP_TRTLLM
    if (ctx->use_trtllm) {
        lm_trtllm_free(&ctx->lm_trtllm);
        ctx->use_trtllm = false;
        s_use_trtllm = false;
        s_trtllm_ctx = nullptr;
        fprintf(stderr, "[Ace-LM] TRT-LLM Executor freed\n");
    }
#endif
    if (ctx->draft_loaded) {
        qw3lm_free(&ctx->draft);
        ctx->draft_loaded = false;
        fprintf(stderr, "[Ace-LM] Draft model freed\n");
    }
    delete ctx;
}

const ModelKey * ace_lm_lm_key(const AceLm * ctx) {
    return ctx ? &ctx->lm_key : nullptr;
}
