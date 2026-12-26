#pragma once
// yue2/yue2-request.h — YuE2 synth request parsing + default resolution.
// Milestone M7, docs/plans/yue2/06-engine-port-plan.md §7.
//
// HOT-Step file (no acestep.cpp analog). Scope: JSON in, typed Yue2Request
// out. No GGML, no VRAM, no tokenizer call — cheap enough to run on a cold
// server (mirrors mm3-request.h's own "text work only" posture).
//
// NOT reused from mm3-request.h: its ~500 lines of MM3-Structured-Caption
// text hygiene (_clean_caption/_normalize_lyrics-equivalents) do not apply —
// YuE2's own prompt assembly (yue2-tokenizer.h's yue2_assemble_text) is a
// literal "[Tags]\n{style}\n[Lyrics]\n{lyrics}\n" block with no cleaning step
// at all (06-engine-port-plan.md §7). REUSED: the typed-JSON-field-reader
// shape (mm3_req_num/mm3_req_str's "fail loudly on a type mismatch, silently
// default when absent" contract) — copied here as yue2_req_num/yue2_req_str
// rather than shared, since mm3-request.h is minimax/-scoped and not meant
// to be included from engine/src/yue2/.
//
// Request text (style/lyrics/abc) is assumed ALREADY NFC-normalized by the
// caller (Node), per yue2-tokenizer.h's own file-header convention — this
// file does not re-normalize anything.

#include "lm-cfg-extras.h"  // LmCfgExtras (cfg_min_p / cfg_logprob / cfg_rescale)
#include "yue2-guide.h"     // Yue2GuideParams (guide_*)
#include "yue2-model.h"     // Yue2VaeVariant, Yue2LmConfig
#include "yue2-tokenizer.h" // Yue2Cot, yue2_cot_from_name

#include "yyjson.h"

#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <utility>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

enum Yue2NoiseSource { YUE2_NOISE_NATIVE = 0, YUE2_NOISE_FIXTURE = 1 };

// Longest song a request may ask for: 15 min at 25 frames/s. The checkpoint's
// own default stays 9000 (6 min); the model context (24576) is the real limit
// and the semantic stage clamps to it per prompt.
static constexpr int YUE2_MAX_SONG_FRAMES = 22500;

// Batch ceilings. Songs decode in lockstep, so B multiplies every AR step's
// KV traffic; variations solve in one NAR graph, so M multiplies the latent
// block. Same caps upstream ships (--max-batch 4, variations 9).
static constexpr int YUE2_MAX_LM_BATCH    = 4;
static constexpr int YUE2_MAX_SYNTH_BATCH = 9;
// A plan_only request holds no semantic cache and no NAR, only the plan's own
// (~0.6 GB of KV per song at the 4096-token cap), so the auto-replan loop can
// draw twice as many scores in one pass.
static constexpr int YUE2_MAX_PLAN_BATCH = 8;

// Per-stage sampler overrides (the LM tab). -1 = keep the checkpoint's own
// GGUF-declared value (yue2.sampling.<stage>.*), which the pipeline reads
// first; only fields the request set replace it. Wire keys are
// plan_<field> / semantic_<field>.
struct Yue2StageOverride {
    float temperature        = -1.0f;
    float top_p              = -1.0f;
    int   top_k              = -1;
    float repetition_penalty = -1.0f;
    int   penalty_window     = -1;
    int   min_tokens         = -1;
    int   max_tokens         = -1;
    float min_p              = -1.0f;
};

// One song of a coalesced batch ("songs": [...]): its own prompt, score and
// seeds, everything else shared with the request. Queued jobs from different
// callers render as one AR batch this way, which is where the throughput win
// is (every decode step serves B streams for about the price of one).
struct Yue2SongSpec {
    std::string style;
    std::string lyrics;
    std::string abc;
    bool        abc_provided       = false;
    uint64_t    seed               = 0;
    bool        seed_present       = false;
    uint64_t    noise_seed         = 0;
    bool        noise_seed_present = false;
    int         plan_bpm           = 0;  // Yue2Request::plan_bpm for this song
};

// C6 lyric schedule (yue2-lyric-schedule.h): one entry per timed score
// section. Off unless the request carries "lyric_schedule".
struct Yue2LyricSection {
    double  start_sec = 0.0;             // first Vocal note on the score clock
    int64_t lyric_c0 = 0, lyric_c1 = 0;  // codepoints into the request lyrics
    std::vector<std::pair<int64_t, int64_t>> abc;  // codepoint spans into the request abc (section lines, no fields)
};

// An improvised stretch of a section-by-section take: while the composer
// writes frames in [from_sec, to_sec) these lyric and score spans are hidden
// whatever the sections say, so it plays from the style and what it already
// played instead of the lead sheet.
struct Yue2BlindWindow {
    double from_sec = 0.0, to_sec = 0.0;
    std::vector<std::pair<int64_t, int64_t>> lyric;  // codepoint spans into the request lyrics
    std::vector<std::pair<int64_t, int64_t>> abc;    // codepoint spans into the request abc
};

struct Yue2LyricSchedule {
    bool   on       = false;
    float  bias     = -INFINITY;  // additive attention bias on hidden rows; -inf = hard mask
    bool   abc      = false;      // also hide the section's ABC lines
    double lead_sec = 0.0;        // reveal a section this long before its first note
    int    behind   = -1;         // hide sections this many before the current one; -1 = never
    std::vector<Yue2LyricSection> sections;
    std::vector<Yue2BlindWindow>  blind;
};

struct Yue2Request {
    std::string id = "yue2";
    Yue2StageOverride plan;      // ABC / lead-sheet stage
    Yue2StageOverride semantic;  // codec stage
    std::string style;
    std::string lyrics;
    Yue2Cot     cot = YUE2_COT_OFF;
    // Per-song prompts. Non-empty overrides style/lyrics/abc/seed/noise_seed
    // and lm_batch_size (= songs.size()); song b's missing seed is seed + b.
    std::vector<Yue2SongSpec> songs;

    std::string abc;               // externally-supplied ABC text; skips the plan stage's model call
    bool        abc_provided = false;
    // Stop after the plan stage and return only the ABC score (no semantic/
    // NAR/VAE work, no audio). The score-preview flow: plan once, let the
    // user look at it, then re-submit the same request with `abc` set.
    bool        plan_only = false;
    // plan_only + abc: the abc is a kept score prefix ending in the label line
    // ("% chorus\n") of the section to write. The planner prefills it, writes
    // that one section and stops at the next line starting with '%'. The
    // result is the prefix byte-for-byte plus the new section.
    bool        plan_continue = false;
    // Follow the lyrics' section tags: the plan gets one section per tag, in
    // tag order, each labelled with the tag's own text ("% Verse 1"). A song
    // whose lyrics have no tags plans freely. Ignored under plan_continue.
    bool        plan_follow_tags = false;
    // Tempo of the planned score, 0 = the planner's own. The planner's "Q:" line
    // is written with this number before it draws a note, so the melody is
    // composed for the tempo. Ignored under plan_continue and with a supplied abc.
    int         plan_bpm = 0;
    // Stop after the semantic stage: the result is the raw codec id stream as
    // a JSON array, no NAR, no VAE, no audio. A training-time probe of the
    // planner (the AR half) alone.
    bool        semantic_only = false;
    // When the semantic (composer) stage runs to its cap instead of ending
    // the song, redraw that song's seed and compose again, up to this many
    // times, before the NAR runs. 0 = render whatever came out. A plan that
    // is healthy can still be composed into a six-minute runaway; this
    // catches that in the seconds the stage costs, not the minutes a render does.
    int         semantic_retries = 0;
    // A song whose composition runs past plan_cutoff x the plan's own length
    // (bars x beats / tempo) plus 20 s counts as a runaway there, instead of at
    // the stage's 9000-frame cap. 0 = off. The default 1.5 cut 1 of 64 saved
    // songs (2026-09-28), and that one ran 168 s against a 67 s plan.
    float       plan_cutoff = 1.5f;
    // Runtime only, never parsed: the job's drop mask (POST /job?drop_songs=).
    // Bit b set = song b left the batch (its queue entry was removed), so the
    // plan and compose loops end it at once and the render leaves it out.
    const std::atomic<uint32_t> * songs_dropped = nullptr;
    // The job's model pick (#204), parsed by yue2_handle_synth with the same
    // rules as POST /yue2/select-model. The work thread applies it at job
    // start when it differs from what is wanted now, after the NAR lane has
    // drained. Not given = render with the current pick (older clients).
    std::vector<Yue2AdapterSpec> lm_adapter;
    bool                         lm_adapter_given = false;
    std::string                  lm_type;
    bool                         lm_type_given = false;

    uint64_t seed         = 0;
    bool     seed_present = false;
    // ── Batching (doc 30 #6, upstream 2d21090f's shape) ─────────────────
    // lm_batch_size songs render from one request, song i drawing its plan
    // and its semantic stream with seed + i; synth_batch_size noise
    // variations per song, variation j drawing its NAR noise with
    // noise_seed + j. Tracks come out song-major; each carries the seeds it
    // consumed so a single-track replay ({seed, noise_seed}) reproduces it.
    int      lm_batch_size      = 1;  // 1..YUE2_MAX_LM_BATCH
    int      synth_batch_size   = 1;  // 1..YUE2_MAX_SYNTH_BATCH
    uint64_t noise_seed         = 0;  // resolved to `seed` when absent
    bool     noise_seed_present = false;
    // Training previews only: 0 retains the model's normal semantic limit.
    // This bounds work rather than trimming a full-song render afterward.
    int preview_max_frames = 0;
    // Section-by-section takes: the NAR and VAE start at this codec frame
    // (clamped to the stream), so a take renders only its lead-in and new part
    // instead of the whole song. The composer still reads every frame. Each
    // track reports the frame its audio starts at. 0 renders everything.
    int render_from_frame = 0;

    float cfg_scale         = 0.0f;  // resolved by yue2_request_resolve_defaults if not present
    bool  cfg_scale_present = false;
    // Dual guidance on the music tokens: the lyrics' own scale. Negative, or
    // equal to cfg_scale, keeps the two-stream blend above. Any other value
    // adds a third stream, the prompt with an empty lyrics section, and mixes
    // U + cfg_scale * (S - U) + cfg_lyrics * (C - S).
    float cfg_lyrics = -1.0f;

    int         ode_steps = 0;  // 0 = use the checkpoint's own GGUF default (resolved below)
    std::string ode_method;     // "" = checkpoint default ("midpoint"); only "midpoint" is implemented
    std::string nar_solver;     // optional Lua solver; empty preserves native midpoint
    std::string nar_scheduler;  // optional Lua scheduler; empty preserves uniform grid
    std::unordered_map<std::string, std::string> plugin_params;

    // Step-level velocity caching for the NAR midpoint solver (mirrors
    // hot-step-params.h's cache_ratio for ACE-Step's DiT sampler): skip the
    // network evaluation for a fraction of the middle ODE steps and reuse the
    // last real step's velocity instead. 0 = off (every step computed for
    // real, default/original behaviour). Unvalidated quality tradeoff.
    float nar_cache_ratio = 0.0f;

    // Cap on the NAR chunk length in frames (25 per second). 0 = the
    // reference's size, one chunk for a normal song. Adapter decoders train on
    // 1500-frame crops, so past that point in a single chunk they run on
    // positions they never trained on (late-song timbre drift, 2026-09-24).
    // Chunks under the cap are balanced, so the last one is never a scrap.
    int nar_chunk_frames = 0;

    // Supplied semantic codes (raw codec ids, 0..32767): the composer does
    // not sample; it prefills these teacher-forced, so the decoder renders
    // exactly this stream. A round trip: tokenize real audio, render it back
    // (decoder A/B, e.g. with or without the tokenizer's companion adapter).
    // Single song, single variation. Empty = normal generation.
    std::vector<int32_t> codec_ids;
    // With codec_ids: keep composing after them instead of stopping. The
    // supplied codes are a prefix (a saved render cut at a section boundary),
    // prefilled under the unchanged prompt and score; sampling picks up at
    // frame codec_ids.size(). No semantic_retries. A batch (lm_batch_size or
    // "songs", up to YUE2_MAX_LM_BATCH) gives every song the same prefix;
    // each song composes on with its own seed.
    bool continue_codec_ids = false;

    // ── Ending controls, semantic stage only (2026-09-15) ────────────────
    // Measured on the adapter ladders (_LISTENING/2026-09-14/RESULTS.md, 77/83):
    // a trained AR reaches its ending and MUSIC_END then loses the draw to a
    // codec token, after which the stream drones to the frame cap. Two knobs,
    // both off by default so the stock model's behaviour is untouched:
    //   end_threshold  in (0,1]: stop when the sampler's own distribution
    //                  (after mask, penalty, temperature, top-k/top-p) puts at
    //                  least this much mass on MUSIC_END. 0 = off.
    //   end_bias       additive logit bias on MUSIC_END, applied from
    //                  end_bias_from_sec of generated audio and ramping
    //                  linearly to full strength over end_bias_ramp_sec. 0 = off.
    // Both respect min_tokens (END stays blocked before it).
    Yue2LyricSchedule lyric_schedule;

    float end_threshold    = 0.0f;
    float end_bias         = 0.0f;
    float end_bias_from_sec = 0.0f;
    float end_bias_ramp_sec = 0.0f;

    // Opt-in CFG refinements (lm-cfg-extras.h). All off = the reference blend.
    LmCfgExtras cfg_x;

    // Source-audio guidance for the semantic stage (yue2-guide.h). Off unless
    // guide_path is set; the file comes from `ace-train yue2-guide`.
    Yue2GuideParams guide;

    Yue2VaeVariant vae_variant = YUE2_VAE_STANDARD;

    // VAE decode tile cap in latent frames, set by the server from the
    // spawn-time --vae-chunk (the VAE Chunk Size setting), not from JSON.
    // 0 = no cap. Only ever lowers the tile core below its own 512 (#350).
    int vae_chunk = 0;

    // Validator-only (docs/plans/yue2/06-engine-port-plan.md §7): absent from
    // any user-facing UI. "fixture" requires noise_fixture_path to hold a raw
    // little-endian FP32 buffer of exactly total_frames*latent_dim values,
    // whole-song, no per-chunk reseed — there is deliberately no RNG
    // fallback on a mismatch (fails the request outright).
    Yue2NoiseSource noise_source = YUE2_NOISE_NATIVE;
    std::string     noise_fixture_path;

    // ---- HOT-Step: Lua postprocess hook (fork addition) ----
    // Name of a registered Lua postprocess plugin to route the VAE tiled
    // decode through, instead of the built-in yue2_vae_decode_tiled path.
    // "" (default) = built-in decode, byte-identical to before this field
    // existed. Mirrors ACE's request.h postprocess_plugin field and SA3's
    // Sa3PluginParams::postprocess_plugin (sa3-refine.h). See
    // yue2_run_vae_stage (yue2-pipeline.h) for the attach point.
    std::string postprocess_plugin;
    // The plugin reads the request's existing plugin_params map above.
    // ---- end HOT-Step: Lua postprocess hook ----
};

static bool yue2_req_num(yyjson_val * root, const char * key, double * out, bool * present, std::string * err) {
    *present       = false;
    yyjson_val * v = root ? yyjson_obj_get(root, key) : nullptr;
    if (!v || yyjson_is_null(v)) {
        return true;
    }
    if (!yyjson_is_num(v)) {
        if (err) {
            *err = std::string("\"") + key + "\" must be a number";
        }
        return false;
    }
    *out     = yyjson_get_num(v);  // NOT yyjson_get_real -- a JSON int literal reads as 0 through that call
    *present = true;
    return true;
}

// plan_bpm on the request or a "songs" entry: a whole number, 0 = planner's own.
static bool yue2_req_plan_bpm(yyjson_val * root, int * out, std::string * err) {
    double num = 0;
    bool   present;
    if (!yue2_req_num(root, "plan_bpm", &num, &present, err)) {
        return false;
    }
    if (present && (num < 0 || num > 400 || num != (double) (int) num)) {
        if (err) *err = "\"plan_bpm\" must be a whole number from 0 to 400";
        return false;
    }
    if (present) *out = (int) num;
    return true;
}

// A uint64 seed, exact: a JSON non-negative integer, or a decimal string (the
// Node side sends strings past 2^53, which a double cannot hold).
static bool yue2_req_seed(yyjson_val * root, const char * key, uint64_t * out, bool * present, std::string * err) {
    *present       = false;
    yyjson_val * v = root ? yyjson_obj_get(root, key) : nullptr;
    if (!v || yyjson_is_null(v)) {
        return true;
    }
    if (yyjson_is_uint(v)) {
        *out = yyjson_get_uint(v);
    } else if (yyjson_is_str(v) && yyjson_get_len(v) > 0 && yyjson_get_len(v) <= 20) {
        const char * s = yyjson_get_str(v);
        uint64_t     n = 0;
        for (size_t i = 0; i < yyjson_get_len(v); i++) {
            const unsigned d = (unsigned char) s[i] - '0';
            if (d > 9 || n > (UINT64_MAX - d) / 10) {
                if (err) {
                    *err = std::string("\"") + key + "\" must be a non-negative integer or decimal string";
                }
                return false;
            }
            n = n * 10 + d;
        }
        *out = n;
    } else {
        double d = 0.0;
        if (!yyjson_is_num(v) || (d = yyjson_get_num(v)) < 0.0 || d >= 18446744073709551616.0 || d != std::floor(d)) {
            if (err) {
                *err = std::string("\"") + key + "\" must be a non-negative integer or decimal string";
            }
            return false;
        }
        *out = (uint64_t) d;
    }
    *present = true;
    return true;
}

static bool yue2_req_str(yyjson_val * root, const char * key, std::string * out, bool * present, std::string * err) {
    *present       = false;
    yyjson_val * v = root ? yyjson_obj_get(root, key) : nullptr;
    if (!v || yyjson_is_null(v)) {
        return true;
    }
    if (!yyjson_is_str(v)) {
        if (err) {
            *err = std::string("\"") + key + "\" must be a string";
        }
        return false;
    }
    out->assign(yyjson_get_str(v), yyjson_get_len(v));
    *present = true;
    return true;
}

// plan_continue: a prefix ends with its label line and that line's newline,
// so the planner starts on a fresh line and its first '%' line ends the section.
static bool yue2_continue_prefix_ok(const std::string & abc) {
    if (abc.size() < 2 || abc.back() != '\n') return false;
    size_t end = abc.find_last_not_of("\r\n");
    if (end == std::string::npos) return false;
    const size_t nl    = abc.rfind('\n', end);
    const size_t start = nl == std::string::npos ? 0 : nl + 1;
    return abc[start] == '%';
}

// plan_continue's stop rule, on decoded bytes: the offset of the first '%'
// that opens a line at or after `from`, or npos. `from` is the prefix length,
// so the prefix's own last newline counts and an immediate '%' stops at once.
// The cut keeps the section's last newline. '\n' and '%' are ASCII, so a
// byte search is safe in UTF-8.
static size_t yue2_plan_section_cut(const std::string & text, size_t from) {
    if (from == 0 || from > text.size()) return std::string::npos;
    const size_t at = text.find("\n%", from - 1);
    return at == std::string::npos ? std::string::npos : at + 1;
}

// plan_follow_tags: each lyric section tag in order, as the server's section
// lint reads them: a line that opens, after any whitespace, with "[Tag]".
static std::vector<std::string> yue2_lyric_tags(const std::string & lyrics) {
    std::vector<std::string> tags;
    for (size_t pos = 0; pos < lyrics.size();) {
        size_t nl = lyrics.find('\n', pos);
        if (nl == std::string::npos) nl = lyrics.size();
        size_t i = lyrics.find_first_not_of(" \t\r\f\v", pos);
        if (i < nl && lyrics[i] == '[') {
            const size_t close = lyrics.find(']', i + 1);
            if (close < nl) {
                const std::string tag = lyrics.substr(i + 1, close - i - 1);
                const size_t a = tag.find_first_not_of(" \t\r\f\v"), b = tag.find_last_not_of(" \t\r\f\v");
                if (a != std::string::npos) tags.push_back(tag.substr(a, b - a + 1));
            }
        }
        pos = nl + 1;
    }
    return tags;
}

// plan_follow_tags: the label the planner writes for a tag. It learned the
// SheetSage structure labels ("verse", "pre-chorus", "interlude", ...), so a
// tag like "Verse 1" or "Outro - Instrumental" is planned as the first such
// word in it ("verse", "outro"); a tag with none is planned as a verse.
static std::string yue2_plan_label_kind(const std::string & tag) {
    static const char * const words[][2] = {
        { "pre-chorus", "pre-chorus" }, { "pre chorus", "pre-chorus" }, { "prechorus", "pre-chorus" },
        { "post-chorus", "post-chorus" }, { "post chorus", "post-chorus" }, { "postchorus", "post-chorus" },
        { "intro", "intro" }, { "outro", "outro" }, { "verse", "verse" }, { "chorus", "chorus" },
        { "bridge", "bridge" }, { "interlude", "interlude" }, { "instrumental", "instrumental" },
        { "solo", "solo" }, { "rap", "rap" }, { "hook", "chorus" }, { "refrain", "chorus" },
        { "break", "interlude" },
    };
    std::string low = tag;
    for (char & c : low) c = (char) std::tolower((unsigned char) c);
    auto letter = [&](size_t i) { return i < low.size() && std::isalpha((unsigned char) low[i]); };
    size_t best = std::string::npos, best_len = 0;
    const char * kind = "verse";
    for (const auto & w : words) {
        const size_t n = std::strlen(w[0]);
        for (size_t at = low.find(w[0]); at != std::string::npos; at = low.find(w[0], at + 1)) {
            if ((at > 0 && letter(at - 1)) || letter(at + n)) continue;
            if (at < best || (at == best && n > best_len)) { best = at; best_len = n; kind = w[1]; }
            break;
        }
    }
    return kind;
}

// Where in `add` (bytes about to join `text`) a line opens with `mark`, or npos:
// '%' starts a section (plan_follow_tags), 'Q' is the tempo line (plan_bpm).
static size_t yue2_plan_label_at(const std::string & text, const std::string & add, char mark = '%') {
    for (size_t i = 0; i < add.size(); i++) {
        if (add[i] != mark) continue;
        const bool line_start = i > 0 ? add[i - 1] == '\n' : text.empty() || text.back() == '\n';
        if (line_start) return i;
    }
    return std::string::npos;
}

// Parses `body` (a JSON object) into `out`. Does NOT resolve mode-dependent
// defaults (cfg_scale/ode_steps/seed) — call yue2_request_resolve_defaults
// next, once the LM config is available (needs the GGUF's own ode_steps/
// ode_method defaults).
static bool yue2_parse_request(const std::string & body, Yue2Request * out, std::string * err) {
    yyjson_doc * doc = yyjson_read(body.data(), body.size(), 0);
    if (!doc) {
        if (err) {
            *err = "invalid JSON body";
        }
        return false;
    }
    yyjson_val * root = yyjson_doc_get_root(doc);
    if (!root || !yyjson_is_obj(root)) {
        if (err) {
            *err = "request body must be a JSON object";
        }
        yyjson_doc_free(doc);
        return false;
    }

    bool        present = false;
    std::string s;

    if (!yue2_req_str(root, "id", &out->id, &present, err)) {
        yyjson_doc_free(doc);
        return false;
    }

    if (!yue2_req_str(root, "style", &out->style, &present, err)) {
        yyjson_doc_free(doc);
        return false;
    }
    // Empty or absent style is valid, including an unconditional instrumental.

    if (!yue2_req_str(root, "lyrics", &out->lyrics, &present, err)) {
        yyjson_doc_free(doc);
        return false;
    }
    // lyrics may legitimately be empty/absent -- unlike MM3's own reference,
    // YuE2's protocol.py has no hard non-empty-lyrics requirement.

    if (!yue2_req_str(root, "cot", &s, &present, err)) {
        yyjson_doc_free(doc);
        return false;
    }
    if (present) {
        if (!yue2_cot_from_name(s, &out->cot)) {
            if (err) {
                *err = "\"cot\" must be one of \"off\"|\"melody\"|\"full\"";
            }
            yyjson_doc_free(doc);
            return false;
        }
    }

    if (!yue2_req_str(root, "abc", &out->abc, &present, err)) {
        yyjson_doc_free(doc);
        return false;
    }
    out->abc_provided = present && !out->abc.empty();

    if (yyjson_val * v = yyjson_obj_get(root, "plan_only")) {
        if (!yyjson_is_bool(v) && !yyjson_is_null(v)) {
            if (err) {
                *err = "\"plan_only\" must be a boolean";
            }
            yyjson_doc_free(doc);
            return false;
        }
        out->plan_only = yyjson_is_bool(v) && yyjson_get_bool(v);
    }
    if (yyjson_val * v = yyjson_obj_get(root, "plan_continue")) {
        if (!yyjson_is_bool(v) && !yyjson_is_null(v)) {
            if (err) {
                *err = "\"plan_continue\" must be a boolean";
            }
            yyjson_doc_free(doc);
            return false;
        }
        out->plan_continue = yyjson_is_bool(v) && yyjson_get_bool(v);
    }
    if (yyjson_val * v = yyjson_obj_get(root, "plan_follow_tags")) {
        if (!yyjson_is_bool(v) && !yyjson_is_null(v)) {
            if (err) {
                *err = "\"plan_follow_tags\" must be a boolean";
            }
            yyjson_doc_free(doc);
            return false;
        }
        out->plan_follow_tags = yyjson_is_bool(v) && yyjson_get_bool(v);
    }
    if (!yue2_req_plan_bpm(root, &out->plan_bpm, err)) {
        yyjson_doc_free(doc);
        return false;
    }
    if (out->plan_continue && !out->plan_only) {
        if (err) {
            *err = "\"plan_continue\" needs \"plan_only\"";
        }
        yyjson_doc_free(doc);
        return false;
    }
    if (yyjson_val * v = yyjson_obj_get(root, "semantic_retries")) {
        if (!yyjson_is_int(v) && !yyjson_is_null(v)) {
            if (err) {
                *err = "\"semantic_retries\" must be an integer";
            }
            yyjson_doc_free(doc);
            return false;
        }
        if (yyjson_is_int(v)) out->semantic_retries = (int) std::max<int64_t>(0, std::min<int64_t>(20, yyjson_get_sint(v)));
    }
    if (yyjson_val * v = yyjson_obj_get(root, "plan_cutoff")) {
        if (!yyjson_is_num(v) && !yyjson_is_null(v)) {
            if (err) {
                *err = "\"plan_cutoff\" must be a number";
            }
            yyjson_doc_free(doc);
            return false;
        }
        if (yyjson_is_num(v)) out->plan_cutoff = (float) std::max(0.0, std::min(10.0, yyjson_get_num(v)));
    }
    if (yyjson_val * v = yyjson_obj_get(root, "semantic_only")) {
        if (!yyjson_is_bool(v) && !yyjson_is_null(v)) {
            if (err) {
                *err = "\"semantic_only\" must be a boolean";
            }
            yyjson_doc_free(doc);
            return false;
        }
        out->semantic_only = yyjson_is_bool(v) && yyjson_get_bool(v);
    }
    if (out->plan_only && out->semantic_only) {
        if (err) {
            *err = "\"plan_only\" and \"semantic_only\" are exclusive";
        }
        yyjson_doc_free(doc);
        return false;
    }
    if (out->plan_only && out->cot == YUE2_COT_OFF) {
        if (err) {
            *err = "\"plan_only\" needs \"cot\" melody or full -- cot=off has no plan stage";
        }
        yyjson_doc_free(doc);
        return false;
    }
    if (out->plan_only && out->abc_provided && !out->plan_continue) {
        if (err) {
            *err = "\"plan_only\" and \"abc\" are exclusive -- the score is already known";
        }
        yyjson_doc_free(doc);
        return false;
    }

    double num = 0.0;
    if (!yue2_req_seed(root, "seed", &out->seed, &present, err)) {
        yyjson_doc_free(doc);
        return false;
    }
    if (present) {
        out->seed_present = true;
    }

    // LM tab: per-stage sampler overrides. Range-checked so a typo is a 400.
    struct StageField {
        const char * suffix;
        double       lo, hi;
        bool         integer;
    };
    const StageField stage_fields[] = {
        { "temperature", 0.0, 5.0, false },   { "top_p", 0.0, 1.0, false },
        { "top_k", 0.0, 200000.0, true },     { "repetition_penalty", 0.5, 3.0, false },
        { "penalty_window", 0.0, 16384.0, true }, { "min_tokens", 0.0, 16384.0, true },
        { "max_tokens", 1.0, (double) YUE2_MAX_SONG_FRAMES, true }, { "min_p", 0.0, 1.0, false },
    };
    struct StageSlot {
        const char *        prefix;
        Yue2StageOverride * dst;
    };
    const StageSlot slots[] = { { "plan_", &out->plan }, { "semantic_", &out->semantic } };
    for (const StageSlot & slot : slots) {
        for (const StageField & f : stage_fields) {
            const std::string key = std::string(slot.prefix) + f.suffix;
            if (!yue2_req_num(root, key.c_str(), &num, &present, err)) {
                yyjson_doc_free(doc);
                return false;
            }
            if (!present) continue;
            if (!std::isfinite(num) || num < f.lo || num > f.hi || (f.integer && std::floor(num) != num)) {
                if (err) *err = key + " must be " + (f.integer ? "an integer" : "a number") + " in [" +
                                std::to_string(f.lo) + ", " + std::to_string(f.hi) + "]";
                yyjson_doc_free(doc);
                return false;
            }
            Yue2StageOverride & o = *slot.dst;
            if (!strcmp(f.suffix, "temperature")) o.temperature = (float) num;
            else if (!strcmp(f.suffix, "top_p")) o.top_p = (float) num;
            else if (!strcmp(f.suffix, "top_k")) o.top_k = (int) num;
            else if (!strcmp(f.suffix, "repetition_penalty")) o.repetition_penalty = (float) num;
            else if (!strcmp(f.suffix, "penalty_window")) o.penalty_window = (int) num;
            else if (!strcmp(f.suffix, "min_tokens")) o.min_tokens = (int) num;
            else if (!strcmp(f.suffix, "max_tokens")) o.max_tokens = (int) num;
            else if (!strcmp(f.suffix, "min_p")) o.min_p = (float) num;
        }
    }

    if (!yue2_req_seed(root, "noise_seed", &out->noise_seed, &present, err)) {
        yyjson_doc_free(doc);
        return false;
    }
    if (present) {
        out->noise_seed_present = true;
    }
    struct BatchField {
        const char * key;
        int *        dst;
        int          hi;
    };
    const BatchField batch_fields[] = {
        { "lm_batch_size", &out->lm_batch_size, YUE2_MAX_LM_BATCH },
        { "synth_batch_size", &out->synth_batch_size, YUE2_MAX_SYNTH_BATCH },
    };
    for (const BatchField & f : batch_fields) {
        if (!yue2_req_num(root, f.key, &num, &present, err)) {
            yyjson_doc_free(doc);
            return false;
        }
        if (present) {
            if (!std::isfinite(num) || num < 1 || num > f.hi || std::floor(num) != num) {
                if (err) *err = std::string(f.key) + " must be an integer in [1, " + std::to_string(f.hi) + "]";
                yyjson_doc_free(doc);
                return false;
            }
            *f.dst = (int) num;
        }
    }

    // "songs": [{style, lyrics?, abc?, seed?, noise_seed?}, ...] — a coalesced
    // batch. Each entry is one song with its own prompt; the count is the
    // batch. Mixing with lm_batch_size > 1 is refused: which of the two is
    // the batch would be a guess.
    if (yyjson_val * arr = yyjson_obj_get(root, "songs")) {
        if (!yyjson_is_arr(arr)) {
            if (err) *err = "\"songs\" must be an array";
            yyjson_doc_free(doc);
            return false;
        }
        size_t n = yyjson_arr_size(arr);  // not const: yyjson_arr_foreach writes its bound here
        const int max_songs = out->plan_only ? YUE2_MAX_PLAN_BATCH : YUE2_MAX_LM_BATCH;
        if (n < 1 || n > (size_t) max_songs) {
            if (err) *err = "\"songs\" must hold 1.." + std::to_string(max_songs) + " entries";
            yyjson_doc_free(doc);
            return false;
        }
        if (out->lm_batch_size > 1) {
            if (err) *err = "\"songs\" and lm_batch_size > 1 cannot be combined";
            yyjson_doc_free(doc);
            return false;
        }
        size_t       idx = 0;
        yyjson_val * sv  = nullptr;
        yyjson_arr_foreach(arr, idx, n, sv) {
            if (!yyjson_is_obj(sv)) {
                if (err) *err = "\"songs\" entries must be objects";
                yyjson_doc_free(doc);
                return false;
            }
            Yue2SongSpec spec;
            bool         sp = false;
            if (!yue2_req_str(sv, "style", &spec.style, &sp, err) || !yue2_req_str(sv, "lyrics", &spec.lyrics, &sp, err) ||
                !yue2_req_str(sv, "abc", &spec.abc, &sp, err)) {
                yyjson_doc_free(doc);
                return false;
            }
            spec.abc_provided = !spec.abc.empty();
            if (!yue2_req_seed(sv, "seed", &spec.seed, &sp, err)) {
                yyjson_doc_free(doc);
                return false;
            }
            if (sp) {
                spec.seed_present = true;
            }
            if (!yue2_req_seed(sv, "noise_seed", &spec.noise_seed, &sp, err)) {
                yyjson_doc_free(doc);
                return false;
            }
            if (sp) {
                spec.noise_seed_present = true;
            }
            if (!yue2_req_plan_bpm(sv, &spec.plan_bpm, err)) {
                yyjson_doc_free(doc);
                return false;
            }
            out->songs.push_back(std::move(spec));
        }
        out->lm_batch_size = (int) out->songs.size();
        // The top-level prompt is what /yue2/props-style validators and the
        // log lines read; the first song stands in for it when absent.
        if (out->style.empty()) out->style = out->songs[0].style;
        if (out->lyrics.empty()) out->lyrics = out->songs[0].lyrics;
    }
    if (out->plan_continue) {
        // Every song plans on from its own prefix; with "songs" the top-level
        // abc is not used, so each entry must bring one.
        std::vector<const std::string *> prefixes;
        if (out->songs.empty()) prefixes.push_back(&out->abc);
        for (const Yue2SongSpec & song : out->songs) prefixes.push_back(&song.abc);
        for (const std::string * a : prefixes) {
            if (!yue2_continue_prefix_ok(*a)) {
                if (err) *err = "\"plan_continue\" needs an \"abc\" on the request or on every \"songs\" entry, "
                                "ending in a label line that starts with '%' and its newline";
                yyjson_doc_free(doc);
                return false;
            }
        }
    }

    if (!yue2_req_num(root, "cfg_scale", &num, &present, err)) {
        yyjson_doc_free(doc);
        return false;
    }
    if (present) {
        out->cfg_scale         = (float) num;
        out->cfg_scale_present = true;
    }
    if (!yue2_req_num(root, "cfg_lyrics", &num, &present, err)) {
        yyjson_doc_free(doc);
        return false;
    }
    if (present) {
        out->cfg_lyrics = (float) num;
    }

    if (!yue2_req_num(root, "ode_steps", &num, &present, err)) {
        yyjson_doc_free(doc);
        return false;
    }
    if (present) {
        out->ode_steps = (int) num;
    }

    if (!yue2_req_num(root, "nar_cache_ratio", &num, &present, err)) {
        yyjson_doc_free(doc);
        return false;
    }
    if (present) {
        out->nar_cache_ratio = (float) num;
    }

    if (!yue2_req_num(root, "nar_chunk_frames", &num, &present, err)) {
        yyjson_doc_free(doc);
        return false;
    }
    if (present) {
        if (num < 0 || num > 1e6) {
            if (err) *err = "nar_chunk_frames must be 0 (reference) or a positive frame count";
            yyjson_doc_free(doc);
            return false;
        }
        out->nar_chunk_frames = (int) num;
    }

    if (yyjson_val * v = yyjson_obj_get(root, "codec_ids")) {
        if (!yyjson_is_arr(v)) {
            if (err) *err = "codec_ids must be an array of raw codec ids";
            yyjson_doc_free(doc);
            return false;
        }
        size_t idx, max;
        yyjson_val * x;
        yyjson_arr_foreach(v, idx, max, x) {
            if (!yyjson_is_int(x) || yyjson_get_sint(x) < 0 || yyjson_get_sint(x) >= YUE2_CODEC_SIZE) {
                if (err) *err = "codec_ids entries must be integers in [0, 32768)";
                yyjson_doc_free(doc);
                return false;
            }
            out->codec_ids.push_back((int32_t) yyjson_get_sint(x));
        }
    }
    if (yyjson_val * v = yyjson_obj_get(root, "continue_codec_ids"); v && !yyjson_is_null(v)) {
        if (!yyjson_is_bool(v) || (yyjson_get_bool(v) && out->codec_ids.empty())) {
            if (err) *err = "continue_codec_ids must be a boolean, and true needs a non-empty codec_ids prefix";
            yyjson_doc_free(doc);
            return false;
        }
        out->continue_codec_ids = yyjson_get_bool(v);
    }

    if (!yue2_req_num(root, "preview_max_frames", &num, &present, err)) {
        yyjson_doc_free(doc); return false;
    }
    if (present) {
        if (!std::isfinite(num) || num < 0 || num > 9000 || std::floor(num) != num) {
            if (err) *err = "preview_max_frames must be an integer in [0,9000]";
            yyjson_doc_free(doc); return false;
        }
        out->preview_max_frames = static_cast<int>(num);
    }

    if (!yue2_req_num(root, "render_from_frame", &num, &present, err)) {
        yyjson_doc_free(doc); return false;
    }
    if (present) {
        if (!std::isfinite(num) || num < 0 || num > YUE2_MAX_SONG_FRAMES || std::floor(num) != num) {
            if (err) *err = "render_from_frame must be an integer in [0," + std::to_string(YUE2_MAX_SONG_FRAMES) + "]";
            yyjson_doc_free(doc); return false;
        }
        out->render_from_frame = static_cast<int>(num);
    }

    // "lyric_schedule": {"mode": "bias"|"mask", "bias"?: <0, "abc"?: bool,
    //   "lead_sec"?: s, "behind"?: n, "sections": [{"start_sec", "lyric": [c0,c1], "abc"?: [c0,c1]}],
    //   "blind"?: [{"from_sec", "to_sec", "lyric"?: [[c0,c1],...], "abc"?: [[c0,c1],...]}]}
    // At least one section or blind window.
    if (yyjson_val * ls = yyjson_obj_get(root, "lyric_schedule"); ls && !yyjson_is_null(ls)) {
        std::string why;
        Yue2LyricSchedule & sc = out->lyric_schedule;
        std::string mode;
        bool        p = false;
        double      x = 0.0;
        auto span = [](yyjson_val * a, int64_t * c0, int64_t * c1) {
            if (!yyjson_is_arr(a) || yyjson_arr_size(a) != 2) return false;
            yyjson_val * x0 = yyjson_arr_get(a, 0), * x1 = yyjson_arr_get(a, 1);
            if (!yyjson_is_int(x0) || !yyjson_is_int(x1)) return false;
            *c0 = yyjson_get_sint(x0);
            *c1 = yyjson_get_sint(x1);
            return *c0 >= 0 && *c1 > *c0;
        };
        yyjson_val * secs = yyjson_is_obj(ls) ? yyjson_obj_get(ls, "sections") : nullptr;
        if (!yyjson_is_obj(ls)) why = "must be an object";
        else if (!yue2_req_str(ls, "mode", &mode, &p, err)) why = "mode must be a string";
        else if (mode != "bias" && mode != "mask") why = "mode must be \"bias\" or \"mask\"";
        else if (!yyjson_is_arr(secs) || yyjson_arr_size(secs) > 256) why = "sections must hold 0..256 entries";
        if (why.empty() && mode == "bias") {
            if (!yue2_req_num(ls, "bias", &x, &p, err) || !p || !(x < 0.0 && x >= -60.0)) why = "bias must be in [-60, 0) for mode \"bias\"";
            else sc.bias = (float) x;
        }
        if (why.empty()) {
            if (yyjson_val * a = yyjson_obj_get(ls, "abc"); a && !yyjson_is_null(a)) {
                if (!yyjson_is_bool(a)) why = "abc must be a boolean";
                else sc.abc = yyjson_get_bool(a);
            }
        }
        if (why.empty()) {
            if (!yue2_req_num(ls, "lead_sec", &x, &p, err) || (p && !(x >= 0.0 && x <= 30.0))) why = "lead_sec must be in [0, 30]";
            else if (p) sc.lead_sec = x;
        }
        if (why.empty()) {
            if (!yue2_req_num(ls, "behind", &x, &p, err) || (p && !(x >= -1 && x <= 256 && std::floor(x) == x))) why = "behind must be an integer in [-1, 256]";
            else if (p) sc.behind = (int) x;
        }
        if (why.empty()) {
            size_t idx = 0, max = 0;
            yyjson_val * e = nullptr;
            yyjson_arr_foreach(secs, idx, max, e) {
                Yue2LyricSection sec;
                yyjson_val * st = yyjson_is_obj(e) ? yyjson_obj_get(e, "start_sec") : nullptr;
                yyjson_val * ab = yyjson_is_obj(e) ? yyjson_obj_get(e, "abc") : nullptr;
                bool abc_ok = !ab || yyjson_is_null(ab) || (yyjson_is_arr(ab) && yyjson_arr_size(ab) <= 4096);
                if (abc_ok && yyjson_is_arr(ab)) {
                    size_t ai = 0, amax = 0;
                    yyjson_val * a = nullptr;
                    yyjson_arr_foreach(ab, ai, amax, a) {
                        int64_t c0 = 0, c1 = 0;
                        if (!span(a, &c0, &c1)) { abc_ok = false; break; }
                        sec.abc.emplace_back(c0, c1);
                    }
                }
                if (!yyjson_is_num(st) || !std::isfinite(yyjson_get_num(st)) || yyjson_get_num(st) < 0 ||
                    !span(yyjson_obj_get(e, "lyric"), &sec.lyric_c0, &sec.lyric_c1) || !abc_ok) {
                    why = "sections[" + std::to_string(idx) + "] needs start_sec >= 0, lyric [c0,c1] and optional abc [[c0,c1],...] with c1 > c0";
                    break;
                }
                sec.start_sec = yyjson_get_num(st);
                if (!sc.sections.empty() && sec.start_sec < sc.sections.back().start_sec) {
                    why = "sections must be in score order (start_sec non-decreasing)";
                    break;
                }
                sc.sections.push_back(sec);
            }
        }
        yyjson_val * bl = yyjson_obj_get(ls, "blind");
        if (why.empty() && bl && !yyjson_is_null(bl)) {
            if (!yyjson_is_arr(bl) || yyjson_arr_size(bl) > 16) why = "blind must hold 0..16 windows";
            size_t idx = 0, max = 0;
            yyjson_val * e = nullptr;
            if (why.empty()) yyjson_arr_foreach(bl, idx, max, e) {
                Yue2BlindWindow w;
                yyjson_val * f = yyjson_is_obj(e) ? yyjson_obj_get(e, "from_sec") : nullptr;
                yyjson_val * t = yyjson_is_obj(e) ? yyjson_obj_get(e, "to_sec") : nullptr;
                bool ok = yyjson_is_num(f) && yyjson_is_num(t) && std::isfinite(yyjson_get_num(f)) &&
                          std::isfinite(yyjson_get_num(t)) && yyjson_get_num(f) >= 0 && yyjson_get_num(t) > yyjson_get_num(f);
                for (const char * key : { "lyric", "abc" }) {
                    yyjson_val * a = ok ? yyjson_obj_get(e, key) : nullptr;
                    if (!a || yyjson_is_null(a)) continue;
                    if (!yyjson_is_arr(a) || yyjson_arr_size(a) > 4096) { ok = false; break; }
                    size_t ai = 0, amax = 0;
                    yyjson_val * x1 = nullptr;
                    yyjson_arr_foreach(a, ai, amax, x1) {
                        int64_t c0 = 0, c1 = 0;
                        if (!span(x1, &c0, &c1)) { ok = false; break; }
                        (key[0] == 'l' ? w.lyric : w.abc).emplace_back(c0, c1);
                    }
                }
                if (!ok) {
                    why = "blind[" + std::to_string(idx) + "] needs 0 <= from_sec < to_sec and optional lyric/abc [[c0,c1],...] with c1 > c0";
                    break;
                }
                w.from_sec = yyjson_get_num(f);
                w.to_sec   = yyjson_get_num(t);
                sc.blind.push_back(std::move(w));
            }
        }
        if (why.empty() && sc.sections.empty() && sc.blind.empty()) why = "needs at least one section or blind window";
        if (!why.empty()) {
            if (err) *err = "lyric_schedule: " + why;
            yyjson_doc_free(doc);
            return false;
        }
        sc.on = true;
    }

    // Ending controls (see the struct). Range-checked here so a typo is a
    // 400, not a silent no-op or a stream that ends at frame 200.
    struct EndField {
        const char * key;
        float *      dst;
        double       lo, hi;
    };
    const EndField end_fields[] = {
        { "end_threshold", &out->end_threshold, 0.0, 1.0 },
        { "end_bias", &out->end_bias, -50.0, 50.0 },
        { "end_bias_from_sec", &out->end_bias_from_sec, 0.0, 3600.0 },
        { "end_bias_ramp_sec", &out->end_bias_ramp_sec, 0.0, 3600.0 },
    };
    for (const EndField & f : end_fields) {
        if (!yue2_req_num(root, f.key, &num, &present, err)) {
            yyjson_doc_free(doc);
            return false;
        }
        if (present) {
            if (!(num >= f.lo && num <= f.hi)) {
                if (err) {
                    *err = std::string(f.key) + " must be within [" + std::to_string(f.lo) + ", " +
                           std::to_string(f.hi) + "]";
                }
                yyjson_doc_free(doc);
                return false;
            }
            *f.dst = (float) num;
        }
    }

    // CFG extras and the source guide (see the struct). Range-checked like
    // the ending controls.
    struct XField {
        const char * key;
        float *      dst;
        double       lo, hi;
    };
    const XField x_fields[] = {
        { "cfg_min_p", &out->cfg_x.min_p, 0.0, 1.0 },
        { "cfg_rescale", &out->cfg_x.rescale, 0.0, 1.0 },
        { "guide_scale", &out->guide.scale, 0.0, 1.0 },
        { "guide_outside", &out->guide.outside, -1000.0, 0.0 },
        { "guide_offset_sec", &out->guide.offset_sec, -3600.0, 3600.0 },
        { "guide_schedule_power", &out->guide.schedule_power, 0.1, 10.0 },
        { "guide_lfo_period_sec", &out->guide.lfo_period_sec, 0.04, 600.0 },
        { "guide_lfo_depth", &out->guide.lfo_depth, 0.0, 1.0 },
        { "guide_lfo_phase", &out->guide.lfo_phase, 0.0, 1.0 },
    };
    for (const XField & f : x_fields) {
        if (!yue2_req_num(root, f.key, &num, &present, err)) {
            yyjson_doc_free(doc);
            return false;
        }
        if (present) {
            if (!(num >= f.lo && num <= f.hi)) {
                if (err) {
                    *err = std::string(f.key) + " must be within [" + std::to_string(f.lo) + ", " +
                           std::to_string(f.hi) + "]";
                }
                yyjson_doc_free(doc);
                return false;
            }
            *f.dst = (float) num;
        }
    }
    if (!yue2_req_num(root, "guide_k", &num, &present, err)) {
        yyjson_doc_free(doc);
        return false;
    }
    if (present) {
        if (!(num >= 0 && num <= 32768) || std::floor(num) != num) {
            if (err) *err = "guide_k must be an integer in [0, 32768]";
            yyjson_doc_free(doc);
            return false;
        }
        out->guide.k = (int) num;
    }
    for (const char * key : { "cfg_logprob", "guide_allow_end" }) {
        yyjson_val * v = yyjson_obj_get(root, key);
        if (!v || yyjson_is_null(v)) continue;
        if (!yyjson_is_bool(v)) {
            if (err) *err = std::string(key) + " must be a boolean";
            yyjson_doc_free(doc);
            return false;
        }
        (!strcmp(key, "cfg_logprob") ? out->cfg_x.logprob : out->guide.allow_end) = yyjson_get_bool(v);
    }
    if (!yue2_req_str(root, "guide_path", &out->guide.path, &present, err) ||
        !yue2_req_str(root, "guide_schedule", &out->guide.schedule, &present, err) ||
        !yue2_req_str(root, "guide_lfo", &out->guide.lfo, &present, err)) {
        yyjson_doc_free(doc);
        return false;
    }
    {
        const std::string & sc = out->guide.schedule;
        const std::string & lf = out->guide.lfo;
        if (!(sc.empty() || sc == "flat" || sc == "up" || sc == "down" || sc == "sin" || sc == "inv_sin")) {
            if (err) *err = "guide_schedule must be one of flat, up, down, sin, inv_sin";
            yyjson_doc_free(doc);
            return false;
        }
        if (sc == "flat") out->guide.schedule.clear();
        if (!(lf.empty() || lf == "off" || lf == "sine" || lf == "triangle" || lf == "saw" || lf == "square")) {
            if (err) *err = "guide_lfo must be one of off, sine, triangle, saw, square";
            yyjson_doc_free(doc);
            return false;
        }
        if (lf == "off") out->guide.lfo.clear();
    }

    if (!yue2_req_str(root, "ode_method", &out->ode_method, &present, err)) {
        yyjson_doc_free(doc);
        return false;
    }
    if (present && out->ode_method != "midpoint") {
        if (err) {
            *err = "\"ode_method\" must be \"midpoint\" (the only method implemented)";
        }
        yyjson_doc_free(doc);
        return false;
    }
    if (!yue2_req_str(root, "infer_method", &out->nar_solver, &present, err) ||
        !yue2_req_str(root, "scheduler", &out->nar_scheduler, &present, err)) {
        yyjson_doc_free(doc);
        return false;
    }
    // Keep the initial YuE2 bridge deliberately narrow. Other Lua plugins may
    // need model callbacks, channel conventions, or their own loop contract.
    if ((!out->nar_solver.empty() && out->nar_solver != "md_wasserstein_yue2" &&
         out->nar_solver != "md_ancestral_yue2" && out->nar_solver != "md_latent_eq_yue2" &&
         out->nar_solver != "md_tlie_yue2") ||
        (!out->nar_scheduler.empty() && out->nar_scheduler != "md_ht_scheduler V3" &&
         out->nar_scheduler != "md_plan_aware_yue2" &&
         out->nar_scheduler != "md_plan_loose_yue2" &&
         out->nar_scheduler != "md_plan_overdrive_yue2")) {
        if (err) *err = "unsupported YuE2 NAR solver or scheduler plugin";
        yyjson_doc_free(doc);
        return false;
    }
    yyjson_val * pp_obj = yyjson_obj_get(root, "plugin_params");
    if (pp_obj && !yyjson_is_null(pp_obj)) {
        if (!yyjson_is_obj(pp_obj)) {
            if (err) *err = "\"plugin_params\" must be an object";
            yyjson_doc_free(doc);
            return false;
        }
        yyjson_obj_iter it;
        yyjson_obj_iter_init(pp_obj, &it);
        yyjson_val * k;
        while ((k = yyjson_obj_iter_next(&it))) {
            yyjson_val * v = yyjson_obj_iter_get_val(k);
            std::string value;
            if (yyjson_is_str(v)) value = yyjson_get_str(v);
            else if (yyjson_is_real(v)) value = std::to_string(yyjson_get_real(v));
            else if (yyjson_is_int(v)) value = std::to_string(yyjson_get_int(v));
            else if (yyjson_is_bool(v)) value = yyjson_get_bool(v) ? "true" : "false";
            else {
                if (err) *err = "plugin_params values must be string, number, or boolean";
                yyjson_doc_free(doc);
                return false;
            }
            out->plugin_params[yyjson_get_str(k)] = value;
        }
    }

    if (!yue2_req_str(root, "vae_variant", &s, &present, err)) {
        yyjson_doc_free(doc);
        return false;
    }
    if (present && !yue2_vae_variant_from_name(s, &out->vae_variant)) {
        if (err) {
            *err = YUE2_VAE_VARIANT_ERROR;
        }
        yyjson_doc_free(doc);
        return false;
    }

    if (!yue2_req_str(root, "noise_source", &s, &present, err)) {
        yyjson_doc_free(doc);
        return false;
    }
    if (present) {
        if (s == "native") {
            out->noise_source = YUE2_NOISE_NATIVE;
        } else if (s == "fixture") {
            out->noise_source = YUE2_NOISE_FIXTURE;
        } else {
            if (err) {
                *err = "\"noise_source\" must be \"native\"|\"fixture\"";
            }
            yyjson_doc_free(doc);
            return false;
        }
    }
    if (!yue2_req_str(root, "noise_fixture_path", &out->noise_fixture_path, &present, err)) {
        yyjson_doc_free(doc);
        return false;
    }
    if (out->noise_source == YUE2_NOISE_FIXTURE && out->noise_fixture_path.empty()) {
        if (err) {
            *err = "noise_source=\"fixture\" requires \"noise_fixture_path\"";
        }
        yyjson_doc_free(doc);
        return false;
    }
    if (out->noise_source == YUE2_NOISE_FIXTURE && (out->lm_batch_size != 1 || out->synth_batch_size != 1)) {
        if (err) {
            *err = "noise_source=\"fixture\" renders one track (lm_batch_size and synth_batch_size must be 1)";
        }
        yyjson_doc_free(doc);
        return false;
    }
    if ((out->plan_only || out->semantic_only) && out->synth_batch_size != 1) {
        out->synth_batch_size = 1;  // no NAR runs, so variations mean nothing
    }

    // ---- HOT-Step: Lua postprocess hook (fork addition) ----
    if (!yue2_req_str(root, "postprocess_plugin", &out->postprocess_plugin, &present, err)) {
        yyjson_doc_free(doc);
        return false;
    }
    // ---- end HOT-Step: Lua postprocess hook ----

    yyjson_doc_free(doc);
    return true;
}

// Mode-dependent defaults (protocol.py's own SongRequest.guidance property,
// docs/plans/yue2/06-engine-port-plan.md §7): 1.01 for cot=="off", 1.0
// otherwise, unless the request set cfg_scale explicitly. ode_steps/method
// fall back to the checkpoint's own GGUF-declared values. A missing seed
// gets a fresh random one so every request is reproducible after the fact
// (the resolved seed is not currently echoed back in the result — rough
// edge, see the milestone report).
static void yue2_request_resolve_defaults(Yue2Request * req, const Yue2LmConfig & lm_cfg) {
    if (!req->cfg_scale_present) {
        req->cfg_scale = (req->cot == YUE2_COT_OFF) ? 1.01f : 1.0f;
    }
    if (req->ode_steps <= 0) {
        req->ode_steps = (int) lm_cfg.ode_steps;
    }
    if (req->ode_method.empty()) {
        req->ode_method = lm_cfg.ode_method;
    }
    if (!req->seed_present) {
        std::random_device rd;
        req->seed         = (uint64_t) rd() | ((uint64_t) rd() << 32);
        req->seed_present = true;
    }
    if (!req->noise_seed_present) {
        req->noise_seed         = req->seed;
        req->noise_seed_present = true;
    }
}
