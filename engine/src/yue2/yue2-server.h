#pragma once
// yue2/yue2-server.h — /yue2/* HTTP routes. Milestones M7/M8,
// docs/plans/yue2/06-engine-port-plan.md §7.
//
// HOT-Step file (no acestep.cpp analog). Mirrors minimax/mm3-server.h's
// props/warm/unload/select-model shape, PLUS the production POST /yue2/synth
// endpoint mm3-job.h keeps in its own separate file — collapsed into one
// file/one include/one call here because YuE2 registers no separate job
// route (docs/plans/yue2/06-engine-port-plan.md §7: "YuE2 registers no new
// job routes... progress/result are read through the SHARED GET/POST /job").
//
// Included MID-FILE in hot-step-server.cpp (next to minimax/mm3-job.h, not
// beside minimax/mm3-server.h at the top) because this file's own
// yue2_handle_synth needs job_create()/work_push() (via yue2-job.h), both
// defined earlier in that file's job system — see the include site's own
// comment for why a literal top-of-file position (as the engine-port-plan's
// prose describes) is not achievable without forward-declaring the whole job
// system, which nothing else in this codebase does either.
//
// Endpoints:
//   GET  /yue2/props            <- yue2_handle_props
//   POST /yue2/warm             <- yue2_handle_warm
//   POST /yue2/unload           <- yue2_handle_unload
//   POST /yue2/select-model     <- yue2_handle_select_model   (VAE variant + LM quant
//                                   pin + NAR adapter set; see the handler's own comment)
//   POST /yue2/tokenize-check   <- yue2_handle_tokenize_check (bring-up, cheap)
//   POST /yue2/synth            <- yue2_handle_synth          (production; returns the
//                                   shared engine job id — poll/fetch via GET/POST /job)
//   POST /yue2/align          <- yue2_handle_align        (forced alignment of a finished
//                                   render against its own lyrics: the per-word spans the
//                                   karaoke bar and the section markers are built from)
//   POST /yue2/imatrix          <- yue2_handle_imatrix        (arm/disarm/save activation-
//                                   importance collection for quantize --imatrix; mirrors
//                                   minimax/mm3-server.h's POST /mm3/imatrix — see
//                                   yue2-imatrix.h for what this collects and why)
//
// NOT implemented (rough edge, listed rather than built for time's sake —
// task rule): POST /yue2/vae-decode and POST /yue2/abc-plan, the plan's own
// "lower priority... useful for isolated fixture validation" bring-up
// endpoints. yue2-probe.cpp's --nar-parity/--vae-parity subcommands already
// cover that standalone-validation need from the CLI side; the HTTP
// equivalents were not built this pass since nothing in the M10 gate
// (POST /yue2/synth end-to-end) needs them.

#include "audio-io.h"        // audio_read_buf — WAV/MP3 from a buffer, planar stereo
#include "audio-resample.h"  // audio_resample — the engine's Kaiser polyphase
#include "yue2-ctc-align.h"  // yue2_cursor_align — the CPU half of the aligner, no model
#include "yue2-imatrix.h"
#include "yue2-job.h"
#include "yue2-mmsfa.h"      // the MMS_FA acoustic model behind POST /yue2/align
#include "yue2-model.h"
#include "yue2-request.h"
#include "yue2-tokenizer.h"

#include "httplib.h"
#include "yyjson.h"

#include <algorithm>
#include <chrono>
#include <mutex>
#include <string>
#include <vector>

static void yue2_json_error(httplib::Response & res, int code, const std::string & msg) {
    res.status = code;
    yyjson_mut_doc * doc  = yyjson_mut_doc_new(NULL);
    yyjson_mut_val * root = yyjson_mut_obj(doc);
    yyjson_mut_doc_set_root(doc, root);
    yyjson_mut_obj_add_strcpy(doc, root, "error", msg.c_str());
    char * json = yyjson_mut_write(doc, 0, NULL);
    res.set_content(json ? json : "{\"error\":\"unknown\"}", "application/json");
    yyjson_mut_doc_free(doc);
    if (json) {
        free(json);
    }
}

static void yue2_json_add_file(yyjson_mut_doc * doc, yyjson_mut_val * parent, const char * key,
                                const Yue2FileInfo & fi) {
    yyjson_mut_val * o = yyjson_mut_obj(doc);
    yyjson_mut_obj_add_val(doc, parent, key, o);
    yyjson_mut_obj_add_bool(doc, o, "found", fi.found);
    yyjson_mut_obj_add_bool(doc, o, "probe_ok", fi.probe_ok);
    yyjson_mut_obj_add_strcpy(doc, o, "name", fi.name.c_str());
    yyjson_mut_obj_add_uint(doc, o, "bytes", fi.file_bytes);
    if (!fi.probe_error.empty()) {
        yyjson_mut_obj_add_strcpy(doc, o, "error", fi.probe_error.c_str());
    }
}

static void yue2_handle_props(const httplib::Request &, httplib::Response & res) {
    std::lock_guard<std::mutex> lock(g_yue2_mutex);
    yue2_discover_missing_vae(&g_yue2);  // a VAE downloaded since startup

    yyjson_mut_doc * doc  = yyjson_mut_doc_new(NULL);
    yyjson_mut_val * root = yyjson_mut_obj(doc);
    yyjson_mut_doc_set_root(doc, root);

    yyjson_mut_obj_add_strcpy(doc, root, "backend", "yue2");
    yyjson_mut_obj_add_bool(doc, root, "available", yue2_available(g_yue2));

    // synth_ready: the LM's GGUF found and its header parsed clean, AND at
    // least one VAE variant the same — i.e. POST /yue2/synth will get as far as
    // loading weights. Deliberately NOT a residency or VRAM claim (that is
    // lm_resident/vae_resident below), and the same contract as MM3's own
    // synth_ready (minimax/mm3-server.h).
    //
    // This key is what the Node backend reads to decide `up` for the whole
    // backend, and its absence is not a small thing: an omitted key parses as
    // undefined, undefined is not true, the manifest reports up:false forever,
    // and the UI — which refuses to cache a down manifest — falls back to
    // showing ACE's controls for every cluster in the top bar. It was missing
    // here until now, which is exactly what that looked like.
    {
        const bool vae_ok =
            (g_yue2.vae_file[YUE2_VAE_STANDARD].found && g_yue2.vae_file[YUE2_VAE_STANDARD].probe_ok) ||
            (g_yue2.vae_file[YUE2_VAE_LEGACY].found && g_yue2.vae_file[YUE2_VAE_LEGACY].probe_ok);
        yyjson_mut_obj_add_bool(doc, root, "synth_ready", yue2_available(g_yue2) && vae_ok);
    }
    yyjson_mut_obj_add_bool(doc, root, "lm_resident", g_yue2.lm_resident);
    yyjson_mut_obj_add_bool(doc, root, "nar_resident", g_yue2.nar_resident);
    yyjson_mut_obj_add_bool(doc, root, "vae_resident", g_yue2.vae_resident);
    // Batch ceilings the request parser enforces (yue2-request.h), so the
    // Node side sizes its controls from the engine instead of a constant.
    yyjson_mut_obj_add_int(doc, root, "max_lm_batch", YUE2_MAX_LM_BATCH);
    yyjson_mut_obj_add_int(doc, root, "max_synth_batch", YUE2_MAX_SYNTH_BATCH);
    yyjson_mut_obj_add_int(doc, root, "max_plan_batch", YUE2_MAX_PLAN_BATCH);
    // plan_only + plan_continue + abc plans one section on from a kept score.
    yyjson_mut_obj_add_bool(doc, root, "plan_continue", true);
    // plan_follow_tags: one planned section per lyric section tag.
    yyjson_mut_obj_add_bool(doc, root, "plan_follow_tags", true);
    // The checkpoint's own sampler defaults per stage, so the LM tab can show
    // and reset to them (yue2.sampling.<stage>.* in the GGUF).
    if (g_yue2.lm_file.probe_ok) {
        yyjson_mut_val * sampling = yyjson_mut_obj(doc);
        yyjson_mut_obj_add_val(doc, root, "sampling", sampling);
        const struct { const char * name; const Yue2LmConfig::Stage * st; } stages[] = {
            { "plan", &g_yue2.lm_cfg.abc }, { "semantic", &g_yue2.lm_cfg.semantic }
        };
        for (const auto & e : stages) {
            yyjson_mut_val * o = yyjson_mut_obj(doc);
            yyjson_mut_obj_add_val(doc, sampling, e.name, o);
            yyjson_mut_obj_add_real(doc, o, "temperature", e.st->temperature);
            yyjson_mut_obj_add_real(doc, o, "top_p", e.st->top_p);
            yyjson_mut_obj_add_int(doc, o, "top_k", (int) e.st->top_k);
            yyjson_mut_obj_add_real(doc, o, "repetition_penalty", e.st->repetition_penalty);
            yyjson_mut_obj_add_int(doc, o, "penalty_window", (int) e.st->penalty_window);
            yyjson_mut_obj_add_int(doc, o, "min_tokens", (int) e.st->min_tokens);
            yyjson_mut_obj_add_int(doc, o, "max_tokens", (int) e.st->max_tokens);
        }
    }
    yyjson_mut_obj_add_strcpy(doc, root, "vae_variant_loaded", YUE2_VAE_VARIANT_NAME[g_yue2.vae_loaded_variant]);
    yyjson_mut_obj_add_strcpy(doc, root, "models_dir", g_yue2.models_dir.c_str());

    yyjson_mut_val * files = yyjson_mut_obj(doc);
    yyjson_mut_obj_add_val(doc, root, "files", files);
    yue2_json_add_file(doc, files, "lm", g_yue2.lm_file);
    {
        Yue2FileInfo convrot_file;
        convrot_file.found = !g_yue2.convrot_path.empty();
        convrot_file.probe_ok = g_yue2.convrot_probe_ok;
        convrot_file.name = convrot_file.found ? yue2_basename(g_yue2.convrot_path) : "";
        convrot_file.file_bytes = convrot_file.found ? yue2_file_size(g_yue2.convrot_path) : 0;
        convrot_file.probe_error = g_yue2.convrot_probe_error;
        yue2_json_add_file(doc, files, "convrot", convrot_file);
    }
    yue2_json_add_file(doc, files, "vae_standard", g_yue2.vae_file[YUE2_VAE_STANDARD]);
    yue2_json_add_file(doc, files, "vae_legacy", g_yue2.vae_file[YUE2_VAE_LEGACY]);
    yue2_json_add_file(doc, files, "vae_dec2x", g_yue2.vae_file[YUE2_VAE_DEC2X]);
    yue2_json_add_file(doc, files, "vae_rs_x3", g_yue2.vae_file[YUE2_VAE_RS_X3]);
    yue2_json_add_file(doc, files, "vae_rs_x3_v2", g_yue2.vae_file[YUE2_VAE_RS_X3_V2]);
    yue2_json_add_file(doc, files, "vae_rs_x3_v3_1", g_yue2.vae_file[YUE2_VAE_RS_X3_V31]);
    yue2_json_add_file(doc, files, "vae_rs_x3_v3_2", g_yue2.vae_file[YUE2_VAE_RS_X3_V32]);

    // Quant catalogue — what the UI's LM quant picker is built from. Mirrors
    // minimax/mm3-server.h's own "variants" block (add_role), scoped to just
    // the LM (YuE2 has no per-role VAE quant ladder, only the fixed
    // standard/legacy variant pick handled by /yue2/select-model's
    // vae_variant field). "selected" is the type actually in force (the
    // resolved pick, not the request), so a fallback from a deleted file is
    // visible rather than silent.
    {
        yyjson_mut_val * variants = yyjson_mut_obj(doc);
        yyjson_mut_obj_add_val(doc, root, "variants", variants);
        yyjson_mut_val * lm_v = yyjson_mut_obj(doc);
        yyjson_mut_obj_add_val(doc, variants, "lm", lm_v);
        yyjson_mut_val * arr = yyjson_mut_arr(doc);
        yyjson_mut_obj_add_val(doc, lm_v, "available", arr);
        std::string selected;
        for (const auto & v : g_yue2.lm_variants) {
            yyjson_mut_val * e = yyjson_mut_obj(doc);
            yyjson_mut_obj_add_strcpy(doc, e, "type", v.type.c_str());
            yyjson_mut_obj_add_strcpy(doc, e, "filename", v.name.c_str());
            yyjson_mut_obj_add_uint(doc, e, "bytes", v.bytes);
            yyjson_mut_arr_add_val(arr, e);
            if (v.name == g_yue2.lm_file.name) {
                selected = v.type;
            }
        }
        if (yue2_is_convrot_type(g_yue2.lm_type_want) && g_yue2.convrot_probe_ok) selected = g_yue2.lm_type_want;
        yyjson_mut_obj_add_strcpy(doc, lm_v, "selected", selected.c_str());
        yyjson_mut_obj_add_strcpy(doc, lm_v, "requested", g_yue2.lm_type_want.c_str());
    }

    // LoRA state. `requested` is what /yue2/select-model was last told;
    // `merged` is what is actually baked into the resident weights (empty
    // whenever the LM is not resident, since yue2_unload clears it). The two
    // differ exactly between a selection and the next warm/synth, and a UI
    // that shows only one of them would be lying for that window.
    //
    // `family` is "ar", "nar" or "ar+nar". Both halves are merge targets now,
    // and a bare tensor count reads the same whichever one it landed on — so a
    // user who loaded an AR file expecting a NAR one can see it here instead of
    // in stderr (contract 14 §7.3).
    {
        yyjson_mut_val * ad = yyjson_mut_obj(doc);
        yyjson_mut_obj_add_val(doc, root, "adapter", ad);
        yyjson_mut_obj_add_strcpy(doc, ad, "requested", yue2_adapter_key(g_yue2.lm_adapter_want).c_str());
        yyjson_mut_obj_add_strcpy(doc, ad, "merged", g_yue2.lm_adapter_desc.c_str());
        yyjson_mut_obj_add_uint(doc, ad, "tensors", (uint64_t) g_yue2.lm_adapter_tensors);
        yyjson_mut_obj_add_strcpy(doc, ad, "family", g_yue2.lm_adapter_family.c_str());
        yyjson_mut_obj_add_bool(doc, ad, "in_force", g_yue2.lm_resident && !g_yue2.lm_adapter_desc.empty());
        // The tokenizer's companion decoder adapter (merged under every NAR load).
        yyjson_mut_obj_add_bool(doc, ad, "companion_enabled", g_yue2.companion_enabled);
        yyjson_mut_obj_add_bool(doc, ad, "companion_applied", g_yue2.companion_applied);
        yyjson_mut_obj_add_strcpy(doc, ad, "companion_path", g_yue2.companion_path.c_str());

        // Per-adapter breakdown, in request order. The aggregate above says
        // whether the model is adapted at all; once the picker has an AR slot
        // and a NAR slot, "adapted" stops being one answer — a caller needs to
        // know which of its two picks actually landed, and a combined
        // "ar+nar" family string cannot say that one of them merged and the
        // other is still pending.
        yyjson_mut_val * ents = yyjson_mut_arr(doc);
        yyjson_mut_obj_add_val(doc, ad, "entries", ents);
        for (const auto & me : g_yue2.lm_adapter_merged) {
            yyjson_mut_val * o = yyjson_mut_obj(doc);
            yyjson_mut_obj_add_strcpy(doc, o, "path", me.path.c_str());
            yyjson_mut_obj_add_strcpy(doc, o, "family", me.family.c_str());
            yyjson_mut_obj_add_uint(doc, o, "tensors", (uint64_t) me.tensors);
            // Basin re-base: trained on another variant ("" = the loaded one),
            // and the file it was re-based onto ("" = not installed, none done).
            yyjson_mut_obj_add_strcpy(doc, o, "rebase_variant", me.rebase_variant.c_str());
            yyjson_mut_obj_add_strcpy(doc, o, "rebase_file", me.rebase_file.c_str());
            yyjson_mut_arr_add_val(ents, o);
        }
    }

    yyjson_mut_val * vram = yyjson_mut_obj(doc);
    yyjson_mut_obj_add_val(doc, root, "vram", vram);
    yyjson_mut_obj_add_uint(doc, vram, "lm_bytes", g_yue2.vram_lm + g_yue2.vram_nar);
    yyjson_mut_obj_add_uint(doc, vram, "vae_bytes", g_yue2.vram_vae);
    yyjson_mut_obj_add_uint(doc, vram, "total_bytes", yue2_vram_bytes(g_yue2));
    yyjson_mut_obj_add_real(doc, vram, "total_mb", (double) yue2_vram_bytes(g_yue2) / (1024.0 * 1024.0));
    yyjson_mut_obj_add_real(doc, vram, "load_ms", g_yue2.load_ms);

    yyjson_mut_val * errs = yyjson_mut_arr(doc);
    for (const auto & e : g_yue2.meta_errors) {
        yyjson_mut_arr_add_strcpy(doc, errs, e.c_str());
    }
    yyjson_mut_obj_add_val(doc, root, "errors", errs);

    char * json = yyjson_mut_write(doc, 0, NULL);
    res.set_content(json ? json : "{}", "application/json");
    yyjson_mut_doc_free(doc);
    if (json) {
        free(json);
    }
}

// POST /yue2/warm — load LM + the currently-selected VAE variant. Idempotent.
static void yue2_handle_warm(const httplib::Request &, httplib::Response & res) {
    std::lock_guard<std::mutex> lock(g_yue2_mutex);
    std::lock_guard<std::mutex> nar_lock(g_yue2_nar_mutex);  // the render lane must be idle before weights move

    const bool  was_loaded = g_yue2.lm_resident && g_yue2.vae_resident;
    std::string err;
    if (!yue2_load_parts(&g_yue2, true, true, g_yue2.vae_loaded_variant, false, &err)) {
        yue2_json_error(res, 500, err.empty() ? "YuE2 warm failed" : err);
        return;
    }
    if (!yue2_ensure_tokenizer(&err)) {
        yue2_json_error(res, 500, err);
        return;
    }

    yyjson_mut_doc * doc  = yyjson_mut_doc_new(NULL);
    yyjson_mut_val * root = yyjson_mut_obj(doc);
    yyjson_mut_doc_set_root(doc, root);
    yyjson_mut_obj_add_bool(doc, root, "loaded", true);
    yyjson_mut_obj_add_bool(doc, root, "already_loaded", was_loaded);
    yyjson_mut_obj_add_uint(doc, root, "total_bytes", yue2_vram_bytes(g_yue2));
    yyjson_mut_obj_add_real(doc, root, "total_mb", (double) yue2_vram_bytes(g_yue2) / (1024.0 * 1024.0));
    yyjson_mut_obj_add_real(doc, root, "load_ms", g_yue2.load_ms);
    char * json = yyjson_mut_write(doc, 0, NULL);
    res.set_content(json ? json : "{}", "application/json");
    yyjson_mut_doc_free(doc);
    if (json) {
        free(json);
    }
}

// POST /yue2/unload — free all YuE2 VRAM unconditionally. Idempotent.
static void yue2_handle_unload(const httplib::Request &, httplib::Response & res) {
    std::lock_guard<std::mutex> lock(g_yue2_mutex);
    // Queued renders need the resident weights; unloading between two of them
    // would fail the later ones with "not resident" (#204).
    if (!yue2_nar_lane_drain("unload")) {
        yue2_json_error(res, 503, "YuE2 engine is shutting down");
        return;
    }
    std::lock_guard<std::mutex> nar_lock(g_yue2_nar_mutex);  // the render lane must be idle before weights move
    yue2_unload(&g_yue2);
    res.set_content("{\"unloaded\":true}", "application/json");
}

// Parse the optional `lm_adapter` field of POST /yue2/select-model into a spec
// list. Three accepted shapes, because all three are things a caller will
// plausibly send:
//
//   "lm_adapter": "D:/loras/foo.safetensors"          one path, scale from
//                                                     `lm_adapter_scale` (default 1.0)
//   "lm_adapter": ""                                  explicit clear
//   "lm_adapter": ["a.safetensors", "b.safetensors"]  a stack, shared scale
//   "lm_adapter": [{"path": "a.safetensors", "scale": 0.7}, ...]  per-adapter scale
//
// An array entry may also carry the per-group dials alongside "scale":
// "scale_attn", "scale_mlp", "scale_early", "scale_mid", "scale_late". Each
// defaults to 1.0 INDEPENDENTLY of "scale" (which is the master), so an entry
// that names only "scale" behaves exactly as it did before they existed. A
// stack covering both halves is the normal case now that the UI has an AR slot
// and a NAR slot: two entries, each with its own six dials. "rebase" (0 to 1,
// default 0.75) is the basin re-base beta, read only for an adapter trained on
// another YuE2 variant (yue2_apply_rebase).
//
// `*given` distinguishes an OMITTED field (leave the current pick alone) from
// an explicit "" (clear it) — the same distinction lm_type already makes, and
// the reason it matters is that a client serialising its whole option struct
// would otherwise clear an adapter it never meant to touch.
static bool yue2_parse_adapter_field(yyjson_val * root, std::vector<Yue2AdapterSpec> * out, bool * given,
                                     std::string * err) {
    *given = false;
    Yue2LmAdapterScales dflt;
    if (yyjson_val * sv = yyjson_obj_get(root, "lm_adapter_scale")) {
        if (yyjson_is_num(sv)) {
            dflt.global = (float) yyjson_get_num(sv);
        } else {
            *err = "lm_adapter_scale must be a number";
            return false;
        }
    }

    yyjson_val * v = yyjson_obj_get(root, "lm_adapter");
    if (!v) {
        return true;
    }
    *given = true;

    if (yyjson_is_null(v)) {
        return true;  // explicit clear
    }
    if (yyjson_is_str(v)) {
        const std::string p = yyjson_get_str(v);
        if (!p.empty()) {
            out->push_back({ p, dflt });
        }
        return true;
    }
    if (!yyjson_is_arr(v)) {
        *err = "lm_adapter must be a string, null, or an array of strings/{path,scale} objects";
        return false;
    }

    size_t       idx = 0, max = 0;
    yyjson_val * e   = nullptr;
    yyjson_arr_foreach(v, idx, max, e) {
        if (yyjson_is_str(e)) {
            const std::string p = yyjson_get_str(e);
            if (!p.empty()) {
                out->push_back({ p, dflt });
            }
            continue;
        }
        if (!yyjson_is_obj(e)) {
            *err = "lm_adapter array entries must be strings or {path,scale} objects";
            return false;
        }
        yyjson_val * pv = yyjson_obj_get(e, "path");
        if (!pv || !yyjson_is_str(pv)) {
            *err = "lm_adapter array entry is missing a string \"path\"";
            return false;
        }
        Yue2AdapterSpec spec;
        spec.path   = yyjson_get_str(pv);
        spec.scales = dflt;
        struct { const char * key; float * dst; } dials[] = {
            { "scale",       &spec.scales.global },
            { "scale_attn",  &spec.scales.attn   },
            { "scale_mlp",   &spec.scales.mlp    },
            { "scale_early", &spec.scales.early  },
            { "scale_mid",   &spec.scales.mid    },
            { "scale_late",  &spec.scales.late   },
            { "rebase",      &spec.scales.rebase },
        };
        for (const auto & d : dials) {
            yyjson_val * sv = yyjson_obj_get(e, d.key);
            if (!sv) {
                continue;
            }
            if (!yyjson_is_num(sv)) {
                *err = std::string("lm_adapter entry \"") + d.key + "\" must be a number";
                return false;
            }
            *d.dst = (float) yyjson_get_num(sv);
        }
        spec.scales.rebase = std::min(1.0f, std::max(0.0f, spec.scales.rebase));
        if (!spec.path.empty()) {
            out->push_back(spec);
        }
    }
    return true;
}

// POST /yue2/select-model — {"vae_variant": "standard"|"legacy", "lm_type": "<token>",
//                            "lm_adapter": <path|array|null>, "lm_adapter_scale": <number>}.
// All fields optional, and each one absent means LEAVE THAT ALONE — a body
// carrying only `lm_adapter` (which is exactly what an adapter picker posts)
// must not disturb the VAE pick or the LM pin. That independence is not free:
// an earlier draft defaulted `variant` to YUE2_VAE_STANDARD whenever
// `vae_variant` was absent, which silently evicted a resident legacy VAE and
// reloaded the standard one. Hence `vae_given` below, mirroring
// `lm_type_given`.
//
// vae_variant: only the active variant is ever resident (yue2_load_parts's own
// contract); if a VAE is currently loaded and the pick CHANGES this reloads
// it, otherwise it just records the pick for the next warm/synth. An empty
// string counts as absent — "" is not a variant, unlike lm_type where it means
// auto. lm_type: present-and-"" means auto/best-first
// (yue2_quant_rank order); a specific token (e.g. "Q4_K_M", "Q4_K_M-imat")
// pins discovery to yue2-lm-<token>.gguf. Changing it from the current pick
// unloads the model (yue2_unload has no LM-only free — mirrors mm3's
// full-teardown-then-lazy-reload contract) and re-discovers; the next
// warm/synth loads the new file. Not yet exposed by any UI; added for
// standalone-server quant A/B (docs/plans/yue2/07-quant-ladder.md).
//
// lm_adapter: the NAR LoRA set merged into the LM at load (yue2-adapter.h).
// Same lifecycle as lm_type and for a harder reason — the delta is BAKED into
// the resident weights, so there is no way to change it in place and merging
// again on top of an already-merged model would double it. Changing the set
// therefore takes the identical full-teardown path (yue2_unload, then a lazy
// reload on the next warm/synth), and selecting the SAME set twice is a no-op
// that does not disturb a resident model.
//
// This is deliberately more than MM3 got: MM3's merge-at-load is driven only
// by getenv("MM3_ADAPTER") (mm3-model.h:1604) with no runtime change path at
// all, which is unusable from a UI and effectively untestable in a running
// server.
static void yue2_handle_select_model(const httplib::Request & req, httplib::Response & res) {
    std::string                  variant_str;
    bool                         vae_given     = false;
    std::string                  lm_type_str;
    bool                         lm_type_given = false;
    std::vector<Yue2AdapterSpec> adapters;
    bool                         adapter_given = false;
    if (!req.body.empty()) {
        yyjson_doc * d = yyjson_read(req.body.data(), req.body.size(), 0);
        if (d) {
            yyjson_val * root = yyjson_doc_get_root(d);
            yyjson_val * v    = yyjson_obj_get(root, "vae_variant");
            if (v && yyjson_is_str(v)) {
                variant_str = yyjson_get_str(v);
                vae_given   = !variant_str.empty();
            }
            yyjson_val * lt = yyjson_obj_get(root, "lm_type");
            if (lt && yyjson_is_str(lt)) {
                lm_type_str   = yyjson_get_str(lt);
                lm_type_given = true;
            }
            std::string aerr;
            const bool  aok = yyjson_is_obj(root) &&
                             yue2_parse_adapter_field(root, &adapters, &adapter_given, &aerr);
            yyjson_doc_free(d);
            if (!aok && !aerr.empty()) {
                yue2_json_error(res, 400, aerr);
                return;
            }
        }
    }
    Yue2VaeVariant variant_req = YUE2_VAE_STANDARD;
    if (!variant_str.empty() && !yue2_vae_variant_from_name(variant_str, &variant_req)) {
        yue2_json_error(res, 400, YUE2_VAE_VARIANT_ERROR);
        return;
    }

    std::lock_guard<std::mutex> lock(g_yue2_mutex);

    // No vae_variant in the body means the caller said nothing about the VAE,
    // so the effective variant is the one already picked. Defaulting to
    // STANDARD here instead would make an `lm_adapter`-only POST tear down a
    // resident legacy VAE (yue2_load_parts's variant-changed branch) or
    // overwrite the pending pick when none is resident.
    const Yue2VaeVariant variant = vae_given ? variant_req : g_yue2.vae_loaded_variant;

    // The same comparisons the code below tears down on. A selection that
    // moves weights waits for every render already handed to the NAR lane: each
    // was composed under the current weights and renders under them (#204).
    // A same-key selection moves nothing and does not wait.
    const bool pick_changes = yue2_pick_changes(lm_type_given, lm_type_str, adapter_given, adapters);
    const bool vae_changes  = g_yue2.vae_resident && variant != g_yue2.vae_loaded_variant;
    if ((pick_changes || vae_changes) && !yue2_nar_lane_drain("select-model")) {
        yue2_json_error(res, 503, "YuE2 engine is shutting down");
        return;
    }
    std::lock_guard<std::mutex> nar_lock(g_yue2_nar_mutex);  // the render lane must be idle before weights move

    yue2_apply_pick(lm_type_given, lm_type_str, adapter_given, adapters);

    const bool   want_vae = g_yue2.vae_resident;  // only reload if one is already resident
    std::string  err;
    if (want_vae) {
        if (!yue2_load_parts(&g_yue2, false, true, variant, false, &err)) {
            yue2_json_error(res, 500, err.empty() ? "YuE2 select-model failed" : err);
            return;
        }
    } else {
        g_yue2.vae_loaded_variant = variant;  // recorded for the next warm/synth
    }

    yyjson_mut_doc * doc  = yyjson_mut_doc_new(NULL);
    yyjson_mut_val * root = yyjson_mut_obj(doc);
    yyjson_mut_doc_set_root(doc, root);
    yyjson_mut_obj_add_bool(doc, root, "selected", true);
    yyjson_mut_obj_add_strcpy(doc, root, "vae_variant", YUE2_VAE_VARIANT_NAME[variant]);
    yyjson_mut_obj_add_strcpy(doc, root, "lm_type_want", g_yue2.lm_type_want.c_str());
    yyjson_mut_obj_add_strcpy(doc, root, "lm_file", g_yue2.lm_file.found ? g_yue2.lm_file.name.c_str() : "");
    yyjson_mut_obj_add_bool(doc, root, "lm_found", g_yue2.lm_file.found);
    // The request, and what is actually merged right now — which is "" until
    // the next warm/synth whenever this call just tore the model down.
    yyjson_mut_obj_add_strcpy(doc, root, "lm_adapter_want", yue2_adapter_key(g_yue2.lm_adapter_want).c_str());
    yyjson_mut_obj_add_strcpy(doc, root, "lm_adapter_merged", g_yue2.lm_adapter_desc.c_str());
    char * json = yyjson_mut_write(doc, 0, NULL);
    res.set_content(json ? json : "{}", "application/json");
    yyjson_mut_doc_free(doc);
    if (json) {
        free(json);
    }
}

// POST /yue2/tokenize-check — bring-up: assemble the prefix and report its
// token count + resolved defaults, no GPU work. Safe to call on a cold
// server (only needs the LM GGUF's tokenizer KV, not resident weights).
static void yue2_handle_tokenize_check(const httplib::Request & req, httplib::Response & res) {
    std::lock_guard<std::mutex> lock(g_yue2_mutex);
    std::string                  err;
    if (!yue2_ensure_tokenizer(&err)) {
        yue2_json_error(res, 500, err);
        return;
    }
    Yue2Request preq;
    if (!yue2_parse_request(req.body, &preq, &err)) {
        yue2_json_error(res, 400, err);
        return;
    }
    yue2_request_resolve_defaults(&preq, g_yue2.lm_cfg);

    std::vector<int32_t> abc_ids;
    std::vector<int32_t> prefix;
    try {
        if (preq.abc_provided) {
            abc_ids = yue2_bpe_encode(&g_yue2_tok, preq.abc);
        }
        prefix = yue2_token_prefixes(&g_yue2_tok, preq.style, preq.lyrics, preq.cot,
                                     preq.abc_provided ? &abc_ids : nullptr);
    } catch (const std::exception & e) {
        yue2_json_error(res, 400, e.what());
        return;
    }

    yyjson_mut_doc * doc  = yyjson_mut_doc_new(NULL);
    yyjson_mut_val * root = yyjson_mut_obj(doc);
    yyjson_mut_doc_set_root(doc, root);
    yyjson_mut_obj_add_uint(doc, root, "n_prefix_tokens", prefix.size());
    yyjson_mut_obj_add_strcpy(doc, root, "cot", yue2_cot_name(preq.cot));
    yyjson_mut_obj_add_real(doc, root, "cfg_scale", preq.cfg_scale);
    yyjson_mut_obj_add_int(doc, root, "ode_steps", preq.ode_steps);
    yyjson_mut_obj_add_real(doc, root, "nar_cache_ratio", preq.nar_cache_ratio);
    char * json = yyjson_mut_write(doc, 0, NULL);
    res.set_content(json ? json : "{}", "application/json");
    yyjson_mut_doc_free(doc);
    if (json) {
        free(json);
    }
}

// POST /yue2/imatrix — activation-importance collection for quantization.
//
// See yue2-imatrix.h for what an imatrix is, why 2-3 bit quants need one, and
// why IQ2_XXS/IQ2_XS refuse to run without it. Mirrors
// minimax/mm3-server.h's mm3_handle_imatrix exactly (same action set, same
// response shape) — see that function's own comment for the full rationale;
// noted here only where YuE2 diverges.
//
//   {"action":"start"}                  arm; clears anything already collected
//   {"action":"start","keep":true}      arm and ADD to what is already there
//   {"action":"stop"}                   disarm, keep the accumulator
//   {"action":"status"}                 counts, no state change
//   {"action":"reset"}                  disarm and throw the accumulator away
//   {"action":"save","path":"out.gguf"} write it out (does NOT disarm)
//
// The calibration loop is: start -> N x POST /yue2/synth (poll GET /job?id=
// to completion each) -> save. Unlike MM3's lm-plan driver, a YuE2 /synth
// call IS the whole LM (plan + semantic AR + NAR flow all share one GGUF and
// one tmap_lm), so there is no cheaper LM-only endpoint to prefer here — see
// yue2-pipeline.h's yue2_pipeline_run, which counts one call as one chunk.
static void yue2_handle_imatrix(const httplib::Request & req, httplib::Response & res) {
    std::lock_guard<std::mutex> lock(g_yue2_mutex);

    yyjson_doc * doc  = req.body.empty() ? nullptr : yyjson_read(req.body.data(), req.body.size(), 0);
    yyjson_val * root = doc ? yyjson_doc_get_root(doc) : nullptr;
    if (!req.body.empty() && (!root || !yyjson_is_obj(root))) {
        if (doc) {
            yyjson_doc_free(doc);
        }
        yue2_json_error(res, 400, "body must be a JSON object");
        return;
    }
    struct DocGuard {
        yyjson_doc * d;
        ~DocGuard() {
            if (d) {
                yyjson_doc_free(d);
            }
        }
    } guard{ doc };

    yyjson_val * action_v = root ? yyjson_obj_get(root, "action") : nullptr;
    std::string  action   = (action_v && yyjson_is_str(action_v)) ? yyjson_get_str(action_v) : "";
    if (action.empty()) {
        action = "status";
    }

    std::vector<std::string> warnings;
    std::string              saved_path;

    if (action == "start") {
        if (!g_yue2.lm_resident) {
            yue2_json_error(res, 503, "the LM is not resident — POST /yue2/warm first");
            return;
        }
        yyjson_val * keep_v = root ? yyjson_obj_get(root, "keep") : nullptr;
        const bool   keep   = keep_v && yyjson_is_true(keep_v);
        if (!keep) {
            yue2_imatrix_reset();
        }

        // Only names that came out of the YuE2 LM GGUF are collectable, and
        // only the 2-D ones can ever be a matmul weight — derived from
        // tmap_lm rather than a name pattern so LoRA factors (if any ever
        // exist) or KV views can't drift into the set. AR blocks
        // (blk.N.attn_*/ffn_*), NAR twins (nar_blk.N.nar_attn_*/nar_ffn_*)
        // and the shared token_embd/output/latent_pos_embed/vae2llm/llm2vae/
        // time_embd tensors are all in this one tmap (05-gguf-layout.md §3).
        g_yue2_imatrix.allow.clear();
        for (const auto & kv : g_yue2.tmap_lm) {
            if (kv.second && ggml_n_dims(kv.second) >= 2) {
                g_yue2_imatrix.allow.insert(kv.first);
            }
        }
        if (g_yue2_imatrix.allow.empty()) {
            yue2_json_error(res, 500, "no LM weight names to collect — tmap_lm is empty");
            return;
        }

        if (g_yue2.lm.output && ggml_is_quantized(g_yue2.lm.output->type)) {
            warnings.push_back(std::string("the resident LM is ") + ggml_type_name(g_yue2.lm.output->type) +
                               " — collect on the f16 or bf16 LM, or the imatrix describes this "
                               "checkpoint's quantization damage instead of the model");
        }
        if (!g_yue2.lm_adapter_desc.empty()) {
            // Live since phase 3 of 08-nar-lora-trainer.md: collecting through
            // a merged adapter measures the ADAPTED model, and quantize.cpp
            // would then apply those importances to the base GGUF. MM3 warns
            // for the same reason (mm3-server.h:2138-2141).
            warnings.push_back("a " + (g_yue2.lm_adapter_family.empty() ? std::string("LoRA")
                                                                        : g_yue2.lm_adapter_family) +
                               " adapter is merged into the resident LM (" + g_yue2.lm_adapter_desc +
                               ") — the activations belong to the adapted model, not the base GGUF being "
                               "quantized");
        }
        g_yue2_imatrix.armed = true;
        fprintf(stderr, "[YUE2-IMAT] Armed over %zu LM tensors (LM = %s). Expect synth to run much slower.\n",
                g_yue2_imatrix.allow.size(), g_yue2.lm_file.found ? g_yue2.lm_file.name.c_str() : "?");
    } else if (action == "stop") {
        g_yue2_imatrix.armed = false;
    } else if (action == "reset") {
        g_yue2_imatrix.armed = false;
        yue2_imatrix_reset();
    } else if (action == "save") {
        yyjson_val * path_v = root ? yyjson_obj_get(root, "path") : nullptr;
        saved_path           = (path_v && yyjson_is_str(path_v)) ? yyjson_get_str(path_v) : "";
        if (saved_path.empty()) {
            yue2_json_error(res, 400, "save needs a \"path\"");
            return;
        }
        std::string err;
        if (!yue2_imatrix_save(saved_path, &err)) {
            yue2_json_error(res, 500, err.empty() ? "imatrix save failed" : err);
            return;
        }
        fprintf(stderr, "[YUE2-IMAT] Wrote %s (%zu tensors, %lld rows, %lld runs)\n", saved_path.c_str(),
                g_yue2_imatrix.ent.size(), (long long) yue2_imatrix_total_rows(), (long long) g_yue2_imatrix.runs);
    } else if (action != "status") {
        yue2_json_error(res, 400, "action must be start, stop, status, reset or save");
        return;
    }

    const size_t usable = yue2_imatrix_usable();
    if (g_yue2_imatrix.ent.size() && usable < g_yue2_imatrix.ent.size()) {
        char buf[200];
        snprintf(buf, sizeof(buf),
                 "%zu of %zu seen tensors have NO finite rows and will be omitted — the LM forward is producing "
                 "non-finite activations",
                 g_yue2_imatrix.ent.size() - usable, g_yue2_imatrix.ent.size());
        warnings.push_back(buf);
    }

    yyjson_mut_doc * o    = yyjson_mut_doc_new(NULL);
    yyjson_mut_val * orot = yyjson_mut_obj(o);
    yyjson_mut_doc_set_root(o, orot);
    yyjson_mut_obj_add_bool(o, orot, "armed", g_yue2_imatrix.armed);
    yyjson_mut_obj_add_uint(o, orot, "runs", (uint64_t) g_yue2_imatrix.runs);
    yyjson_mut_obj_add_uint(o, orot, "tensors", (uint64_t) g_yue2_imatrix.ent.size());
    yyjson_mut_obj_add_uint(o, orot, "tensors_expected", (uint64_t) g_yue2_imatrix.allow.size());
    yyjson_mut_obj_add_uint(o, orot, "rows", (uint64_t) yue2_imatrix_total_rows());
    yyjson_mut_obj_add_uint(o, orot, "usable_tensors", (uint64_t) usable);
    yyjson_mut_obj_add_uint(o, orot, "bad_rows", (uint64_t) g_yue2_imatrix.bad_rows);
    yyjson_mut_obj_add_uint(o, orot, "matmuls", (uint64_t) g_yue2_imatrix.nodes);
    yyjson_mut_obj_add_uint(o, orot, "skipped_type", (uint64_t) g_yue2_imatrix.skipped_type);
    yyjson_mut_obj_add_uint(o, orot, "skipped_stride", (uint64_t) g_yue2_imatrix.skipped_stride);
    yyjson_mut_obj_add_uint(o, orot, "skipped_shape", (uint64_t) g_yue2_imatrix.skipped_shape);
    yyjson_mut_obj_add_strcpy(o, orot, "lm", g_yue2.lm_file.found ? g_yue2.lm_file.name.c_str() : "");
    if (!saved_path.empty()) {
        yyjson_mut_obj_add_strcpy(o, orot, "path", saved_path.c_str());
    }
    if (!warnings.empty()) {
        yyjson_mut_val * w = yyjson_mut_arr(o);
        for (const auto & s : warnings) {
            yyjson_mut_arr_add_strcpy(o, w, s.c_str());
        }
        yyjson_mut_obj_add_val(o, orot, "warnings", w);
    }
    char * json = yyjson_mut_write(o, 0, NULL);
    yyjson_mut_doc_free(o);
    res.set_content(json ? json : "{}", "application/json");
    if (json) {
        free(json);
    }
}

// ── POST /yue2/align — forced alignment of the rendered audio to its lyrics ──
//
// The inference-side half of `ace-train yue2-align` (train/yue2-align-run.h):
// the SAME MMS_FA port and the SAME CTC Viterbi, handed a finished render and
// the lyrics it was sung from instead of a dataset manifest. Read that file's
// header for what the two stages are and what they were gated against; the
// only things that differ here are where the audio comes from (an HTTP part,
// not a Demucs stem on disk) and where the spans go (JSON, not the .f32 the AR
// trainer reads).
//
// It exists because YuE2's DiT has no lyric-alignment head, so there is no
// attention to read the way ACE reads its own — this is what YuE2 has instead,
// and it is the aligner upstream itself uses for cursor prep. The spans are
// scored against the lyrics the user actually supplied, so a word is never
// invented the way a transcriber can invent one.
//
// WHOLE TRACK, ONE FORWARD — the trainer's rule, for the trainer's reason:
// MMS_FA layer-normalises the waveform once over its entire input, so a track
// aligned in pieces is a different model input in every piece.
//
// The model is loaded per request and freed again. It is 1.26 GB of F32 that
// nothing else in a render wants resident, and alignment happens once per
// track at the very end, after the LM and the VAE are done with the card.
// ponytail: load/free per request; make it resident if batch alignment ever
// becomes a thing.
static std::mutex g_yue2_align_mutex;

// `mms-fa-f32.gguf` in the YuE2 search dirs, else any `mms-fa-*.gguf` — the
// same preference in the same order as the Node side's
// resolveYue2AlignerModel(): F32 by name because the port's stage gates were
// measured in fp32, and the glob so an F16 build can be dropped in later
// without a code change.
static std::string yue2_find_mmsfa(const Yue2Model & m) {
    for (const auto & dir : m.search_dirs) {
        const std::string preferred = dir + YUE2_SEP "mms-fa-f32.gguf";
        if (yue2_file_exists(preferred)) {
            return preferred;
        }
        std::vector<std::string> names;
        yue2_list_dir(dir, &names);
        std::sort(names.begin(), names.end());
        for (const auto & n : names) {
            if (n.size() > 12 && n.compare(0, 7, "mms-fa-") == 0 && n.compare(n.size() - 5, 5, ".gguf") == 0) {
                return dir + YUE2_SEP + n;
            }
        }
    }
    return "";
}

// multipart/form-data: file part `audio` (WAV or MP3, any rate), text part
// `lyrics` (the EXACT string the render was given — the char offsets below
// index into it, so a re-wrapped or re-cased copy misplaces every word).
static void yue2_handle_align(const httplib::Request & req, httplib::Response & res) {
    if (!req.form.has_file("audio")) {
        yue2_json_error(res, 400, "POST multipart/form-data with an `audio` file part and a `lyrics` text part");
        return;
    }
    const std::string & audio  = req.form.get_file("audio").content;
    // CR is dropped, not counted. multipart/form-data normalises a text part's
    // newlines to CRLF (undici does, per the spec), so the lyrics a caller
    // sent as `\n` arrive here as `\r\n` — and the char offsets below would
    // then run one ahead, per preceding line, of the string the CALLER will
    // index with. Both ends count a `\n`-only string.
    std::string lyrics = req.form.get_field("lyrics");
    lyrics.erase(std::remove(lyrics.begin(), lyrics.end(), '\r'), lyrics.end());
    if (audio.empty()) {
        yue2_json_error(res, 400, "the `audio` part is empty");
        return;
    }
    if (lyrics.find_first_not_of(" \t\r\n") == std::string::npos) {
        yue2_json_error(res, 400, "the `lyrics` part is empty — there is nothing to align to");
        return;
    }

    std::string model_path;
    {
        std::lock_guard<std::mutex> lock(g_yue2_mutex);
        model_path = yue2_find_mmsfa(g_yue2);
    }
    if (model_path.empty()) {
        yue2_json_error(res, 404,
                        "the MMS_FA aligner is not installed — install \"YuE2 Lyric Aligner\" (mms-fa-f32.gguf) "
                        "from the Model Manager");
        return;
    }

    // One at a time: the forward wants ~5 GB of compute buffer, and the
    // Viterbi lattice is T x (2N+1) doubles on top of it.
    std::lock_guard<std::mutex> lock(g_yue2_align_mutex);

    // Decode to mono at the model's 16 kHz, exactly as read_stem_16k does.
    int     n_in = 0, sr_in = 0;
    float * planar = audio_read_buf((const uint8_t *) audio.data(), audio.size(), &n_in, &sr_in);
    if (!planar || n_in <= 0 || sr_in <= 0) {
        free(planar);
        yue2_json_error(res, 400, "cannot decode the `audio` part (WAV and MP3 are the formats this reader knows)");
        return;
    }
    std::vector<float> mono((size_t) n_in);
    for (int i = 0; i < n_in; i++) {
        mono[(size_t) i] = 0.5f * (planar[i] + planar[n_in + i]);
    }
    free(planar);

    std::vector<float> pcm;
    if (sr_in == 16000) {
        pcm = std::move(mono);
    } else {
        int     n16 = 0;
        float * r   = audio_resample(mono.data(), n_in, sr_in, 16000, 1, &n16);
        if (!r || n16 <= 0) {
            free(r);
            yue2_json_error(res, 500, "resample to 16 kHz failed");
            return;
        }
        pcm.assign(r, r + n16);
        free(r);
    }
    const double audio_s = (double) pcm.size() / 16000.0;

    // static for the reason train/yue2-align-run.h gives: the backend handles
    // and the weight context do not belong on a request thread's stack.
    // Serialised by g_yue2_align_mutex above.
    static Yue2MmsfaModel m;
    std::string           err;
    const auto            t0 = std::chrono::steady_clock::now();
    if (!yue2_mmsfa_load(&m, model_path, &err)) {
        yue2_json_error(res, 500, err.empty() ? "cannot load the MMS_FA aligner" : err);
        return;
    }
    const int C = (int) m.cfg.n_labels;
    if (C <= 1 || m.cfg.labels.size() != (size_t) C) {
        yue2_mmsfa_free(&m);
        yue2_json_error(res, 500, "the aligner GGUF does not declare its CTC labels");
        return;
    }

    Yue2MmsfaGraph     g;
    std::vector<float> em;
    // The health probe after the forward try-locks the job locks (#242), in
    // their order: g_yue2_mutex, then g_yue2_nar_mutex; a running job holds
    // them, so the probe is skipped then. Neither is held here.
    Yue2MmsfaOptions   mopt;
    mopt.probe_lock  = &g_yue2_mutex;
    mopt.probe_lock2 = &g_yue2_nar_mutex;
    bool ok = yue2_mmsfa_emissions(m, &g, pcm.data(), (int64_t) pcm.size(), &em, mopt, nullptr, &err);
    const auto         t1     = std::chrono::steady_clock::now();
    const int64_t      frames = ok ? (int64_t) em.size() / C : 0;
    std::vector<float> rows5;
    if (ok) {
        // The star lattice, not the trainer's: an ad-lib, a backing "ah" pad or
        // an outro chant is parked in a garbage state instead of being explained
        // by stretching a lyric character over it (see yue2-ctc-align.h).
        // `ace-train yue2-align` still writes cursor_words with
        // yue2_cursor_align, so the AR trainer's --cursor-weight targets do not
        // move with this.
        ok = yue2_cursor_align_star(em.data(), frames, C, audio_s, m.cfg.labels, lyrics,
                                    YUE2_ALIGN_STAR_MARGIN, &rows5, &err);
    }
    const auto t2 = std::chrono::steady_clock::now();
    yue2_mmsfa_graph_free(&g);
    yue2_mmsfa_free(&m);
    if (!ok) {
        yue2_json_error(res, 500, err.empty() ? "alignment failed" : err);
        return;
    }

    const size_t n_words = rows5.size() / 5;
    fprintf(stderr, "[YUE2-ALIGN] %.1f s of audio, %lld frames, %zu words | model %.0f ms, viterbi %.0f ms\n", audio_s,
            (long long) frames, n_words, std::chrono::duration<double, std::milli>(t1 - t0).count(),
            std::chrono::duration<double, std::milli>(t2 - t1).count());

    yyjson_mut_doc * doc  = yyjson_mut_doc_new(NULL);
    yyjson_mut_val * root = yyjson_mut_obj(doc);
    yyjson_mut_doc_set_root(doc, root);
    yyjson_mut_obj_add_real(doc, root, "audio_s", audio_s);
    yyjson_mut_obj_add_int(doc, root, "frames", (int64_t) frames);
    yyjson_mut_obj_add_strcpy(doc, root, "model", yue2_basename(model_path).c_str());
    yyjson_mut_val * words = yyjson_mut_arr(doc);
    yyjson_mut_obj_add_val(doc, root, "words", words);
    for (size_t i = 0; i < n_words; i++) {
        const float *    r = rows5.data() + i * 5;
        yyjson_mut_val * w = yyjson_mut_obj(doc);
        yyjson_mut_obj_add_real(doc, w, "start", r[0]);
        yyjson_mut_obj_add_real(doc, w, "end", r[1]);
        yyjson_mut_obj_add_real(doc, w, "score", r[2]);
        // CODEPOINT offsets into the `lyrics` part, not bytes — see
        // yue2_cursor_words_of. They are what makes a word's line and its
        // [Section] recoverable without matching any text.
        yyjson_mut_obj_add_int(doc, w, "char0", (int64_t) r[3]);
        yyjson_mut_obj_add_int(doc, w, "char1", (int64_t) r[4]);
        yyjson_mut_arr_add_val(words, w);
    }
    char * json = yyjson_mut_write(doc, 0, NULL);
    yyjson_mut_doc_free(doc);
    res.set_content(json ? json : "{}", "application/json");
    if (json) {
        free(json);
    }
}

// POST /yue2/synth — the production endpoint. Parses the request, creates a
// job on the SHARED job system, and hands the render to the one GPU worker
// thread; returns immediately with the job id (same shape ACE/MM3 already
// use: poll GET /job?id=, fetch with GET /job?id=&result=1).
static void yue2_handle_synth(const httplib::Request & req, httplib::Response & res) {
    Yue2Request preq;
    std::string err;
    if (!yue2_parse_request(req.body, &preq, &err)) {
        yue2_json_error(res, 400, err);
        return;
    }
    preq.vae_chunk = g_synth_params.vae_chunk;  // VAE Chunk Size setting (#350)
    // The job's own model pick (#204): lm_adapter and lm_type with exactly the
    // select-model rules, applied by the work thread when the job starts.
    if (yyjson_doc * d = yyjson_read(req.body.data(), req.body.size(), 0)) {
        yyjson_val * root = yyjson_doc_get_root(d);
        bool         ok   = true;
        if (yyjson_is_obj(root)) {
            ok = yue2_parse_adapter_field(root, &preq.lm_adapter, &preq.lm_adapter_given, &err);
            yyjson_val * lt = yyjson_obj_get(root, "lm_type");
            if (ok && lt && yyjson_is_str(lt)) {
                preq.lm_type       = yyjson_get_str(lt);
                preq.lm_type_given = true;
            } else if (ok && lt && !yyjson_is_null(lt)) {
                ok  = false;
                err = "lm_type must be a string";
            }
        }
        yyjson_doc_free(d);
        if (!ok) {
            yue2_json_error(res, 400, err.empty() ? "invalid lm_adapter" : err);
            return;
        }
    }
    auto job = job_create();
    work_push([job, preq]() mutable { yue2_synth_worker(job, std::move(preq)); });
    res.set_content("{\"id\":\"" + job->id + "\"}", "application/json");
}

static void yue2_register_routes(httplib::Server & svr, const char * models_dir) {
    {
        std::lock_guard<std::mutex> lock(g_yue2_mutex);
        yue2_discover(&g_yue2, models_dir);
        // The tokenizer's companion decoder adapter under every NAR load
        // (yue2-model.h, companion_enabled). YUE2_NO_COMPANION=1 opts out.
        g_yue2.companion_enabled = std::getenv("YUE2_NO_COMPANION") == nullptr;
    }
    svr.Get("/yue2/props", yue2_handle_props);
    svr.Post("/yue2/warm", yue2_handle_warm);
    svr.Post("/yue2/unload", yue2_handle_unload);
    svr.Post("/yue2/select-model", yue2_handle_select_model);
    svr.Post("/yue2/tokenize-check", yue2_handle_tokenize_check);
    svr.Post("/yue2/synth", yue2_handle_synth);
    svr.Post("/yue2/imatrix", yue2_handle_imatrix);
    svr.Post("/yue2/align", on_worker(yue2_handle_align));
    fprintf(stderr, "[Server] YuE2 routes registered (models_dir=%s, available=%s)\n", models_dir,
            yue2_available(g_yue2) ? "yes" : "no");
}
