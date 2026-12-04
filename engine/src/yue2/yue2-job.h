#pragma once
// yue2/yue2-job.h — wires yue2-pipeline.h into the shared Job/work_push
// system defined earlier in engine/tools/hot-step-server.cpp. Milestones
// M7/M8, docs/plans/yue2/06-engine-port-plan.md §7.
//
// HOT-Step file (no acestep.cpp analog). MID-FILE include (same convention as
// minimax/mm3-job.h): needs Job, job_create(), job_set_phase(), work_push()
// and g_store, all defined earlier in hot-step-server.cpp. Registers NO
// routes of its own — yue2-server.h (which includes this file) is what calls
// svr.Post("/yue2/synth", ...); this file only supplies the worker function
// and the process-wide YuE2 model/tokenizer state.
//
// Unlike MM3, YuE2 registers no separate job route at all (no /yue2/job) —
// progress/result/cancel all go through the SHARED /job routes
// (hot-step-server.cpp's own GET/POST /job, already serving ACE and MM3).
// This file's only obligation is to keep Job's generic phase/result fields
// (plus the two additive result_end_reason/result_stage_end_reasons fields)
// correctly filled while the pipeline runs.
//
// `arbitratesResidencyInEngine = false` for YuE2 (docs/plans/yue2/
// 01-seam-design.md §2.5, same value as ACE's own) — the Node-side eviction
// runner clears other families' VRAM before calling this backend; this file
// only handles YuE2's OWN "keep loaded" toggle (g_keep_loaded), mirroring
// mm3-job.h's own release_if_transient posture but far simpler (no AR
// cache/Plank/ensemble state to consider).

#include "yue2-model.h"
#include "yue2-pipeline.h"
#include "yue2-request.h"
#include "yue2-tokenizer.h"

#include "audio-io.h"
#include "yyjson.h"

#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

static std::mutex   g_yue2_mutex;
static Yue2Model     g_yue2;
static BPETokenizer g_yue2_tok;
static bool           g_yue2_tok_loaded = false;

// Loads the BPE tokenizer from the LM GGUF the first time it's needed.
// Caller must hold g_yue2_mutex and must already know g_yue2.lm_file is
// present/probed (yue2_available(g_yue2)).
static bool yue2_ensure_tokenizer(std::string * err) {
    if (g_yue2_tok_loaded) {
        return true;
    }
    if (!yue2_available(g_yue2)) {
        if (err) {
            *err = "YuE2 LM GGUF not found or metadata probe failed";
        }
        return false;
    }
    if (!yue2_tokenizer_load_from_gguf(&g_yue2_tok, g_yue2.lm_file.path)) {
        if (err) {
            *err = "failed to load the YuE2 tokenizer from " + g_yue2.lm_file.path;
        }
        return false;
    }
    g_yue2_tok_loaded = true;
    return true;
}

static const char * yue2_stage_name(Yue2Stage s) {
    switch (s) {
        case YUE2_STAGE_PLAN:
            return "plan";
        case YUE2_STAGE_SEMANTIC:
            return "semantic";
        case YUE2_STAGE_NAR:
            return "nar";
        case YUE2_STAGE_VAE:
            return "vae";
    }
    return "?";
}

static JobPhase yue2_job_phase_for_stage(Yue2Stage s) {
    switch (s) {
        case YUE2_STAGE_PLAN:
            return JobPhase::YUE2_PLAN;
        case YUE2_STAGE_SEMANTIC:
            return JobPhase::YUE2_SEMANTIC;
        case YUE2_STAGE_NAR:
            return JobPhase::YUE2_NAR;
        case YUE2_STAGE_VAE:
            return JobPhase::VAE_DECODE;  // same concept ACE's own VAE_DECODE phase names
    }
    return JobPhase::DIT_INFERENCE;
}

// ── The NAR lane ────────────────────────────────────────────────────────────
//
// A second GPU thread for the render half. The work_push() thread composes
// (plan + semantic + seal, the AR half, on the shared backend) and hands the
// sealed song here, where the NAR half and the VAE run on the model's second
// backend instance (yue2_nar_backend) while the work thread already composes
// the next song. AR is the longer stage and latency-bound (one small kernel
// after another); the NAR is a few big graphs, so the two fill each other's
// gaps on one GPU. Both halves must stay resident, so the lane only opens
// under --keep-loaded; with strict eviction the render runs inline as before.
//
// g_yue2_nar_mutex is held while the lane computes. Anything that changes the
// model's residency or weights (warm, unload, select-model, adapter merges)
// takes it after g_yue2_mutex, so a render never sees weights move under it.
//
// The mutex only covers the render in flight. A render still waiting in the
// queue was composed under the weights resident at push time and must render
// under them too (#204), so a caller that is about to CHANGE the weights first
// drains the lane with yue2_nar_lane_drain(). g_yue2_nar_pending counts pushed
// renders not yet finished (queued plus active); it moves only in
// yue2_nar_lane_push and yue2_nar_lane_main, under g_yue2_nar_qmutex.
static std::mutex                        g_yue2_nar_mutex;
static std::deque<std::function<void()>> g_yue2_nar_queue;
static std::mutex                        g_yue2_nar_qmutex;
static std::condition_variable           g_yue2_nar_cv;
static std::condition_variable           g_yue2_nar_idle_cv;  // pending reached 0, or stop
static int                               g_yue2_nar_pending = 0;
static std::thread                       g_yue2_nar_thread;
static bool                              g_yue2_nar_stop = false;

static void yue2_nar_lane_main() {
    for (;;) {
        std::function<void()> fn;
        {
            std::unique_lock<std::mutex> lock(g_yue2_nar_qmutex);
            g_yue2_nar_cv.wait(lock, [] { return g_yue2_nar_stop || !g_yue2_nar_queue.empty(); });
            if (g_yue2_nar_stop) {
                break;  // finishes the current render, drops the rest (same as worker_main)
            }
            fn = std::move(g_yue2_nar_queue.front());
            g_yue2_nar_queue.pop_front();
        }
        fn();
        {
            std::lock_guard<std::mutex> lock(g_yue2_nar_qmutex);
            if (--g_yue2_nar_pending == 0) {
                g_yue2_nar_idle_cv.notify_all();
            }
        }
    }
}

static void yue2_nar_lane_push(std::function<void()> fn) {
    std::lock_guard<std::mutex> lock(g_yue2_nar_qmutex);
    if (!g_yue2_nar_thread.joinable()) {
        g_yue2_nar_thread = std::thread(yue2_nar_lane_main);
    }
    g_yue2_nar_queue.push_back(std::move(fn));
    g_yue2_nar_pending++;
    g_yue2_nar_cv.notify_one();
}

// Block until every render handed to the lane has finished. Call it before
// changing weights, holding g_yue2_mutex (so nothing new can be pushed: the
// only push site runs under it) and NOT holding g_yue2_nar_mutex (the lane
// needs it to finish). Zero pending returns at once. Returns false if the lane
// is stopping, whose dropped renders will never finish; the caller must then
// leave the weights alone.
static bool yue2_nar_lane_drain(const char * who) {
    std::unique_lock<std::mutex> lock(g_yue2_nar_qmutex);
    if (g_yue2_nar_pending == 0) {
        return true;
    }
    fprintf(stderr, "[YuE2] %s: waiting for %d NAR render(s) before the weights change\n", who, g_yue2_nar_pending);
    g_yue2_nar_idle_cv.wait(lock, [] { return g_yue2_nar_stop || g_yue2_nar_pending == 0; });
    if (g_yue2_nar_pending != 0) {
        fprintf(stderr, "[YuE2] %s: NAR lane stopping, weights left unchanged\n", who);
        return false;
    }
    fprintf(stderr, "[YuE2] %s: NAR lane drained, changing weights\n", who);
    return true;
}

// Would this pick move weights? The comparisons both the select-model route
// and a job's own pick tear down on, and the only ones: a repeat pick (same
// lm_type, same yue2_adapter_key) is free and keeps the resident model.
static bool yue2_pick_changes(bool lm_type_given, const std::string & lm_type, bool adapter_given,
                              const std::vector<Yue2AdapterSpec> & adapters) {
    return (lm_type_given && lm_type != g_yue2.lm_type_want) ||
           (adapter_given && yue2_adapter_key(adapters) != yue2_adapter_key(g_yue2.lm_adapter_want));
}

// Make the pick the wanted one. Caller holds g_yue2_mutex and g_yue2_nar_mutex
// with the lane drained (yue2_nar_lane_drain).
//
// lm_type: full teardown. yue2_unload() drops LM+VAE together (no LM-only
// free exists), then re-discover pins the new LM file; the next load brings
// the VAE back as on a cold start.
//
// Adapter set: a real change forces the same full teardown, because that is
// the ONLY thing standing between a second selection and a doubled merge (see
// Yue2Model::lm_adapter_want). No re-discover: the GGUF pin has not moved. The
// merge itself happens on the next load, and a bad path or an unmergeable
// quant fails THAT call loudly.
static void yue2_apply_pick(bool lm_type_given, const std::string & lm_type, bool adapter_given,
                            const std::vector<Yue2AdapterSpec> & adapters) {
    if (lm_type_given && lm_type != g_yue2.lm_type_want) {
        yue2_unload(&g_yue2);
        g_yue2.lm_type_want = lm_type;
        yue2_discover(&g_yue2, g_yue2.models_dir.c_str(), lm_type.empty() ? nullptr : lm_type.c_str());
    }
    if (adapter_given && yue2_adapter_key(adapters) != yue2_adapter_key(g_yue2.lm_adapter_want)) {
        yue2_unload(&g_yue2);
        g_yue2.lm_adapter_want = adapters;
    }
}

// Called once at shutdown after the work thread has been joined.
static void yue2_nar_lane_stop() {
    {
        std::lock_guard<std::mutex> lock(g_yue2_nar_qmutex);
        g_yue2_nar_stop = true;
    }
    g_yue2_nar_cv.notify_one();
    g_yue2_nar_idle_cv.notify_all();  // a drain waiter must not outlive the lane
    if (g_yue2_nar_thread.joinable()) {
        g_yue2_nar_thread.join();
    }
}

// May this job's render overlap the next job's composing? Caller holds
// g_yue2_mutex. Creates the second backend on first use.
static bool yue2_overlap_ok(Yue2Model & m, const Yue2Request & req, bool evict_strict, std::string * why) {
    if (evict_strict) {
        *why = "keep models loaded is off";
        return false;
    }
    if (std::getenv("YUE2_NO_OVERLAP")) {
        *why = "YUE2_NO_OVERLAP is set";
        return false;
    }
    if (!m.backend || strcmp(ggml_backend_name(m.backend), "CPU") == 0) {
        *why = "CPU backend";
        return false;
    }
    if (m.convrot) {
        *why = "ConvRot inference";  // ponytail: the INT8 path binds the shared backend at load; untested on two
        return false;
    }
    if (!req.nar_solver.empty() || !req.nar_scheduler.empty()) {
        *why = "Lua NAR plugins share one interpreter with the work thread";
        return false;
    }
    if (!m.nar_resident || !m.vae_resident) {
        *why = "NAR half or VAE not resident";
        return false;
    }
    // Room for the render's compute buffers next to the next song's KV cache.
    size_t             free_b = 0, total_b = 0;
    ggml_backend_dev_t dev = ggml_backend_get_device(m.backend);
    if (dev) {
        ggml_backend_dev_memory(dev, &free_b, &total_b);
    }
    double min_gb = 4.0;
    if (const char * e = std::getenv("YUE2_OVERLAP_MIN_FREE_GB")) {
        min_gb = atof(e);
    }
    if (dev && (double) free_b / (1024.0 * 1024.0 * 1024.0) < min_gb) {
        char buf[96];
        snprintf(buf, sizeof(buf), "%.1f GB free, need %.1f", (double) free_b / (1024.0 * 1024.0 * 1024.0), min_gb);
        *why = buf;
        return false;
    }
    if (!m.backend_nar) {
        // The lane is idle here (every render on it holds g_yue2_nar_mutex).
        std::lock_guard<std::mutex> nar_lock(g_yue2_nar_mutex);
        m.backend_nar = backend_init_extra("YuE2-NAR");
        if (!m.backend_nar) {
            *why = "no second backend instance";
            return false;
        }
    }
    return true;
}

// Fill the Job's terminal fields from a finished (or failed) run.
static void yue2_job_finish(const std::shared_ptr<Job> & job, const Yue2Request & req, Yue2PipelineResult & result,
                            bool ok, const std::string & err) {
    std::string failure = err;
    if (ok && !req.plan_only && !req.semantic_only) {
        for (const auto & track : result.tracks) {
            if (!synth_finite(track.audio_planar.data(), track.audio_planar.size(), "YuE2 final PCM", &failure)) {
                ok = false;
                break;
            }
        }
    }
    if (!ok) {
        const bool cancelled = job->cancel.load();
        job->result_body = failure.empty() ? "YuE2 generation failed" : failure;
        job->result_error = job->result_body;
        job->result_mime  = "text/plain";
        fprintf(stderr, "[YuE2-Job] %s: %s: %s\n", job->id.c_str(), cancelled ? "cancelled" : "FAILED",
                job->result_body.c_str());
        job_set_phase(*job, cancelled ? JobPhase::CANCELLED : JobPhase::FAILED);
        job->status.store(cancelled ? 3 : 2);
        return;
    }
    if (result.tracks.empty()) {
        job->result_body = "YuE2 pipeline returned no tracks";
        job->result_mime  = "text/plain";
        job_set_phase(*job, JobPhase::FAILED);
        job->status.store(2);
        return;
    }

    // Per-track stage reasons as a JSON object string: only plan/semantic
    // carry a meaningful terminator/limit value (06-engine-port-plan.md §7) —
    // nar/vae stay absent, never a fabricated "completed" value.
    auto stage_reasons_json = [](const Yue2TrackResult & tr) -> std::string {
        yyjson_mut_doc * doc  = yyjson_mut_doc_new(NULL);
        yyjson_mut_val * root = yyjson_mut_obj(doc);
        yyjson_mut_doc_set_root(doc, root);
        for (int s = 0; s < 2; s++) {
            if (!tr.stage_end_reason[s].empty()) {
                yyjson_mut_obj_add_strcpy(doc, root, yue2_stage_name((Yue2Stage) s), tr.stage_end_reason[s].c_str());
            }
        }
        char *      json = yyjson_mut_write(doc, 0, NULL);
        std::string out  = json ? json : "{}";
        yyjson_mut_doc_free(doc);
        if (json) free(json);
        return out;
    };

    const Yue2TrackResult & first = result.tracks[0];
    if (req.plan_only) {
        // The score IS the result body; it is also spliced into the status
        // JSON (result_abc) so a poller gets it without a second fetch.
        job->result_body = first.score_abc;
        job->result_mime  = "text/plain; charset=utf-8";
    } else if (req.semantic_only) {
        std::string body = "[";
        for (size_t i = 0; i < first.semantic_ids.size(); i++) {
            if (i) body += ',';
            body += std::to_string(first.semantic_ids[i]);
        }
        body += "]";
        job->result_body = std::move(body);
        job->result_mime  = "application/json";
    } else if (result.tracks.size() == 1) {
        job->result_body = audio_encode_wav_s16(first.audio_planar.data(), (int) first.samples, result.sample_rate);
        job->result_mime  = "audio/wav";
    } else {
        // multiple tracks: multipart/mixed, each part is raw audio, song-major
        const std::string boundary = "yue2-batch-boundary";
        std::string       body;
        for (const Yue2TrackResult & tr : result.tracks) {
            body += "--" + boundary + "\r\n";
            body += "Content-Type: audio/wav\r\n\r\n";
            body += audio_encode_wav_s16(tr.audio_planar.data(), (int) tr.samples, result.sample_rate);
            body += "\r\n";
        }
        body += "--" + boundary + "--\r\n";
        job->result_body = std::move(body);
        job->result_mime  = "multipart/mixed; boundary=" + boundary;
    }
    job->result_abc               = first.score_abc;
    job->result_end_reason        = result.end_reason;
    job->result_stage_end_reasons = stage_reasons_json(first);
    {
        // "tracks": one entry per part, in part order, so the Node side can
        // pair each WAV with the seeds it consumed and its own end reason.
        yyjson_mut_doc * doc = yyjson_mut_doc_new(NULL);
        yyjson_mut_val * arr = yyjson_mut_arr(doc);
        yyjson_mut_doc_set_root(doc, arr);
        for (const Yue2TrackResult & tr : result.tracks) {
            yyjson_mut_val * o = yyjson_mut_obj(doc);
            yyjson_mut_obj_add_int(doc, o, "song", tr.song);
            yyjson_mut_obj_add_int(doc, o, "variation", tr.variation);
            // Decimal strings: a uint64 past 2^53 does not survive the Node side's JSON.parse.
            yyjson_mut_obj_add_strcpy(doc, o, "seed", std::to_string(tr.seed).c_str());
            yyjson_mut_obj_add_strcpy(doc, o, "noise_seed", std::to_string(tr.noise_seed).c_str());
            yyjson_mut_obj_add_strcpy(doc, o, "end_reason", tr.end_reason.c_str());
            yyjson_mut_obj_add_int(doc, o, "frames", (int) tr.total_frames);
            yyjson_mut_obj_add_int(doc, o, "audio_from", (int) tr.audio_from);
            const std::string sr = stage_reasons_json(tr);
            yyjson_doc * srd = yyjson_read(sr.data(), sr.size(), 0);
            if (srd) {
                yyjson_mut_obj_add_val(doc, o, "stage_end_reasons", yyjson_val_mut_copy(doc, yyjson_doc_get_root(srd)));
                yyjson_doc_free(srd);
            }
            if (!tr.score_abc.empty()) yyjson_mut_obj_add_strn(doc, o, "abc", tr.score_abc.c_str(), tr.score_abc.size());
            // The composer's codec stream, so a later request can resume it
            // with codec_ids + continue_codec_ids (section-by-section takes).
            if (!tr.semantic_ids.empty()) {
                yyjson_mut_obj_add_val(doc, o, "semantic_ids",
                                       yyjson_mut_arr_with_sint32(doc, tr.semantic_ids.data(), tr.semantic_ids.size()));
            }
            yyjson_mut_arr_add_val(arr, o);
        }
        char * json = yyjson_mut_write(doc, 0, NULL);
        job->result_tracks = json ? json : "[]";
        yyjson_mut_doc_free(doc);
        if (json) free(json);
    }

    job_set_phase(*job, JobPhase::DONE);
    job->status.store(1);
    fprintf(stderr, "[YuE2-Job] %s: stage_ms plan=%.1f semantic=%.1f nar=%.1f vae=%.1f\n",
            job->id.c_str(), result.stage_ms[YUE2_STAGE_PLAN], result.stage_ms[YUE2_STAGE_SEMANTIC],
            result.stage_ms[YUE2_STAGE_NAR], result.stage_ms[YUE2_STAGE_VAE]);
    fprintf(stderr, "[YuE2-Job] %s: done (%zu track(s), %lld frames, %lld samples, end_reason=%s)\n", job->id.c_str(),
            result.tracks.size(), (long long) first.total_frames, (long long) first.samples,
            result.end_reason.c_str());
}

// The one worker function, run on the shared work_push() GPU-serializing
// thread. Non-streaming; a request may carry lm_batch_size songs x
// synth_batch_size noise variations (doc 30 #6), which come back song-major
// as multipart/mixed — the same shape ACE's own batch path emits
// (hot-step-server.cpp), plus a per-track "tracks" array on the status JSON.
// Composes here; renders here too unless the NAR lane above takes the song.
static void yue2_synth_worker(std::shared_ptr<Job> job, Yue2Request req_in) {
    if (job->cancel.load()) {
        job_set_phase(*job, JobPhase::CANCELLED);
        job->status.store(3);
        return;
    }

    std::lock_guard<std::mutex> lock(g_yue2_mutex);

    job_set_phase(*job, JobPhase::LOADING_DIT);
    std::string err;
    // Residency (doc 30 #5): with "keep models loaded" off — ACE's own
    // EVICT_STRICT default — the pipeline walks the AR half, the NAR half and
    // the VAE through VRAM one at a time and loads each itself; with it on,
    // everything is brought up here and stays. A plan-only job never decodes,
    // so it never needs the VAE resident.
    const bool evict_strict = !g_keep_loaded;
    auto       req          = std::make_shared<Yue2Request>(std::move(req_in));
    req->songs_dropped      = &job->songs_dropped;
    // YuE2 loads through its own WeightCtx, outside the ModelStore, so the
    // store never evicts for it. Under STRICT the store still parks 0-byte
    // entries after use (the ONNX Runtime SA3 sessions did, #160, #195), and
    // their real VRAM can make the AR load OOM. Clear the store first, as mm3-job.h does;
    // entries still referenced (a refine in flight) are skipped.
    if (evict_strict && g_store) {
        int still = 0;
        store_evict_all(g_store, &still);
        if (still > 0) {
            fprintf(stderr, "[YuE2-Job] %s: %d store module(s) still in use, YuE2 load may not fit\n",
                    job->id.c_str(), still);
        }
    }
    // Weights move here in two cases, and renders still on the NAR lane were
    // composed under the current ones, so both drain the lane first and hold
    // it while the weights move (#204):
    //   - the job's own pick (lm_type / adapters) differs from what is wanted
    //     now: the pick at enqueue is the one that renders;
    //   - a different VAE variant than the resident one makes yue2_load_parts
    //     free and reload the VAE.
    const bool pick_changes =
        yue2_pick_changes(req->lm_type_given, req->lm_type, req->lm_adapter_given, req->lm_adapter);
    const bool vae_swap = !evict_strict && g_yue2.vae_resident && !req->plan_only && !req->semantic_only &&
                          g_yue2.vae_loaded_variant != req->vae_variant;
    std::unique_lock<std::mutex> vae_swap_lock;
    if (pick_changes || vae_swap) {
        if (!yue2_nar_lane_drain(pick_changes ? "job pick" : "vae variant change")) {
            job->result_body = "YuE2 engine is shutting down";
            job->result_mime = "text/plain";
            job_set_phase(*job, JobPhase::FAILED);
            job->status.store(2);
            return;
        }
        vae_swap_lock = std::unique_lock<std::mutex>(g_yue2_nar_mutex);
    }
    if (pick_changes) {
        fprintf(stderr, "[YuE2-Job] %s: applying the job's pick: lm_type=%s lm_adapter=%s\n", job->id.c_str(),
                req->lm_type_given ? (req->lm_type.empty() ? "(auto)" : req->lm_type.c_str()) : "(unchanged)",
                req->lm_adapter_given ? (req->lm_adapter.empty() ? "(none)" : yue2_adapter_key(req->lm_adapter).c_str())
                                      : "(unchanged)");
        yue2_apply_pick(req->lm_type_given, req->lm_type, req->lm_adapter_given, req->lm_adapter);
    }
    if (!evict_strict &&
        !yue2_load_parts(&g_yue2, /*want_lm=*/true, /*want_vae=*/!req->plan_only && !req->semantic_only, req->vae_variant,
                         /*want_encoder=*/false, &err)) {
        job->result_body = err.empty() ? "YuE2 load failed" : err;
        job->result_mime  = "text/plain";
        job_set_phase(*job, JobPhase::FAILED);
        job->status.store(2);
        return;
    }
    if (vae_swap_lock.owns_lock()) {
        vae_swap_lock.unlock();  // yue2_overlap_ok below may take g_yue2_nar_mutex itself
    }
    if (!yue2_ensure_tokenizer(&err)) {
        job->result_body = err;
        job->result_mime  = "text/plain";
        job_set_phase(*job, JobPhase::FAILED);
        job->status.store(2);
        return;
    }

    // #242: a GPU backend poisoned by an earlier failed compute (Metal reports
    // a command buffer error once, then refuses all work) would fail the AR
    // prefill. Probe before it. Recovery must be a full teardown, not an
    // in-place swap, since every resident buffer lives on the old backend:
    // unload all of YuE2 (refs to 0 frees the backend), then reload fresh. If
    // another model still holds a ref, the backend cannot be recreated here.
    // Lock order: g_yue2_mutex (held), then g_yue2_nar_mutex, then backend.
    if (!backend_healthy()) {
        fprintf(stderr, "[YuE2-Job] %s: GPU backend unhealthy before prefill, unloading YuE2 to recover\n",
                job->id.c_str());
        bool recovered = false;
        if (yue2_nar_lane_drain("backend recovery")) {
            std::lock_guard<std::mutex> nar_lock(g_yue2_nar_mutex);
            const BackendRecover rc = backend_teardown_recover(
                [&] { yue2_unload(&g_yue2); },
                [&] {
                    return evict_strict ||
                           yue2_load_parts(&g_yue2, /*want_lm=*/true, /*want_vae=*/!req->plan_only && !req->semantic_only,
                                           req->vae_variant, /*want_encoder=*/false, &err);
                });
            recovered = rc == BackendRecover::OK;
            if (rc == BackendRecover::OTHER_HOLDER) {
                fprintf(stderr, "[YuE2-Job] %s: %d backend ref(s) held outside YuE2, cannot recreate it\n",
                        job->id.c_str(), g_backend_refs);
                err = "GPU backend in error state, unload models to recover";
            }
        } else {
            // The drain fails only when the NAR lane is stopping: the server is
            // shutting down, the backend is not the problem.
            err = "server shutting down, job cancelled";
        }
        if (!recovered) {
            job->result_body = err.empty() ? "GPU backend in error state, unload models to recover" : err;
            job->result_mime = "text/plain";
            job_set_phase(*job, JobPhase::FAILED);
            job->status.store(2);
            return;
        }
        fprintf(stderr, "[YuE2-Job] %s: backend recreated, continuing\n", job->id.c_str());
    }

    Yue2ProgressFn progress = [job](const Yue2Progress & p) {
        job->songs_done.store(p.songs_done, std::memory_order_relaxed);
        job_set_phase(*job, yue2_job_phase_for_stage(p.stage), (int) p.step, (int) (p.total > 0 ? p.total : 0));
    };

    auto result = std::make_shared<Yue2PipelineResult>();
    auto ho     = std::make_shared<Yue2ArHandoff>();
    bool ok = yue2_pipeline_run_ar(g_yue2, g_yue2_tok, *req, progress, &job->cancel, result.get(), ho.get(), &err,
                                   evict_strict);

    if (ok && !ho->done) {
        std::string why;
        if (yue2_overlap_ok(g_yue2, *req, evict_strict, &why)) {
            // Composed. The render goes to the lane; this thread is free for
            // the next song the moment the lock drops. Phase reads "nar" from
            // here so a poller can tell the composing is over. nar_render is
            // stored first, so a poll that sees "nar" also sees "lane".
            job->nar_render.store(1);
            job_set_phase(*job, JobPhase::YUE2_NAR);
            fprintf(stderr, "[YuE2-Job] %s: composed, handing the render to the NAR lane\n", job->id.c_str());
            yue2_nar_lane_push([job, req, ho, result, progress]() {
                std::lock_guard<std::mutex> nar_lock(g_yue2_nar_mutex);
                std::string                 nerr;
                const bool nok = yue2_pipeline_run_nar(g_yue2, *req, *ho, progress, &job->cancel, result.get(), &nerr,
                                                       /*evict_strict=*/false, /*load_parts=*/false);
                yue2_job_finish(job, *req, *result, nok, nerr);
            });
            return;
        }
        fprintf(stderr, "[YuE2-Job] %s: rendering inline (%s)\n", job->id.c_str(), why.c_str());
        job->nar_render.store(2);
        ok = yue2_pipeline_run_nar(g_yue2, *req, *ho, progress, &job->cancel, result.get(), &err, evict_strict);
    }

    // Post-run residency: mirrors ACE's own EVICT_STRICT default / mm3-job.h's
    // release_if_transient posture. arbitratesResidencyInEngine=false means
    // the Node-side runner is what evicts OTHER families before a YuE2 call;
    // this only handles YuE2's own "keep models loaded" toggle.
    if (!g_keep_loaded) {
        yue2_unload(&g_yue2);
    }
    yue2_job_finish(job, *req, *result, ok, err);
}
