#pragma once
// minimax/mm3-job.h — POST /mm3/synth on the SHARED GPU worker queue.
//
// HOT-Step file (does not exist upstream). This is the SECOND hook into
// engine/tools/hot-step-server.cpp, and unlike minimax/mm3-server.h it is a
// MID-FILE include, deliberately:
//
//     hot-step-server.cpp:86    #include "minimax/mm3-server.h"   (top: routes)
//     hot-step-server.cpp:~410  #include "minimax/mm3-job.h"      (after the job system)
//                               mm3_register_job_routes(svr);     (next to mm3_register_routes)
//
// It has to come after `Job`, `job_create`, `job_set_phase`, `work_push` and
// `g_store` exist, and all of those are defined in the middle of that file.
// Both halves are checked by engine/verify-hooks.ps1.
//
// ── Why this exists ─────────────────────────────────────────────────────────
//
// POST /mm3/synth-e2e (mm3-server.h) does minutes of GPU work on an httplib
// thread, racing the ACE worker for the device. This endpoint does the same
// generation as a first-class engine job: same FIFO queue, same single worker
// thread, same GET /job?id=&result=1 retrieval, same POST /job?id=&cancel=1.
// MM3 and ACE therefore serialise on the GPU by construction, exactly as two
// ACE jobs do.
//
// ── Job-system integration points ───────────────────────────────────────────
//
//   job_create()                  allocates the Job + its id, evicts old ones
//   work_push(fn)                 hands `fn` to the ONE worker thread (FIFO)
//   job_set_phase(job, p, s, t)   phase + sub-progress, read by GET /job
//   job->cancel                   set by POST /job?id=&cancel=1
//   job->result_body/result_mime  read by GET /job?id=&result=1
//   job->status                   0 running, 1 done, 2 failed, 3 cancelled
//
// ── Phase mapping ───────────────────────────────────────────────────────────
//
// `JobPhase` is the ACE pipeline's vocabulary and lives in hot-step-server.cpp;
// adding MM3-specific members would be an edit to an upstream-derived file that
// a sync could silently revert. Instead the MM3 stages are mapped onto the
// existing phases by ROLE, so every existing poller keeps working:
//
//   VRAM arbitration + MM3 warm  -> loading_dit        (0/0)
//   AR planning stage            -> encoding_cond      (frame / max_frames)
//   condition encoder            -> encoding_cond      (window / n_windows)
//   flow DiT (Euler loop)        -> dit_inference      (k*steps + i / NW*steps)
//   vocoder                      -> vae_decode         (window / n_windows)
//   stitch + WAV encode          -> encoding_output    (0/0)
//
// The mapping is honest rather than merely convenient: the AR stage's whole
// output IS the conditioning block the condition encoder consumes, the flow
// stage IS a DiT, and the vocoder IS the latent->audio decoder. `dit_inference`
// counts across ALL windows so its step is monotonic for the whole run.
//
// Callers that want the real MM3 vocabulary poll GET /mm3/job?id=... instead,
// which reports the raw stage name plus the run's shape, timings and seed.
//
// ── Streaming (GET /mm3/stream?id=) ─────────────────────────────────────────
//
// Opt in with `"stream": true` on the request. Each 200-frame window's audio is
// final the moment it is vocoded and cropped, so it is pushed to a per-job
// queue and served as a chunked body of concatenated WAVs while the render
// continues. It is an ADDITIONAL output: the complete WAV is still built,
// encoded onto Job::result_body and fetched the usual way, so the song row,
// the library entry, mastering and stems are untouched.

#include "hot-step-fsutf8.h"  // hs_stat / HS_STAT_T
#include "mm3-ar-cache.h"
#include "mm3-dav-encode.h"
#include "mm3-hiddens-file.h"
#include "mm3-lm-merge.h"
#include "mm3-request.h"
#include "mm3-server.h"
#include "mm3-vram-fit.h"
#include "audio-resample.h"
#include "model-store.h"

#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>

// Headroom on top of the two GGUFs' tensor bytes when deciding whether ACE
// models have to go. The AR stage's KV cache is sized from the request and
// computed exactly below; this covers the ggml compute buffers of the five
// graphs (LM prefill/decode, depth, cond, DiT, vocoder), which are allocated
// lazily and not knowable before the first run.
#define MM3_VRAM_COMPUTE_HEADROOM ((size_t) 3 * 1024 * 1024 * 1024)

// ── Streaming: the per-job chunk queue ──────────────────────────────────────
//
// The GPU worker pushes finished windows in (mm3-pipeline.h MM3ChunkCb); the
// GET /mm3/stream handler, on an httplib thread, pops them out.
//
// It has its OWN mutex and that is load-bearing twice over. It must never take
// g_mm3_mutex — an in-flight generation holds that for its entire run, which is
// exactly why GET /mm3/props blocks and GET /mm3/job does not, and a stream
// that blocked on it could not deliver the audio of the very job holding it.
// And it must not share MM3JobState::mtx either, which the worker locks on
// every Euler step to publish progress.
//
// Each entry is a COMPLETE, self-contained WAV — same transport shape as
// POST /api/generate/storm/stream, so ui/src/hooks/useStreamAudio.ts's
// WAV-extraction helper reads this byte stream unmodified.
struct MM3StreamQueue {
    std::mutex              mtx;
    std::condition_variable cv;
    std::deque<std::string> chunks;
    bool                    finished  = false;  // the run ended (any outcome)
    bool                    abandoned = false;  // buffered past the cap with nobody reading
    std::string             error;              // set when the run ended badly
    int64_t                 bytes_queued = 0;   // sitting in the deque right now (under mtx)

    // ATOMIC, deliberately not guarded by `mtx`. GET /mm3/job reads these while
    // already holding MM3JobState::mtx — the lock the worker takes on every
    // Euler step to publish progress. Reaching for `mtx` from inside that would
    // nest two locks the other paths take independently, and would put the
    // generation behind an HTTP handler. Nothing here needs a consistent
    // snapshot; they are counters for a progress line.
    std::atomic<bool>    attached{ false };  // a reader currently holds the stream
    std::atomic<int64_t> bytes_total{ 0 };
    std::atomic<int64_t> n_chunks{ 0 };
    std::atomic<int>     sample_rate{ 0 };
};

// Safety valve, not a policy: the server attaches its reader immediately after
// POST /mm3/synth returns, long before the first window exists, so in practice
// nothing accumulates. This bounds the damage when nobody ever reads — a
// submitted-and-forgotten stream, or a browser tab that went away mid-render.
//
// 128 MB, chosen to clear the longest render MM3 accepts: 360 s of 16-bit
// 44.1 kHz stereo is 63.5 MB, so a user who submits and only presses Listen at
// the end still gets the whole song. Sized to the format, not to a round
// number — 32-bit float output is 4x, and that one CAN hit the cap.
#define MM3_STREAM_MAX_UNREAD_BYTES ((int64_t) 128 * 1024 * 1024)

/** Hand one finished window to whoever is reading. Never blocks the worker. */
static void mm3_stream_push(MM3StreamQueue & q, std::string wav, int sample_rate) {
    std::lock_guard<std::mutex> lock(q.mtx);
    if (q.abandoned || q.finished) {
        return;
    }
    q.sample_rate.store(sample_rate);
    if (!q.attached.load() && q.bytes_queued + (int64_t) wav.size() > MM3_STREAM_MAX_UNREAD_BYTES) {
        q.abandoned = true;
        q.chunks.clear();
        q.bytes_queued = 0;
        fprintf(stderr, "[MM3-Stream] no reader after %.0f MB buffered - dropping the stream (the render continues)\n",
                (double) q.bytes_total.load() / 1048576.0);
        q.cv.notify_all();
        return;
    }
    q.bytes_queued += (int64_t) wav.size();
    q.bytes_total.fetch_add((int64_t) wav.size());
    q.n_chunks.fetch_add(1);
    q.chunks.push_back(std::move(wav));
    q.cv.notify_all();
}

/** End the stream. MUST be called on every exit path of the worker — a reader
 *  blocked on the condition variable has no other way to learn the run is over.
 *  Queued chunks are left in place so a reader still drains what did render. */
static void mm3_stream_close(MM3StreamQueue & q, const std::string & error) {
    std::lock_guard<std::mutex> lock(q.mtx);
    if (!q.finished) {
        q.finished = true;
        q.error    = error;
    }
    q.cv.notify_all();
}

// ── Per-job MM3 state ───────────────────────────────────────────────────────

// Live stage + finished-run detail for GET /mm3/job. Kept beside the engine's
// own Job rather than inside it so hot-step-server.cpp's Job struct is
// untouched.
// One ensemble take's finished output.
//
// Take 0 ALSO goes into the upstream `Job` (result_body / result_lrc /
// result_ar_codes) so a one-take render, the shared GET /job?result=1 handler,
// and every existing caller behave exactly as they always did. Takes 1..K-1
// live only here and are fetched with GET /mm3/take?id=<job>&take=<n>.
//
// This asymmetry is deliberate: `Job` is upstream-derived and adding
// MM3-specific members to it is the kind of edit an upstream sync silently
// destroys (see the hook table in CLAUDE.md).
struct MM3TakeOutput {
    std::string wav;       // encoded audio/wav, same format as take 0
    std::string lrc;       // raw (not base64) — the /mm3/take handler encodes
    std::string ar_codes;  // same flat i32 blob shape as Job::result_ar_codes

    uint64_t seed        = 0;
    int64_t  frames      = 0;
    int64_t  n_windows   = 0;
    int64_t  n_samples   = 0;
    int      sample_rate = 0;
    double   duration_s  = 0.0;
    double   rms         = 0.0;
    double   peak        = 0.0;
    bool     eos         = false;
    bool     has_nan     = false;
    /** Natural-ending candidates: the planning round this take came from. */
    int      round       = 0;
    /** Base handoff (MM3GenRequest::eos_handoff): this capped take was cut at
     *  handoff_cue s and the base plan ended handoff_eos s later. */
    bool     rescued      = false;
    double   handoff_cue  = 0.0;
    double   handoff_eos  = 0.0;
    uint64_t handoff_seed = 0;

    /** This take's live chunk queue. One per take, because the takes render in
     *  lockstep and a reader subscribes to ONE of them — a shared queue would
     *  interleave four songs into one byte stream. */
    std::shared_ptr<MM3StreamQueue> stream;
};

struct MM3JobState {
    std::mutex  mtx;
    std::string stage = "queued";  // "queued" | "arbitrating" | "warming" | mm3_generate's stages | "encoding" | terminal
    int64_t     window    = -1;
    int64_t     n_windows = 0;
    int64_t     step      = 0;
    int64_t     n_steps   = 0;
    std::string error;

    // Echoed straight back so a caller that sent seed = -1 learns the seed it
    // actually got, and can reproduce the take.
    uint64_t seed       = 0;
    int64_t  max_frames = 0;
    int64_t  n_tokens   = 0;
    bool     instrumental = false;
    /** True when stage 1 was served from the AR cache (no LM, no AR compute). */
    bool     ar_cached  = false;
    /** True when that cache was primed from a `.mm3hiddens` file rather than by
     *  the previous render. Reported separately because the two feel identical
     *  and are not: one is a cache working, the other is a plan the user chose. */
    bool     ar_from_file = false;
    /** True when windows were dispatched WHILE the planner ran (co-resident).
     *  False on a streamed run means the audio starts after planning, which is
     *  the difference a user actually feels. */
    bool     interleaved = false;
    /** Natural-ending candidates (MM3GenRequest::require_eos): how many
     *  plans were made, how many capped and were dropped, and how many
     *  rounds it took. `n_takes` / `takes` hold the RENDERED takes only. */
    bool     require_eos     = false;
    int      eos_rounds_used = 0;
    int      takes_planned   = 0;
    int      takes_dropped   = 0;
    int      takes_capped    = 0;
    /** Of the dropped, how many ENDED but landed under MM3GenRequest::min_frames
     *  — a distinct failure from hitting the cap, and the one worth telling a
     *  user about, because it means the planner keeps ending the song early. */
    int      takes_short     = 0;
    /** Capped takes the base handoff rescued and rendered. */
    int      takes_rescued   = 0;
    /** True when NO candidate was ever accepted and the longest capped plan was
     *  rendered anyway. The job succeeded, but not as the user asked. */
    bool     eos_fallback    = false;
    /** VRAM fit (mm3-vram-fit.h): the planner's KV type and candidates per
     *  round as this job runs them, and a note when the fit changed either. */
    std::string lm_kv_type = "f16";
    int         fit_takes  = 0;
    std::string vram_note;

    bool    have_result = false;
    int64_t frames      = 0;
    int64_t n_samples   = 0;
    int     sample_rate = 0;
    double  duration_s  = 0.0;
    double  rms         = 0.0;
    double  peak        = 0.0;
    bool    eos         = false;
    bool    has_nan     = false;
    double  ar_ms = 0.0, cond_ms = 0.0, flow_ms = 0.0, voc_ms = 0.0, total_ms = 0.0;
    double  arbitrate_ms = 0.0, warm_ms = 0.0;
    size_t  evicted_bytes = 0;
    int     evicted_modules = 0;

    /** Live chunk queue, allocated only when the request asked for streaming.
     *  Null means this job produces no stream and GET /mm3/stream will say so.
     *  shared_ptr because the reader outlives nothing in particular: the job
     *  state is evicted on a 32-entry LRU while a slow client may still be
     *  draining.
     *
     *  ALIAS of takes[0].stream — kept so every existing reader of `st->stream`
     *  keeps working without knowing takes exist. */
    std::shared_ptr<MM3StreamQueue> stream;

    /** How many songs this job renders (1 = an ordinary render). Resolved after
     *  clamping, so it is what the engine actually produced, not what was asked
     *  for. */
    int                        n_takes = 1;
    /** Sized to n_takes the moment the job starts, so GET /mm3/stream can find
     *  take t's queue before the render has produced anything for it. */
    std::vector<MM3TakeOutput> takes;
};

static std::mutex                                                   g_mm3_jobs_mtx;
static std::map<std::string, std::shared_ptr<MM3JobState>>          g_mm3_jobs;
static std::deque<std::string>                                      g_mm3_job_order;

// hot-step-server.cpp keeps at most MAX_JOBS = 32 jobs; mirror that so this
// side table cannot outgrow it.
static void mm3_job_state_put(const std::string & id, std::shared_ptr<MM3JobState> st) {
    std::lock_guard<std::mutex> lock(g_mm3_jobs_mtx);
    g_mm3_jobs[id] = std::move(st);
    g_mm3_job_order.push_back(id);
    while (g_mm3_job_order.size() > 32) {
        g_mm3_jobs.erase(g_mm3_job_order.front());
        g_mm3_job_order.pop_front();
    }
}

static std::shared_ptr<MM3JobState> mm3_job_state_get(const std::string & id) {
    std::lock_guard<std::mutex> lock(g_mm3_jobs_mtx);
    auto                        it = g_mm3_jobs.find(id);
    return it != g_mm3_jobs.end() ? it->second : nullptr;
}

// ── VRAM arbitration ────────────────────────────────────────────────────────

// Exact KV-cache cost per row: K and V [key_length, n_ctx, head_count_kv]
// F16 tensors per block, multiplied by cfg_rows * n_takes for this run.
// n_ctx is bucketed the same way mm3_lm_prepare() buckets it.
// `kv_q8`: a Q8_0 cache (mm3_lm_kv_type) is 34 bytes per 32 values against f16's 64.
static size_t mm3_kv_bytes_estimate(const MM3Model & m, int64_t n_ctx_needed, int rows, bool kv_q8 = false) {
    const MM3LmConfig & c = m.lm_cfg;
    const int64_t       b = MM3_LM_KV_BUCKET;
    const int64_t       n = ((n_ctx_needed + b - 1) / b) * b;
    return (size_t) c.block_count * (size_t) c.key_length * (size_t) c.head_count_kv * 2 /*K+V*/ * 2 /*f16*/ *
           (size_t) n * (size_t) rows / (kv_q8 ? 64 : 2) * (kv_q8 ? 34 : 2);
}

// Weights + KV + compute headroom. Distinct files only — in bundle mode the
// four role files alias one GGUF and must not be counted four times.
//
// `stage2_only` is the AR-cache-hit shape: the LM is never loaded and there is
// no KV cache, so asking for the full figure would evict the ACE side for
// VRAM this run will not touch.
static size_t mm3_vram_need(const MM3Model & m, int64_t n_ctx_needed, int rows, bool stage2_only = false,
                            bool kv_q8 = false) {
    uint64_t weights = mm3_total_tensor_bytes(m);
    // TensorRT uses BF16 weights plus its execution context; reserve additional
    // workspace before deciding whether planner/render streaming can co-reside.
    if (m.dit_backend == "tensorrt") weights += 1024ULL * 1024 * 1024;
    if (stage2_only) {
        weights -= m.lm_file.found ? m.lm_file.tensor_bytes : 0;  // the LM is never a role file
        return (size_t) weights + MM3_VRAM_COMPUTE_HEADROOM;
    }
    return (size_t) weights + mm3_kv_bytes_estimate(m, n_ctx_needed, rows, kv_q8) + MM3_VRAM_COMPUTE_HEADROOM;
}

// If MM3 will not fit alongside whatever the ACE pipeline has resident, evict
// the ACE side.
//
// MECHANISM: store_evict_all(g_store, &still) — the ModelStore's own
// force-eviction pass (engine/src/model-store.h:174-179). It drops EVERY
// unreferenced GPU module (LM, DiT, VAE-Enc/Dec, text encoder, ...) regardless
// of the eviction policy, so it works even under --keep-loaded / EVICT_NEVER,
// which is exactly the case that would otherwise OOM. It refuses to touch
// modules with refcount > 0, and reports how many stayed.
//
// This runs ON the GPU worker thread, so by construction no ACE job is
// mid-flight and no module should be referenced: `still > 0` means something
// leaked a handle and is worth a loud line in the log.
//
// Without a CUDA or ROCm GPU free VRAM is not measured; there the eviction is
// unconditional whenever ACE modules are resident and MM3 is cold, which is
// the conservative choice.
static void mm3_arbitrate_vram(const MM3Model & m, int64_t n_ctx_needed, int rows, MM3JobState * st,
                               bool stage2_only = false, bool kv_q8 = false) {
    if (m.loaded) {
        return;  // already resident: whatever fit before still fits
    }
    const size_t need = mm3_vram_need(m, n_ctx_needed, rows, stage2_only, kv_q8);

    size_t free_b = 0, total_b = 0;
    const bool have_cuda = backend_gpu_memory(&free_b, &total_b);

    const size_t ace_bytes = g_store ? store_vram_bytes(g_store) : 0;
    const int    ace_mods  = g_store ? store_gpu_module_count(g_store) : 0;

    if (ace_mods == 0) {
        fprintf(stderr, "[MM3-Job] VRAM: need %.2f GB, ACE store empty, free %.2f GB - no arbitration\n",
                (double) need / 1073741824.0, (double) free_b / 1073741824.0);
        return;
    }
    if (have_cuda && free_b >= need) {
        fprintf(stderr, "[MM3-Job] VRAM: need %.2f GB, free %.2f GB with %d ACE module(s) resident - they can stay\n",
                (double) need / 1073741824.0, (double) free_b / 1073741824.0, ace_mods);
        return;
    }

    fprintf(stderr,
            "[MM3-Job] VRAM: need %.2f GB, free %.2f GB, %d ACE module(s) holding %.2f GB - evicting the ACE side\n",
            (double) need / 1073741824.0, (double) free_b / 1073741824.0, ace_mods, (double) ace_bytes / 1073741824.0);

    int       still = 0;
    const int freed = store_evict_all(g_store, &still);
    if (still > 0) {
        fprintf(stderr, "[MM3-Job] VRAM: %d ACE module(s) still referenced after eviction - MM3 may not fit\n", still);
    }
    if (st) {
        std::lock_guard<std::mutex> lock(st->mtx);
        st->evicted_modules = freed;
        st->evicted_bytes   = ace_bytes - store_vram_bytes(g_store);
    }

    if (backend_gpu_memory(&free_b, &total_b)) {
        fprintf(stderr, "[MM3-Job] VRAM: freed %d module(s), free now %.2f GB of %.2f GB\n", freed,
                (double) free_b / 1073741824.0, (double) total_b / 1073741824.0);
    }
}

// ── AR cache key ────────────────────────────────────────────────────────────
//
// The slot itself lives in mm3-ar-cache.h (it has to be visible to
// mm3-server.h's unload/select-model handlers too). What lives here is the
// KEY, because building it needs the parsed request.
//
// THE KEY IS THE WHOLE CORRECTNESS ARGUMENT. Anything that changes the emitted
// hiddens must appear in it, or the feature becomes "my knob does nothing" —
// the exact failure the ACE-side lmCache learned the hard way (a repetition
// penalty missing from computeLmCacheKey looked like a dead slider). Stored as
// a plain string and compared exactly: no hashing, no collisions.

/** Every input that can change the frame-hidden block, in one exact string.
 *
 *  Deliberately NOT in here, because stage 2 consumes them and re-runs anyway:
 *  steps, cfg_flow, flow_uncond_interval, the solver/scheduler/guidance plugin
 *  selection and their params, flow_shift, forced_noise, wav_bits, and the
 *  cond/dit/voc model choices. Those are precisely the knobs this cache exists to let you tweak. */
// The half of the key that decides whether a hidden block MEANS anything under
// the model that is loaded right now, split out from the half that decides what
// the plan is. Nothing in here is a knob the AR cache exists to let you tweak —
// change any of it and the block is not merely stale, it is numerically
// unrelated to what this binary would produce.
//
// Only the on-disk replay (mm3-hiddens-file.h) needs the two halves apart: the
// in-memory slot cannot outlive the process, so a model swap already drops it.
// A file can, and a mismatched file has exactly the right SHAPE, which is the
// one thing a naive reader would have checked.
static void mm3_ar_key_add_models(std::string & k, const MM3Model & m, const MM3SynthRequest & req,
                                   const std::string & merge_backend) {
    auto add_s = [&](const char * n, const std::string & v) { k += n; k += '='; k += v; k += '\n'; };
    auto add_i = [&](const char * n, long long v) { k += n; k += '='; k += std::to_string(v); k += '\n'; };
    auto add_u = [&](const char * n, unsigned long long v) { k += n; k += '='; k += std::to_string(v); k += '\n'; };
    auto add_f = [&](const char * n, double v) {
        char b[64];
        snprintf(b, sizeof(b), "%.9g", v);
        k += n; k += '='; k += b; k += '\n';
    };

    // LM adapter: identity (path + mtime, so a retrained checkpoint under the
    // same name misses), how it is applied, and every dial.
    if (!req.lm_adapter.empty()) {
        // hs_stat, not stat — see mm3-adapter.h: MSVC's narrow stat reports any
        // file >= 2 GiB as missing, which here would silently pin ad_mtime at
        // -1 and make every large adapter share one cache key.
        HS_STAT_T  sb {};
        const bool ok = hs_stat(req.lm_adapter, &sb) == 0;
        add_s("ad", req.lm_adapter);
        add_i("ad_mtime", ok ? (long long) sb.st_mtime : -1);
        add_s("ad_mode", req.lm_adapter_mode);
        // GPU requantization changes rounding. A saved hidden block or a
        // resident merge must not cross that numerical policy boundary.
        const bool device_merge = req.lm_adapter_mode == "merge" && mm3_lm_merge_device_enabled(req.lm_adapter_merge_gpu);
        add_i("ad_device", device_merge ? 1 : 0);
        // The policy is a preference: CPU-only and unsupported GPU paths can
        // fall back to host rounding. Never replay their saved plans across
        // a backend/device change under the same GPU-preferred flag.
        if (device_merge) {
            add_s("ad_merge_backend", merge_backend);
        }
        add_i("ad_soft_off", req.lm_soft_off ? 1 : 0);  // a token-off plan is not a token-on plan
        const MM3LmAdapterScales & s = req.lm_adapter_scales;
        add_f("ad_g", s.global); add_f("ad_a", s.attn);  add_f("ad_m", s.mlp);
        add_f("ad_e", s.early);  add_f("ad_i", s.mid);   add_f("ad_l", s.late);
        // Only when on, so every key from before the schedule existed still hits.
        const MM3LmAdapterSchedule & f = req.lm_adapter_sched;
        if (f.active()) {
            add_f("fd_in", f.in_sec);  add_f("fd_out", f.out_sec); add_f("fd_len", f.out_len_sec);
            add_f("fd_fl", f.floor);   add_f("fd_st", f.step_sec);
            // A merged fade (correction ops) renders differently from a runtime one,
            // and an older merge-mode key with fade fields holds a full-strength render.
            if (req.lm_adapter_mode == "merge") {
                add_i("fd_merged", 1);
            }
        }
        if (req.lm_adapter_plan < 1.0f) {
            add_f("ad_p", req.lm_adapter_plan);
        }
    }

    // The two models that produce the block. Quant flips borderline codes, so
    // a role swap must miss — path alone is not enough when a file is replaced
    // in place, hence the byte counts too.
    add_s("lm", m.lm_file.path);
    add_u("lm_b", (unsigned long long) m.lm_file.tensor_bytes);
    add_u("lm_t", m.lm_file.file_type);
    add_s("dp", m.role_file[MM3_R_DEPTH].path);
    add_u("dp_b", (unsigned long long) m.role_file[MM3_R_DEPTH].tensor_bytes);
    add_u("dp_t", m.role_file[MM3_R_DEPTH].file_type);
    // The block's own geometry, so a config change that kept the same files
    // still refuses rather than reading a differently-shaped file as valid.
    add_i("cb", (long long) m.lm_cfg.num_codebooks);
    add_i("emb", (long long) m.lm_cfg.embedding_length);
    // A Q8_0 KV cache rounds every attention read: a different plan. Only when
    // on, so every f16 key from before it existed still hits.
    if (mm3_lm_kv_type(req.lm_kv_q8) != GGML_TYPE_F16) {
        add_i("kv_q8", 1);
    }
}

/** The model half alone — what a `.mm3hiddens` file must match to be usable. */
static std::string mm3_ar_model_key(const MM3Model & m, const MM3SynthRequest & req,
                                    const std::string & merge_backend) {
    std::string k = "v=1\n";
    mm3_ar_key_add_models(k, m, req, merge_backend);
    return k;
}

static std::string mm3_ar_cache_key(const MM3Model & m, const MM3SynthRequest & req,
                                    const std::string & merge_backend) {
    std::string k;
    k.reserve(req.prompt.size() + 1024);

    auto add_s = [&](const char * n, const std::string & v) { k += n; k += '='; k += v; k += '\n'; };
    auto add_i = [&](const char * n, long long v) { k += n; k += '='; k += std::to_string(v); k += '\n'; };
    auto add_u = [&](const char * n, unsigned long long v) { k += n; k += '='; k += std::to_string(v); k += '\n'; };
    // FNV-1a over a code array — the plank blobs are the one input too big to
    // inline, and a digest of them is enough to tell two planks apart.
    auto add_codes = [&](const char * n, const std::vector<int32_t> & v) {
        uint64_t h = 1469598103934665603ULL;
        for (const int32_t x : v) {
            const uint32_t u = (uint32_t) x;
            for (int b = 0; b < 4; b++) {
                h = (h ^ (uint64_t) ((u >> (b * 8)) & 0xFF)) * 1099511628211ULL;
            }
        }
        k += n; k += '='; k += std::to_string(v.size()); k += ':'; k += std::to_string(h); k += '\n';
    };

    // Bump when the AR path itself changes shape (new sampler behaviour, a
    // different hidden layout) so stale slots from an older binary can't hit.
    // v=2: the model/adapter fields moved to mm3_ar_key_add_models() and now
    // trail the forced codes rather than preceding them.
    add_i("v", 2);

    // The prompt carries caption + lyrics + the instrumental substitution, and
    // the tokenizer is a pure function of it plus the LM GGUF (below).
    add_s("prompt", req.prompt);
    add_i("max_frames", req.max_frames);
    add_u("ar_seed", req.gen.ar_seed_set ? req.gen.ar_seed : req.gen.seed);
    // The alignment heads run a manual-attention path on 3 of 36 layers, so
    // asking for LRC can move the emitted codes — and the LRC text itself is
    // cached alongside, so a hit must not be able to hand back a missing one.
    add_i("lrc", (req.want_lrc && !req.instrumental) ? 1 : 0);
    add_i("require_eos", req.gen.require_eos ? 1 : 0);
    add_i("eos_rounds", req.gen.require_eos ? req.gen.eos_rounds : 0);
    add_i("first_eos", req.gen.stop_after_first_eos ? 1 : 0);
    if (req.gen.eos_handoff && req.gen.require_eos && !req.lm_adapter.empty()) {
        add_i("handoff", 1);  // decides which plan a capped round keeps; absent when off, so old keys stand
    }
    // A length floor decides which round's plan is kept, so two requests that
    // differ only here can end on different codes — a shared slot would hand
    // one of them the other's answer.
    add_i("min_frames", req.gen.min_frames > 0 ? req.gen.min_frames : 0);
    // The semantic sampler knobs pick every draw. Same test as
    // MM3SamplerKnobs::any_active(), so keys at reference sampling stand; the
    // rep window/mode/DRY dials only act when the penalty is on.
    {
        const MM3GenRequest & g   = req.gen;
        const bool            rep = g.lm_rep_penalty > 1.0f;
        if (g.lm_temperature != 1.0f || g.lm_top_k > 0 || (g.lm_top_p > 0.0f && g.lm_top_p < 1.0f) || rep) {
            add_s("smp", std::to_string(g.lm_temperature) + "," + std::to_string(g.lm_top_k) + "," +
                             std::to_string(g.lm_top_p));
        }
        if (rep) {
            add_s("rep", std::to_string(g.lm_rep_penalty) + "," + std::to_string(g.lm_rep_window) + "," +
                             g.lm_rep_mode + "," + std::to_string(g.lm_dry_base) + "," +
                             std::to_string(g.lm_dry_min_len));
        }
    }

    // Plank replay pins the codes, which pins the hiddens with them.
    if (!req.forced_semantic.empty()) {
        add_codes("fs", req.forced_semantic);
        add_codes("fa", req.forced_acoustic);
        // Soft forcing samples around the plank. Only written when set, so
        // hard-pin keys stay what they were.
        if (req.gen.lm_force_bias >= 0.0f) {
            add_s("fb", std::to_string(req.gen.lm_force_bias));
        }
        if (req.forced_continue) {
            add_s("fc", "1");
        }
    }
    // The source guide steers every draw. Only written when set.
    if (req.gen.lm_guide.T > 0) {
        add_codes("gi", req.gen.lm_guide.ids);
        add_s("gp", std::to_string(req.gen.lm_guide_p.scale) + "," + std::to_string(req.gen.lm_guide_p.k) + "," +
                        std::to_string(req.gen.lm_guide_p.outside));
        if (req.gen.lm_depth_greedy || req.gen.lm_state_fix) {
            add_s("gx", std::to_string(req.gen.lm_depth_greedy ? 1 : 0) + "," + std::to_string(req.gen.lm_state_fix));
        }
        if (req.gen.lm_guide_product >= 0.0f) {
            add_s("gm", std::to_string(req.gen.lm_guide_product));
        }
        std::vector<int32_t> gate_bits(req.gen.lm_guide_gate.size());
        if (!gate_bits.empty()) {
            memcpy(gate_bits.data(), req.gen.lm_guide_gate.data(), gate_bits.size() * sizeof(float));
        }
        add_codes("gg", gate_bits);
    }
    // The blend is applied to the hiddens the cache stores. Path and size name
    // the block; a re-encode writes a new file name.
    if (!req.gen.lm_blend_file.empty()) {
        long long sz = -1;
        if (FILE * f = hs_fopen(req.gen.lm_blend_file, "rb")) {
            MM3_FSEEK(f, 0, SEEK_END);
            sz = (long long) MM3_FTELL(f);
            fclose(f);
        }
        add_s("bl", req.gen.lm_blend_file + "," + std::to_string(sz) + "," + std::to_string(req.gen.lm_blend_amount));
    }

    // The models and the adapter — the half a saved file is checked against.
    mm3_ar_key_add_models(k, m, req, merge_backend);
    return k;
}

// Base64 for the x-lrc-text response header. Same encoding the ACE /synth path
// uses (hot-step-server.cpp) — an LRC body is UTF-8 with newlines, neither of
// which survives a raw HTTP header.
static std::string mm3_b64_encode(const std::string & in) {
    static const char T[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string       out;
    out.reserve((in.size() + 2) / 3 * 4);
    for (size_t i = 0; i < in.size(); i += 3) {
        uint32_t v = (uint32_t) (uint8_t) in[i] << 16;
        if (i + 1 < in.size()) v |= (uint32_t) (uint8_t) in[i + 1] << 8;
        if (i + 2 < in.size()) v |= (uint32_t) (uint8_t) in[i + 2];
        out += T[(v >> 18) & 0x3F];
        out += T[(v >> 12) & 0x3F];
        out += (i + 1 < in.size()) ? T[(v >> 6) & 0x3F] : '=';
        out += (i + 2 < in.size()) ? T[v & 0x3F] : '=';
    }
    return out;
}

// ── The worker ──────────────────────────────────────────────────────────────

// Route B: the source through the DAV encoder, the refiner's encode phase
// (mm3-refiner.h step 1) with its loader: 44.1 kHz stereo, zero-padded to the
// 512-sample hop, then [128, L] latents at 86.1328125 Hz into gen.a2a_src.
// Runs once at job start; the handle is released before the MM3 stack loads,
// and arbitration evicts the module if keep-loaded parked it.
static bool mm3_a2a_encode(MM3SynthRequest * req, std::string * err) {
    std::string path;
    for (const std::string & d : g_mm3.search_dirs) {
        const std::string p = d + MM3_SEP "mm3-enc-f16.gguf";
        HS_STAT_T         sb{};
        if (hs_stat(p, &sb) == 0) {
            path = p;
            break;
        }
    }
    if (path.empty()) {
        *err = "a2a needs the DAV encoder mm3-enc-f16.gguf in " + g_mm3.models_dir + MM3_SEP "mm3";
        return false;
    }
    const int64_t      hop = 512;
    std::vector<float> wav;
    int64_t            n = req->a2a_n;
    if (req->a2a_rate == 44100) {
        wav.swap(req->a2a_audio);
    } else {
        int     n_rs = 0;
        float * rs   = audio_resample(req->a2a_audio.data(), (int) n, req->a2a_rate, 44100, 2, &n_rs);
        if (!rs) {
            *err = "a2a: resample to 44.1 kHz failed";
            return false;
        }
        wav.assign(rs, rs + 2 * (int64_t) n_rs);
        free(rs);
        n = n_rs;
    }
    req->a2a_audio = std::vector<float>();
    const int64_t padded = (n + hop - 1) / hop * hop;
    std::vector<float> pad((size_t) (2 * padded), 0.0f);
    for (int ch = 0; ch < 2; ch++) {
        memcpy(pad.data() + ch * padded, wav.data() + ch * n, (size_t) n * sizeof(float));
    }
    ModelKey k{};
    k.kind          = MODEL_MM3_ENC;
    k.path          = path;
    k.adapter_scale = 1.0f;
    MM3Enc * enc = store_require_mm3_enc(g_store, k);
    if (!enc) {
        *err = "a2a DAV encoder: " + store_mm3_last_error();
        return false;
    }
    ModelHandle   h(g_store, enc);
    const float * ch[2] = { pad.data(), pad.data() + padded };
    return mm3_enc_encode(enc, ch, padded, &req->gen.a2a_src, &req->gen.a2a_cols, err);
}

// ── Stage-1 VRAM fit inputs ─────────────────────────────────────────────────
//
// What mm3_vram_admit sees for a request now. mm3_synth_worker gates on it and
// POST /mm3/preflight answers from it, so the dry run cannot drift from the
// gate. Caller holds g_mm3_mutex.

// n_ctx the AR stage will want: prompt + every frame it may emit, plus the
// slack mm3_lm_prepare() adds for the feedback position.
static int64_t mm3_n_ctx_needed(const MM3SynthRequest & req) {
    return req.n_tokens + req.max_frames + 8;
}

// The plan dial doubles the LM rows (base pairs). Counted whenever it could
// apply; the AR loop may still stand it down (soft prompt), which only
// over-reserves.
static bool mm3_plan_rows(const MM3SynthRequest & req) {
    return req.lm_adapter_plan < 1.0f && !req.lm_adapter.empty() && req.lm_adapter_mode != "merge";
}

// The AR slot holds a complete plan under `key`.
static bool mm3_ar_slot_holds(const std::string & key) {
    return !g_mm3_ar_cache.key.empty() && g_mm3_ar_cache.key == key && g_mm3_ar_cache.frames > 0 &&
           (int64_t) g_mm3_ar_cache.hiddens.size() ==
               g_mm3_ar_cache.frames * (int64_t) g_mm3.lm_cfg.num_codebooks * (int64_t) g_mm3.lm_cfg.embedding_length;
}

struct MM3FitInputs {
    bool   q8_in = false, one_song = false, can_q8 = false, measured = false;
    int    rows_take = 0;
    size_t kv_row = 0, weights = 0, resident = 0, ace = 0, free_b = 0, budget = 0;
    double env_gb = 0.0;
};

// The budget is what stage 1 can have: free VRAM, plus the ACE modules
// arbitration would evict, plus the MM3 parts and KV cache this run reuses.
// Stage 1 holds the LM and the depth decoder when staged, everything under
// keep-loaded. No measurement (Metal, Vulkan, CPU) means no gate unless
// MM3_VRAM_BUDGET_GB stands in for the whole budget. `dit_backend`: the
// renderer the job runs on.
static MM3FitInputs mm3_fit_inputs(const MM3SynthRequest & req, const std::string & dit_backend) {
    MM3FitInputs in;
    in.q8_in     = mm3_lm_kv_type(req.lm_kv_q8) == GGML_TYPE_Q8_0;
    in.can_q8    = mm3_lm_kv_type(true) == GGML_TYPE_Q8_0;
    in.one_song  = req.gen.require_eos && req.gen.stop_after_first_eos;
    in.rows_take = mm3_cfg_rows(g_mm3.lm_cfg) * (mm3_plan_rows(req) ? 2 : 1);
    in.kv_row    = mm3_kv_bytes_estimate(g_mm3, mm3_n_ctx_needed(req), 1);
    in.weights   = g_keep_loaded
        ? (size_t) mm3_total_tensor_bytes(g_mm3) + (dit_backend == "tensorrt" ? (size_t) 1 << 30 : 0)
        : (size_t) (g_mm3.lm_file.tensor_bytes + g_mm3.role_file[MM3_R_DEPTH].tensor_bytes);
    in.resident = (g_keep_loaded ? mm3_vram_bytes(g_mm3) : g_mm3.vram_lm + g_mm3.vram_depth) + g_mm3_lm.kv_bytes;
    in.ace      = !g_mm3.loaded && g_store ? store_vram_bytes(g_store) : 0;

    const char * env_b = std::getenv("MM3_VRAM_BUDGET_GB");
    in.env_gb          = env_b && env_b[0] ? atof(env_b) : 0.0;
    size_t total_b     = 0;
    in.measured        = in.env_gb > 0.0 || backend_gpu_memory(&in.free_b, &total_b);
    in.budget          = in.env_gb > 0.0 ? (size_t) (in.env_gb * 1073741824.0) : in.free_b + in.ace + in.resident;
    return in;
}

// ── Per-take diagnostics (T10) ─────────────────────────────────────────────
//
// One structured line per rendered take, after planning has settled and the
// candidate list is compacted. It records why the take stopped (EOS, the frame
// cap, or a batch stop), where the cap landed, the adapter and its dials, and
// a cheap drift proxy computed from the semantic code stream: per 25 s block,
// the number of distinct semantic codes and the top code's share in the last
// block, plus the longest run of an identical code. A plan that leaves its
// prompt (looped or collapsed under an adapter) shows a falling distinct count
// and a rising top share near the cap. This is a code-stream proxy, not an
// audio tempo/key measurement.
static void mm3_log_take_diag(const std::string & jid, int t, int K, const MM3GenResult & r,
                              const MM3SynthRequest & req) {
    const int64_t cap    = req.max_frames;
    const int64_t frames = r.ar.n_frames > 0 ? r.ar.n_frames : r.frames;
    const bool    ended  = r.ar.eos_hit;
    const bool    capped = !ended && cap > 0 && frames >= cap;
    const uint64_t base_seed = req.gen.ar_seed_set ? req.gen.ar_seed : req.gen.seed;
    const uint64_t seed  = r.ar.seed ? r.ar.seed : base_seed + (uint64_t) t;
    std::string blocks;
    double      last_top_share = 0.0;
    const size_t n = r.ar.semantic_all.size();
    int          max_run       = n > 0 ? 1 : 0;
    for (size_t off = 0; off < n; off += 625) {  // 625 frames = 25 s at 25 fps
        const size_t           end = std::min(n, off + 625);
        std::map<int32_t, int> freq;
        for (size_t i = off; i < end; i++) {
            freq[r.ar.semantic_all[i]]++;
        }
        int top = 0;
        for (const auto & kv : freq) {
            top = std::max(top, kv.second);
        }
        blocks += (blocks.empty() ? "" : ",") + std::to_string(freq.size());
        last_top_share = end > off ? (double) top / (double) (end - off) : 0.0;
    }
    for (size_t i = 1, run = 1; i < n; i++) {
        run = r.ar.semantic_all[i] == r.ar.semantic_all[i - 1] ? run + 1 : 1;
        max_run = std::max(max_run, (int) run);
    }
    std::string extra;
    if (r.rescued) {
        char buf[128];
        snprintf(buf, sizeof(buf), " cue=%.1fs handoff_eos=%.1fs", r.handoff_cue, r.handoff_eos);
        extra = buf;
    }
    const MM3LmAdapterScales & sc = req.lm_adapter_scales;
    fprintf(stderr,
            "[MM3-Diag] %s: take %d/%d seed %llu round %d frames %lld cap %lld (%.1fs) %s rescued=%d%s "
            "adapter=%s mode=%s scale=%.2f/%.2f/%.2f plan=%.2f drift: distinct_25s=[%s] top_share_last=%.3f "
            "max_run=%d\n",
            jid.c_str(), t + 1, K, (unsigned long long) seed, r.round, (long long) frames, (long long) cap,
            (double) cap / 25.0, capped ? "capped_at_frame_cap" : (ended ? "ended_eos" : "stopped_early"),
            r.rescued ? 1 : 0, extra.c_str(), req.lm_adapter.empty() ? "base" : req.lm_adapter.c_str(),
            req.lm_adapter.empty() ? "-" : req.lm_adapter_mode.c_str(), (double) sc.global, (double) sc.attn,
            (double) sc.mlp, (double) req.lm_adapter_plan, blocks.empty() ? "-" : blocks.c_str(),
            last_top_share, max_run);
}

static void mm3_synth_worker(std::shared_ptr<Job> job, std::shared_ptr<MM3JobState> st, MM3SynthRequest req) {
    auto set_stage = [&](const char * stage, int64_t window, int64_t n_windows, int64_t step, int64_t n_steps) {
        std::lock_guard<std::mutex> lock(st->mtx);
        st->stage     = stage;
        st->window    = window;
        st->n_windows = n_windows;
        st->step      = step;
        st->n_steps   = n_steps;
    };
    // ── Streaming: close the queue however this function exits ─────────────
    // Every `return` below — early cancel, load failure, adapter failure,
    // generation failure, success — has to release a reader parked on the
    // condition variable. A destructor is the only spelling that cannot be
    // forgotten when a new failure path is added later.
    //
    // EVERY take's queue, not just take 0's. An ensemble render has K readers
    // parked on K condition variables, and closing one leaves the others
    // waiting on a producer that has already exited — the reader does not see
    // an error, it sees nothing at all, until its own client gives up minutes
    // later. Observed as "terminated" on takes 1 and 2 while take 0 ended
    // cleanly, which is exactly the shape of a per-take resource being handled
    // in the singular.
    struct StreamCloser {
        std::vector<std::shared_ptr<MM3StreamQueue>> qs;
        std::string                                  why = "the run ended before it finished";
        ~StreamCloser() {
            for (auto & q : qs) {
                if (q) {
                    mm3_stream_close(*q, why);
                }
            }
        }
    } stream_closer;
    for (const MM3TakeOutput & t : st->takes) {
        stream_closer.qs.push_back(t.stream);
    }

    // Post-run residency, mirroring the ACE side's EVICT_STRICT default.
    //
    // MM3 keeps its weights in its own buffers rather than in the ModelStore, so
    // the store's eviction policy never reaches them — without this an MM3 job
    // left ~12-23 GB resident for the rest of the process even with "keep models
    // loaded" switched OFF, which is exactly what that setting exists to avoid.
    // `g_keep_loaded` is the same flag ACE's store is built from (and that the
    // audition flow latches), so the two backends now agree on the policy.
    //
    // Guarded by `holds_mm3_lock`: the early-cancel path below runs BEFORE the
    // worker takes g_mm3_mutex, and touching g_mm3 unlocked would race the
    // bring-up endpoints. Nothing of ours is resident that early anyway.
    // Graph state points into the model's buffers and holds backend references,
    // so it goes first — same order as POST /mm3/unload.
    bool holds_mm3_lock       = false;
    auto release_if_transient = [&]() {
        // Tested on resident BYTES, not on `loaded`: after a staged run the LM
        // has already been dropped, so `loaded` is false while the depth and
        // flow buffers are still holding gigabytes. Keying off the flag would
        // silently skip exactly the case this exists for.
        if (!holds_mm3_lock || g_keep_loaded || mm3_vram_bytes(g_mm3) == 0) {
            return;
        }
        const size_t freed = mm3_vram_bytes(g_mm3) + g_mm3_lm.kv_bytes;
        mm3_lm_adapter_drop();  // borrowed pointer cleared while the graph still exists
        mm3_vocoder_free(&g_mm3_voc);
        mm3_dit_free(&g_mm3_dit);
        mm3_depth_free(&g_mm3_depth);
        mm3_cond_free(&g_mm3_cond);
        mm3_lm_free(&g_mm3_lm);
        mm3_unload(&g_mm3);
        fprintf(stderr, "[MM3-Job] %s: released %.2f GB (keep-loaded off)\n", job->id.c_str(),
                (double) freed / 1073741824.0);
    };

    auto fail = [&](int status, const char * stage, const std::string & msg) {
        {
            std::lock_guard<std::mutex> lock(st->mtx);
            st->stage = stage;
            st->error = msg;
        }
        stream_closer.why = msg;  // a reader learns WHY the audio stopped
        job_set_phase(*job, status == 3 ? JobPhase::CANCELLED : JobPhase::FAILED);
        job->status.store(status);
        // A failed or cancelled run must not leave the weights parked either —
        // a cancel is the most likely moment for a user to be reclaiming VRAM.
        release_if_transient();
    };

    // MM3 Plank replay: an identical semantic bed to A/B the flow stage
    // against. A full plank (both streams, hard pin) replays in one
    // teacher-forced pass; semantic-only or soft forcing still runs every frame.
    if (!req.forced_semantic.empty()) {
        fprintf(stderr, "[MM3-Job] %s: AR replay — %zu forced iterations (%s)%s\n", job->id.c_str(),
                req.forced_semantic.size(),
                req.forced_acoustic.empty() ? "semantic only; the frame loop runs" : "codes pinned",
                req.forced_continue ? ", then the LM continues to EOS" : "");
    }

    if (job->cancel.load()) {
        fail(3, "cancelled", "cancelled before it started");
        return;
    }

    // Route B: encode the source once, before anything MM3 loads.
    if (!req.a2a_audio.empty()) {
        set_stage("a2a encode", -1, 0, 0, 0);
        const auto t_enc = std::chrono::steady_clock::now();
        std::string aerr;
        if (!mm3_a2a_encode(&req, &aerr)) {
            fprintf(stderr, "[MM3-Job] %s: %s\n", job->id.c_str(), aerr.c_str());
            fail(2, "failed", aerr);
            return;
        }
        fprintf(stderr, "[MM3-Job] %s: a2a source encoded - %lld latent columns (%.1f s) in %.0f ms\n", job->id.c_str(),
                (long long) req.gen.a2a_cols, (double) req.gen.a2a_cols * 512.0 / 44100.0,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enc).count());
    }

    // Serialise against the bring-up /mm3/* endpoints, which still run on
    // httplib threads. Two MM3 jobs can never contend here — they are both on
    // the one worker thread.
    std::lock_guard<std::mutex> mm3_lock(g_mm3_mutex);
    holds_mm3_lock = true;

    // FP8 vs BF16 TensorRT engine: a different base engine and refit cache, so
    // a change drops a kept-loaded runtime. The host plan slot keys on the
    // refit-cache file, which already hashes the precision and calibration.
    const bool want_fp8 = req.dit_backend == "tensorrt" && req.dit_precision == "fp8";
    if (g_mm3.dit_fp8 != want_fp8 || g_mm3.dit_fp8_calib != req.dit_fp8_calib) {
        g_mm3.dit_runtime.reset();
        g_mm3.dit_fp8       = want_fp8;
        g_mm3.dit_fp8_calib = req.dit_fp8_calib;
    }
    if (req.dit_backend == "tensorrt") {
        std::string reason;
        // Any DiT quant works: the loader dequantizes to BF16 for the refit.
        if (!mm3_trt_available(g_mm3, &reason)) { fail(2, "failed", reason); return; }
    }
    if (g_mm3.dit_backend != req.dit_backend) {
        mm3_vocoder_free(&g_mm3_voc);
        mm3_cond_free(&g_mm3_cond);
        mm3_dit_free(&g_mm3_dit);
        mm3_free_rest(&g_mm3);
        if (req.dit_backend != "tensorrt") {
            mm3_trt_plan_drop("renderer switched to GGML");
        }
        g_mm3.dit_backend = req.dit_backend;
    }
    g_mm3.depth_fused = req.depth_fused;
    fprintf(stderr, "[MM3-Job] %s: renderer=%s%s, depth=%s\n", job->id.c_str(), g_mm3.dit_backend.c_str(),
            g_mm3.dit_backend == "tensorrt" && mm3_trt_fp8(g_mm3) ? " fp8" : "",
            req.depth_fused ? "fused" : "stepped");

    // ── AR cache lookup ─────────────────────────────────────────────────────
    //
    // Decided BEFORE arbitration and loading, because a hit changes both: no
    // LM weights, no KV cache, and the flow stack comes in up front instead of
    // through the mid-run handover.
    const std::string merge_backend = !req.lm_adapter.empty() && req.lm_adapter_mode == "merge" &&
        mm3_lm_merge_device_enabled(req.lm_adapter_merge_gpu) ? mm3_lm_merge_backend_identity() : "";
    // Not const: the VRAM fit below may switch the KV type, which is in the key.
    std::string ar_key = mm3_ar_cache_key(g_mm3, req, merge_backend);

    // ── AR cache, primed from disk ──────────────────────────────────────────
    //
    // A `.mm3hiddens` replay loads INTO the slot rather than around it, and
    // everything below then treats it as an ordinary hit. That is deliberate:
    // the LM skip, the depth skip, the un-staged load, the restored codes and
    // LRC are all decided from `ar_hit` further down, so a replay that set
    // `req.gen.cached_hiddens` directly would still stream 17 GB of LM weights
    // it never calls, still do the staged handover, and still hand back an
    // empty LRC. Going through the slot gets all of it for free — and leaves
    // the block in memory, so the next render of the same request hits without
    // touching the disk again.
    bool ar_from_file = false;
    if (!req.forced_frame_hiddens_file.empty()) {
        if (st->n_takes > 1) {
            // Same reason as the ensemble rule below, but worth its own message:
            // silently ignoring the file would look like the picker was dead.
            fprintf(stderr,
                    "[MM3-Job] %s: WARNING: ignoring %s — a saved plan holds one take and this "
                    "render wants %d, so all of them plan fresh\n",
                    job->id.c_str(), req.forced_frame_hiddens_file.c_str(), st->n_takes);
        } else {
            MM3HiddensFile fh;
            std::string    ferr;
            if (!mm3_hiddens_read(req.forced_frame_hiddens_file, &fh, &ferr)) {
                fprintf(stderr, "[MM3-Job] %s: WARNING: %s — planning fresh\n", job->id.c_str(), ferr.c_str());
            } else if (fh.num_codebooks != (int64_t) g_mm3.lm_cfg.num_codebooks ||
                       fh.embedding_len != (int64_t) g_mm3.lm_cfg.embedding_length) {
                fprintf(stderr,
                        "[MM3-Job] %s: WARNING: %s is [%lld, %lld, %lld] but this model wants "
                        "[F, %lld, %lld] — planning fresh\n",
                        job->id.c_str(), req.forced_frame_hiddens_file.c_str(), (long long) fh.frames,
                        (long long) fh.num_codebooks, (long long) fh.embedding_len,
                        (long long) g_mm3.lm_cfg.num_codebooks, (long long) g_mm3.lm_cfg.embedding_length);
            } else if (fh.model_key != mm3_ar_model_key(g_mm3, req, merge_backend) && fh.model_key != "external") {
                // THE refusal that makes this feature safe to expose. A block
                // made under a different LM quant, or with a different adapter
                // merged, has exactly the right shape and is meaningless. See
                // mm3-hiddens-file.h for why this one refuses and the next warns.
                //
                // "external" is the one deliberate escape: a block whose writer
                // DECLARES it was never LM-made at all (an audio→states encoder
                // such as rec7 reading a real recording). That is not a stale-
                // model accident — no real key ever equals the sentinel, so the
                // accidental-reuse protection is intact — and the DiT demands
                // nothing of its condition beyond shape, which is checked above.
                fprintf(stderr,
                        "[MM3-Job] %s: REFUSED %s — saved under a different LM, depth model or LM "
                        "adapter than the one loaded now. Planning fresh rather than rendering from a "
                        "block this model did not make.\n",
                        job->id.c_str(), req.forced_frame_hiddens_file.c_str());
            } else {
                if (fh.model_key == "external") {
                    fprintf(stderr,
                            "[MM3-Job] %s: EXTERNAL hiddens block %s — written by an audio→states "
                            "encoder, not by this (or any) LM. Rendering it as supplied: the LM, LM "
                            "adapters, caption and duration have no say in what you are about to "
                            "hear.\n",
                            job->id.c_str(), req.forced_frame_hiddens_file.c_str());
                } else if (fh.full_key != ar_key) {
                    fprintf(stderr,
                            "[MM3-Job] %s: NOTE: %s was planned for a different prompt, length or seed. "
                            "Replaying it anyway — the saved plan wins, so the caption and duration "
                            "controls do not describe what you are about to hear.\n",
                            job->id.c_str(), req.forced_frame_hiddens_file.c_str());
                }
                // Replaces whatever was in the slot. `key` is set to THIS
                // request's key, not the file's: the user asked for this block
                // for this render, and stamping it that way is what lets the
                // next identical render hit in memory.
                mm3_ar_cache_clear("superseded by a saved plan");
                g_mm3_ar_cache.key          = ar_key;
                g_mm3_ar_cache.frames       = fh.frames;
                g_mm3_ar_cache.hiddens      = std::move(fh.hiddens);
                g_mm3_ar_cache.semantic_all = std::move(fh.semantic_all);
                g_mm3_ar_cache.acoustic_all = std::move(fh.acoustic_all);
                g_mm3_ar_cache.lrc          = std::move(fh.lrc);
                g_mm3_ar_cache.eos_hit      = fh.eos_hit;
                g_mm3_ar_cache.hits         = 0;
                ar_from_file                = true;
                fprintf(stderr,
                        "[MM3-Job] %s: AR file replay - %lld frames (%.0f MB) from %s, stage 1 skipped\n",
                        job->id.c_str(), (long long) fh.frames, (double) mm3_ar_cache_bytes() / 1048576.0,
                        req.forced_frame_hiddens_file.c_str());
            }
        }
    }

    // THE CACHE HOLDS ONE PLAN, so it can only ever serve a one-take render.
    // Offering it to an ensemble skips stage 1 entirely and leaves takes 1..K-1
    // with no frame-hiddens at all — which surfaces as "the cached AR block
    // claims zero frames (take 1)" rather than as anything resembling a cache
    // problem. An ensemble therefore always plans fresh; the block it produces
    // for take 0 is still cached below, so a later single-track render can
    // reuse it.
    //
    // `ar_from_file` stands in for `reuse_ar` here: loading a saved plan is an
    // explicit request to skip stage 1, so it must not also require the toggle
    // that governs the in-memory slot to be on.
    //
    // `slot_hit(q8, takes)`: the test above for a given KV type, whose key
    // differs only by that flag.
    auto slot_hit = [&](bool q8, int takes) {
        std::string k = ar_key;
        if (q8 != req.lm_kv_q8) {
            const bool keep = req.lm_kv_q8;
            req.lm_kv_q8    = q8;
            k               = mm3_ar_cache_key(g_mm3, req, merge_backend);
            req.lm_kv_q8    = keep;
        }
        return (req.reuse_ar || ar_from_file) && takes <= 1 && mm3_ar_slot_holds(k);
    };

    const int64_t n_ctx_needed = mm3_n_ctx_needed(req);
    const bool    plan_rows    = mm3_plan_rows(req);

    // ── VRAM fit: does stage 1 fit, and in what shape? ──────────────────────
    //
    // mm3_vram_admit (mm3-vram-fit.h) takes the decisions in order. A valid hit
    // as sent skips stage 1 and is never refused. Anything that plans fresh is
    // fitted, including a saved plan ignored or rejected above. A changed shape
    // is looked up again under its own key. The budget: mm3_fit_inputs.
    // mm3_vram_need stays the eviction figure; it adds every role file and a
    // 3 GB headroom, so as a gate it would refuse 24 GB cards that work.
    bool ar_hit = false;
    {
        const MM3FitInputs in = mm3_fit_inputs(req, g_mm3.dit_backend);
        const bool   q8_in = in.q8_in, one_song = in.one_song, measured = in.measured;
        const int    rows_take = in.rows_take;
        const size_t kv_row = in.kv_row, weights = in.weights, resident = in.resident, ace = in.ace;
        const size_t free_b = in.free_b, budget = in.budget;
        const double env_gb = in.env_gb;
        const double GB     = 1073741824.0;
        const int    takes_in = st->n_takes;

        // The fit reports the effective type; the slot is keyed on the flag.
        // Same flag when the type is unchanged, true when the fit switched it.
        const MM3AdmitResult adm = mm3_vram_admit(
            [&](bool q8, int takes) { return slot_hit(q8 == q8_in ? req.lm_kv_q8 : true, takes); }, measured,
            budget, weights, kv_row, rows_take, takes_in, q8_in, in.can_q8, one_song);
        const MM3VramFit & f = adm.fit;

        std::string note;
        if (adm.fitted) {
            char head[256];
            if (env_gb > 0.0) {
                snprintf(head, sizeof(head), "budget %.2f GB (MM3_VRAM_BUDGET_GB)", (double) budget / GB);
            } else {
                snprintf(head, sizeof(head), "budget %.2f GB (%.2f free, %.2f ACE, %.2f MM3 reused)",
                         (double) budget / GB, (double) free_b / GB, (double) ace / GB, (double) resident / GB);
            }
            fprintf(stderr, "[MM3-Job] %s: VRAM fit - %s; stage 1 asked %d take(s) %s, %s %d take(s) %s at %.2f GB "
                            "(%.2f GB weights)%s\n",
                    job->id.c_str(), head, takes_in, q8_in ? "q8_0" : "f16", f.ok ? "runs" : "smallest tried",
                    f.takes, f.q8 ? "q8_0" : "f16", (double) f.need / GB, (double) weights / GB,
                    adm.what == MM3Admit::HIT ? "; that shape's plan is in the AR cache" : "");
        }
        if (adm.what == MM3Admit::REFUSE) {
            const bool fewer = !one_song && takes_in > 1 && mm3_fit_need(weights, kv_row, rows_take, f.q8) <= budget;
            char       msg[512];
            snprintf(msg, sizeof(msg),
                     "Not enough GPU memory for MiniMax-Music3: planning needs %.2f GB and %.2f GB is available. %s",
                     (double) f.need / GB, (double) budget / GB,
                     fewer ? "Ask for fewer variations, use a smaller LM quant, or close other apps using the GPU."
                           : "Use a smaller LM quant, or close other apps using the GPU.");
            fprintf(stderr, "[MM3-Job] %s: refused before loading - %s\n", job->id.c_str(), msg);
            fail(2, "failed", msg);
            return;
        }
        if (f.q8 != q8_in || f.takes != takes_in) {
            char msg[512];
            snprintf(msg, sizeof(msg),
                     "Not enough GPU memory to plan as asked (%.2f GB available): %s%s%s. A seed sounds different "
                     "in this shape.",
                     (double) budget / GB, f.q8 != q8_in ? "planner cache at Q8_0" : "",
                     f.q8 != q8_in && f.takes != takes_in ? ", " : "",
                     f.takes != takes_in
                         ? ("ending candidates per round cut from " + std::to_string(takes_in) + " to " +
                            std::to_string(f.takes)).c_str()
                         : "");
            note = msg;
            fprintf(stderr, "[MM3-Job] %s: %s\n", job->id.c_str(), msg);
            if (f.q8 != q8_in) {
                req.lm_kv_q8     = true;
                req.gen.lm_kv_q8 = true;
                ar_key           = mm3_ar_cache_key(g_mm3, req, merge_backend);  // the plan is stored under what ran
            }
            if (f.takes != takes_in) {
                std::lock_guard<std::mutex> lock(st->mtx);
                for (size_t t = (size_t) f.takes; t < st->takes.size(); t++) {
                    if (st->takes[t].stream) {
                        mm3_stream_close(*st->takes[t].stream, "candidate dropped: not enough GPU memory");
                    }
                }
                st->takes.resize((size_t) f.takes);
                st->n_takes = f.takes;
            }
        }
        ar_hit = adm.what == MM3Admit::HIT;
        std::lock_guard<std::mutex> lock(st->mtx);
        st->lm_kv_type = mm3_lm_kv_type(req.lm_kv_q8) == GGML_TYPE_Q8_0 ? "q8_0" : "f16";
        st->fit_takes  = st->n_takes;
        st->vram_note  = note;
    }
    if (ar_hit) {
        g_mm3_ar_cache.hits++;
        req.gen.cached_hiddens = g_mm3_ar_cache.hiddens.data();
        req.gen.cached_frames  = g_mm3_ar_cache.frames;
        fprintf(stderr, "[MM3-Job] %s: AR cache HIT - %lld frames, %.0f MB reused, stage 1 skipped (hit #%lld)\n",
                job->id.c_str(), (long long) g_mm3_ar_cache.frames, (double) mm3_ar_cache_bytes() / 1048576.0,
                (long long) g_mm3_ar_cache.hits);
    } else if (req.reuse_ar) {
        fprintf(stderr, "[MM3-Job] %s: AR cache MISS (%s) - planning fresh\n", job->id.c_str(),
                g_mm3_ar_cache.key.empty() ? "slot empty" : "an AR-affecting input changed");
        // Free the stale block NOW rather than after the run: it is hundreds of
        // MB that this render has no use for, and holding it while the next one
        // is built would double the host-RAM peak for no reason.
        mm3_ar_cache_clear("superseded");
    }
    {
        std::lock_guard<std::mutex> lock(st->mtx);
        st->ar_cached   = ar_hit;
        st->ar_from_file = ar_from_file;
    }

    // ── VRAM arbitration + warm ──
    job_set_phase(*job, JobPhase::LOADING_DIT);
    set_stage("arbitrating", -1, 0, 0, 0);

    // n_ctx_needed and plan_rows: see the VRAM fit above. rows and kv_q8 are
    // read after it, so they are the shape this job runs.
    const int  rows      = mm3_cfg_rows(g_mm3.lm_cfg) * st->n_takes * (plan_rows ? 2 : 1);
    const bool kv_q8     = mm3_lm_kv_type(req.lm_kv_q8) == GGML_TYPE_Q8_0;

    const auto t_arb = std::chrono::steady_clock::now();
    mm3_arbitrate_vram(g_mm3, n_ctx_needed, rows, st.get(), /*stage2_only=*/ar_hit, kv_q8);
    const double arb_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_arb).count();

    if (job->cancel.load()) {
        fail(3, "cancelled", "cancelled during VRAM arbitration");
        return;
    }

    // Staged residency, mirroring how the ACE pipeline swaps DiT and VAE.
    //
    // Stage 1 (AR) needs the LM and the depth decoder; stage 2 (cond/flow/
    // vocode) needs neither. Loading only what stage 1 uses drops the peak by
    // the size of the flow stack — the difference between "needs a 24 GB card"
    // and "runs on 12". The cost is one mid-run load of cond/dit/voc, the same
    // trade the ACE side already makes.
    //
    // Under keep-loaded the staging is skipped entirely: the whole point of
    // that setting is to pay VRAM to avoid reload latency.
    // On an AR cache hit stage 1 never runs, so the LM and the depth decoder
    // are not loaded AT ALL — that saves the 8.5-16 GB load as well as the AR
    // compute, and in staged mode it also saves the mid-run free/reload, since
    // the flow stack comes in here instead of at the handover.
    // ── Interleaved streaming: can the LM and the flow stack co-reside? ────
    //
    // Streaming after the AR stage is cheap and always available. Streaming
    // WHILE it plans is what makes the feature worth having on a fresh plan —
    // and it is incompatible with the staged handover below, which exists
    // precisely so the two stacks never have to be resident at once. So this is
    // a per-run VRAM decision, exactly like mm3_arbitrate_vram's.
    //
    // Declining is not a failure: the render proceeds, still streams, and the
    // first window simply arrives when the planner is done. It is reported so
    // the caller can say which it got rather than guess from the timing.
    //
    // An AR cache hit is excluded because there is nothing to interleave with:
    // stage 1 never runs, so the serial sweep starts emitting immediately.
    bool interleave = false;
    if (req.stream && !ar_hit && req.gen.require_eos) {
        fprintf(stderr, "[MM3-Job] %s: streaming stays serial - natural-ending candidates need the whole plan before "
                        "anything renders (audio starts once planning finishes)\n", job->id.c_str());
    } else if (req.stream && !ar_hit) {
        if (g_keep_loaded) {
            // Keep-loaded already means co-resident by policy — that is what
            // the setting buys, and it is the same reason `staged` is false.
            interleave = true;
            fprintf(stderr, "[MM3-Job] %s: interleaved streaming (keep-loaded: both stacks stay resident)\n",
                    job->id.c_str());
        } else {
            // The co-resident figure is what mm3_vram_need already computes with
            // stage2_only=false: every role file + this run's KV + compute
            // headroom. Whatever is already ours does not need finding again.
            const size_t need     = mm3_vram_need(g_mm3, n_ctx_needed, rows, /*stage2_only=*/false, kv_q8);
            const size_t resident = mm3_vram_bytes(g_mm3);
            const size_t want     = need > resident ? need - resident : 0;
            size_t       free_b = 0, total_b = 0;
            if (!backend_gpu_memory(&free_b, &total_b)) {
                // No way to measure (CPU, Vulkan, Metal). Do not gamble a
                // several-GB over-commit on an unmeasured guess.
                fprintf(stderr, "[MM3-Job] %s: streaming stays serial - free VRAM is not measurable on this build\n",
                        job->id.c_str());
            } else if (free_b >= want) {
                interleave = true;
                fprintf(stderr,
                        "[MM3-Job] %s: interleaved streaming - need %.2f GB more, %.2f GB free of %.2f GB\n",
                        job->id.c_str(), (double) want / 1073741824.0, (double) free_b / 1073741824.0,
                        (double) total_b / 1073741824.0);
            } else {
                fprintf(stderr,
                        "[MM3-Job] %s: streaming stays serial - co-residency needs %.2f GB more, only %.2f GB free "
                        "(the render is unaffected; audio starts once planning finishes)\n",
                        job->id.c_str(), (double) want / 1073741824.0, (double) free_b / 1073741824.0);
            }
        }
    }
    req.gen.stream_interleave = interleave;
    {
        std::lock_guard<std::mutex> lock(st->mtx);
        st->interleaved = interleave;
    }

    // Interleaving means no handover: the LM has to still be there when window
    // k is conditioned, and the flow stack has to already be there when the
    // planner is only a fifth of the way through.
    const bool staged   = !g_keep_loaded && !ar_hit && !interleave;
    const bool was_warm = ar_hit ? g_mm3.rest_resident : g_mm3.loaded;
    set_stage(was_warm ? "warm" : "warming", -1, 0, 0, 0);
    const auto  t_warm = std::chrono::steady_clock::now();
    std::string err;
    if (!mm3_load_parts(&g_mm3, /*lm=*/!ar_hit, /*depth=*/!ar_hit, /*rest=*/!staged, &err)) {
        fail(2, "failed", err.empty() ? "MiniMax-Music3 load failed" : err);
        fprintf(stderr, "[MM3-Job] %s: load failed: %s\n", job->id.c_str(), err.c_str());
        return;
    }
    const double warm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_warm).count();
    fprintf(stderr, "[MM3-Job] %s: %s (%.0f ms arbitration, %.0f ms %s), %.2f GB resident\n", job->id.c_str(),
            was_warm ? "already warm" : "warmed", arb_ms, warm_ms, was_warm ? "check" : "load",
            (double) mm3_vram_bytes(g_mm3) / 1073741824.0);
    {
        std::lock_guard<std::mutex> lock(st->mtx);
        st->arbitrate_ms = arb_ms;
        st->warm_ms      = warm_ms;
    }

    // ── progress -> job phase ──
    // `flow` counts across ALL windows so dit_inference's step never goes
    // backwards between windows.
    const int flow_total_hint = req.gen.steps;
    MM3ProgressCb progress = [&](const MM3GenProgress & p) {
        const std::string stage = p.stage;
        if (stage == "ar" || stage == "handoff") {
            job_set_phase(*job, JobPhase::ENCODING_COND, (int) p.step, (int) p.n_steps);
        } else if (stage == "cond") {
            job_set_phase(*job, JobPhase::ENCODING_COND, (int) (p.window + 1), (int) p.n_windows);
        } else if (stage == "flow") {
            const int64_t done  = p.window * flow_total_hint + p.step;
            const int64_t total = p.n_windows * flow_total_hint;
            job_set_phase(*job, JobPhase::DIT_INFERENCE, (int) done, (int) total);
        } else if (stage == "stream") {
            // Interleaved: the planner and the flow stage take turns several
            // times a second, so their own bands would make the bar oscillate.
            // One axis instead — audio actually produced, with partial credit
            // for the window currently being planned. See mm3-pipeline.h.
            const int64_t done  = p.window * flow_total_hint + (p.n_steps > 0 ? p.step * flow_total_hint / p.n_steps : 0);
            const int64_t total = (p.n_windows > 0 ? p.n_windows : 1) * flow_total_hint;
            job_set_phase(*job, JobPhase::DIT_INFERENCE, (int) done, (int) total);
        } else if (stage == "vocode") {
            job_set_phase(*job, JobPhase::VAE_DECODE, (int) (p.window + 1), (int) p.n_windows);
        } else if (stage == "stitch") {
            job_set_phase(*job, JobPhase::ENCODING_OUTPUT);
        }
        set_stage(p.stage, p.window, p.n_windows, p.step, p.n_steps);
    };

    // Lyric timestamps: only meaningful when there are lyrics to align, so an
    // instrumental never pays the capture cost.
    req.gen.want_lrc      = req.want_lrc && !req.instrumental;
    req.gen.should_cancel = [&job]() { return job->cancel.load(); };

    // ── LM adapter (worker thread, g_mm3_mutex held) ───────────────────────
    // Load fails the JOB, never falls back silently — an adapter the user
    // asked for that quietly didn't load would be indistinguishable from "the
    // adapter does nothing" (the exact failure mode the ablation work exists
    // to study). A cached adapter for a DIFFERENT path is dropped first; one
    // for the same path is revalidated by mtime so a retrained checkpoint
    // under the same name is picked up.
    //
    // Two application modes (req.lm_adapter_mode):
    //   runtime — low-rank deltas in-graph, live dials, +28 %/step at r256.
    //   merge   — scale·B·A folded into the resident weights once
    //             (mm3-lm-merge.h); the AR loop then runs the plain base graph
    //             at full speed. MM3Model::lm_merge_tag tracks what is baked
    //             in; any mismatch (different adapter, different dials, or a
    //             base render on a merged LM under keep-loaded) forces a
    //             pristine LM reload first. In staged mode the LM reloads
    //             from disk every generation anyway, so the reload branch
    //             below only ever fires under keep-loaded.
    //
    // Skipped wholesale on an AR cache hit: there is no LM to adapt, and the
    // adapter's identity and dials are already baked into the cache key, so a
    // hit means "this exact adapter produced this exact block".
    bool merge_mode = !req.lm_adapter.empty() && req.lm_adapter_mode == "merge";
    if (!ar_hit) {
        // hs_stat: a >= 2 GiB adapter must not read as missing (see above) —
        // stat_ok false here means the mtime revalidation below never fires and
        // a retrained checkpoint under the same path is served from cache.
        HS_STAT_T   asb {};
        const bool  stat_ok  = !req.lm_adapter.empty() && hs_stat(req.lm_adapter, &asb) == 0;
        // Loaded before the merge tag is settled: whether a fade can ride a
        // merge depends on what the adapter is. The adapter owns its own
        // buffer, so the pristine reload below leaves it alone.
        if (!req.lm_adapter.empty()) {
            const bool cached = g_mm3_lm_adapter && g_mm3_lm_adapter->path == req.lm_adapter && stat_ok &&
                                (int64_t) asb.st_mtime == g_mm3_lm_adapter->mtime;
            if (!cached) {
                mm3_lm_adapter_drop();
                std::string aerr;
                const auto adapter_load_start = std::chrono::steady_clock::now();
                g_mm3_lm_adapter = mm3_lm_adapter_load(req.lm_adapter.c_str(), &aerr,
                                                       g_mm3.lm_file.found ? g_mm3.lm_file.path.c_str() : nullptr);
                fprintf(stderr, "[MM3-Job] %s: LM adapter load %.0f ms (%s)\n", job->id.c_str(),
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - adapter_load_start).count(),
                        g_mm3_lm_adapter ? "success" : "failed");
                if (!g_mm3_lm_adapter) {
                    fail(2, "lm_adapter", aerr);  // fail() handles transient release
                    return;
                }
            }
        }
        // Merge mode with a fade (MM3ArOptions::lm_adapter_merged) needs a
        // delta the graph can take back out linearly. DoRA's rescale is not
        // linear in the delta, so it renders the fade in runtime mode, as it
        // always has. LoHa and HiRA have no runtime path at all: they merge at
        // full strength and the schedule is ignored.
        if (merge_mode && req.lm_adapter_sched.active() && !mm3_lm_merge_fade_ok(g_mm3_lm_adapter) &&
            !g_mm3_lm_adapter->is_lokr) {  // LoKr: the merge refuses it with its own message
            if (g_mm3_lm_adapter->dora_n > 0) {
                fprintf(stderr, "[MM3-Job] %s: DoRA adapter with a fade: rendering in runtime mode\n", job->id.c_str());
                merge_mode          = false;
                req.lm_adapter_mode = "runtime";
            } else {
                fprintf(stderr, "[MM3-Job] %s: %s adapter cannot fade once merged: schedule ignored\n",
                        job->id.c_str(), g_mm3_lm_adapter->is_loha ? "LoHa" : "HiRA");
            }
        }
        std::string want_tag;  // "" = this render wants a pristine base
        if (merge_mode) {
            want_tag = mm3_lm_merge_make_tag(req.lm_adapter, stat_ok ? (int64_t) asb.st_mtime : 0,
                                             req.gen.lm_adapter_scales, req.lm_adapter_merge_gpu);
        }
        if (g_mm3.lm_merge_tag != want_tag && !g_mm3.lm_merge_tag.empty()) {
            // Something else is baked into the resident LM — reload pristine.
            fprintf(stderr, "[MM3-Job] %s: merged LM is stale — reloading pristine base\n", job->id.c_str());
            set_stage("swapping", -1, 0, 0, 0);
            mm3_lm_free(&g_mm3_lm);
            mm3_free_lm(&g_mm3);
            std::string lerr;
            if (!mm3_load_parts(&g_mm3, /*lm=*/true, /*depth=*/true, /*rest=*/!staged, &lerr)) {
                fail(2, "failed", lerr.empty() ? "pristine LM reload failed" : lerr);
                return;
            }
        }

        if (!req.lm_adapter.empty()) {
            if (merge_mode) {
                if (g_mm3.lm_merge_tag != want_tag) {
                    set_stage("merging", -1, 0, 0, 0);
                    std::string merr;
                    if (!mm3_lm_merge_apply(&g_mm3, g_mm3_lm_adapter, req.gen.lm_adapter_scales,
                                            req.lm_adapter_merge_gpu, &merr)) {
                        // A part-way merge leaves mixed weights — drop the LM so
                        // the next generation reloads a pristine base.
                        mm3_lm_free(&g_mm3_lm);
                        mm3_free_lm(&g_mm3);
                        fail(2, "lm_adapter", merr.empty() ? "LM adapter merge failed" : merr);
                        return;
                    }
                    g_mm3.lm_merge_tag = want_tag;
                }
                req.gen.lm_adapter = nullptr;  // baked in; no runtime deltas on top
                // ...except a fade's correction, below full strength only.
                req.gen.lm_adapter_merged = req.lm_adapter_sched.active() && mm3_lm_merge_fade_ok(g_mm3_lm_adapter)
                                                ? g_mm3_lm_adapter
                                                : nullptr;
                // Base handoff on a merged LM: the rescue needs the true base,
                // and the merged delta cannot be taken back out of quantized
                // weights. So the first rescue reloads the pristine LM (as a
                // stale merge does above) and a later planning round merges
                // again. A render that needs no rescue never calls this. The
                // tag is kept truthful for the next job either way.
                if (req.gen.eos_handoff && req.gen.require_eos) {
                    req.gen.handoff_swap = [&req, &job, staged, want_tag](bool to_base, std::string * e) -> bool {
                        if (to_base) {
                            fprintf(stderr, "[MM3-Job] %s: base handoff: reloading the pristine LM for the rescue\n",
                                    job->id.c_str());
                            mm3_lm_free(&g_mm3_lm);
                            mm3_free_lm(&g_mm3);
                            g_mm3.lm_merge_tag.clear();
                            return mm3_load_parts(&g_mm3, /*lm=*/true, /*depth=*/true, /*rest=*/!staged, e);
                        }
                        fprintf(stderr, "[MM3-Job] %s: base handoff: merging the adapter again for the next round\n",
                                job->id.c_str());
                        if (!mm3_lm_merge_apply(&g_mm3, g_mm3_lm_adapter, req.gen.lm_adapter_scales,
                                                req.lm_adapter_merge_gpu, e)) {
                            mm3_lm_free(&g_mm3_lm);  // part-way merge: the next job reloads pristine
                            mm3_free_lm(&g_mm3);
                            return false;
                        }
                        g_mm3.lm_merge_tag = want_tag;
                        return true;
                    };
                }
                // The soft-prompt halves survive the merge. A token is a
                // conditioning input on k prompt positions and a prefix is n KV
                // columns; neither is a weight delta, so mm3_lm_merge_apply
                // folds neither and both still have to reach the graph.
                req.gen.lm_soft    = req.lm_soft_off ? nullptr : g_mm3_lm_adapter;
            } else {
                // Runtime mode cannot express a delta that is not low-rank.
                // HiRA (W (.) s*BA) and LoHa ((A1B1) (.) (A2B2)) both need a
                // full [in, out] tensor per module PER TOKEN. Refused by name,
                // the way adapter-runtime.h refuses them on the DiT — merge
                // mode understands both.
                if (g_mm3_lm_adapter->is_loha || g_mm3_lm_adapter->is_hira) {
                    fail(2, "lm_adapter",
                         std::string("this is a ") + (g_mm3_lm_adapter->is_loha ? "LoHa" : "HiRA") +
                             " adapter: its delta is not low-rank, so it cannot be applied as a runtime "
                             "delta. Set lm_adapter_mode=merge.");
                    return;
                }
                // DoRA's denominator needs the resident base weights, so it is
                // computed here rather than at adapter load.
                std::string derr;
                if (!mm3_lm_dora_prepare(g_mm3, g_mm3_lm_adapter, &derr)) {
                    fail(2, "lm_adapter", derr.empty() ? "DoRA norm pass failed" : derr);
                    return;
                }
                req.gen.lm_adapter = g_mm3_lm_adapter;
                req.gen.lm_soft    = req.lm_soft_off ? nullptr : g_mm3_lm_adapter;
            }
        } else {
            req.gen.lm_adapter = nullptr;  // cached adapter stays resident but inert
            req.gen.lm_soft    = nullptr;  // ...and so are its soft-prompt halves
        }
    }

    // The stage-1 -> stage-2 handover (see mm3-pipeline.h). Runs on the worker
    // thread with g_mm3_mutex still held.
    if (staged) {
        req.gen.after_ar = [&](std::string * e) {
            // The LM graph state holds the KV cache and pointers into the LM
            // weight buffer, so it has to go before the buffer does. The LM
            // adapter goes too: staged mode exists because VRAM is tight, and
            // the adapter is dead weight once the AR stage is done.
            const size_t kv = g_mm3_lm.kv_bytes;
            mm3_lm_adapter_drop();
            mm3_lm_free(&g_mm3_lm);
            const size_t freed = mm3_free_lm(&g_mm3) + kv;
            set_stage("swapping", -1, 0, 0, 0);
            if (!mm3_load_parts(&g_mm3, /*lm=*/false, /*depth=*/true, /*rest=*/true, e)) {
                return false;
            }
            fprintf(stderr, "[MM3-Job] %s: staged handover - freed %.2f GB (LM+KV), flow stack in, %.2f GB resident\n",
                    job->id.c_str(), (double) freed / 1073741824.0,
                    (double) mm3_vram_bytes(g_mm3) / 1073741824.0);
            return true;
        };
    }

    // ── Streaming sink ─────────────────────────────────────────────────────
    //
    // One self-contained WAV per window, pushed the moment that window's PCM
    // is final. The samples handed over are already clamped exactly as the
    // saved file's are (mm3-pipeline.h mm3_clamp_sample), and `wav_bits` is
    // the SAME format the finished file uses — so concatenating every chunk's
    // sample data reproduces the saved WAV byte for byte. That identity is the
    // validation bar for this feature, and it only holds while both sides
    // encode through audio_encode_wav with the same format.
    if (st->stream) {
        const WavFormat sfmt = req.wav_bits == 32 ? WAV_F32 : (req.wav_bits == 24 ? WAV_S24 : WAV_S16);
        // Captured by value so the sink never touches `st` (and therefore never
        // needs its mutex) while the worker holds it. One queue per take: a
        // reader subscribes to ONE song, and a shared queue would splice four
        // of them into one byte stream.
        std::vector<std::shared_ptr<MM3StreamQueue>> qs;
        qs.reserve(st->takes.size());
        for (const MM3TakeOutput & t : st->takes) {
            qs.push_back(t.stream);
        }
        const std::string jid = job->id;
        req.gen.on_chunk = [qs, sfmt, jid](int take, int64_t seq, int64_t off, int64_t n, const float * planar,
                                           int sr) {
            if (take < 0 || (size_t) take >= qs.size() || !qs[(size_t) take]) {
                return;
            }
            const std::shared_ptr<MM3StreamQueue> & q = qs[(size_t) take];
            // A degenerate final window can crop to nothing. Emitting a
            // header-only WAV would be harmless here but `DataSink::write`
            // treats a zero-length write as end-of-stream, so skip it.
            if (n <= 0 || !planar) {
                return;
            }
            std::string wav = audio_encode_wav(planar, (int) n, sr, sfmt);
            if (seq == 0) {
                fprintf(stderr, "[MM3-Stream] %s: take %d first chunk at %.2f s of audio (%zu bytes)\n", jid.c_str(),
                        take, (double) n / (double) (sr > 0 ? sr : 1), wav.size());
            }
            (void) off;  // carried by the concatenation order, not the WAV header
            mm3_stream_push(*q, std::move(wav), sr);
        };
    }

    // Natural-ending candidates: the pipeline reports the surviving takes as
    // soon as planning is done. Compact the take list NOW (the stream queues
    // move with their take, and on_chunk keeps addressing them by original
    // index through its own captured vector), so a client streaming take 1
    // and the finished song called take 1 are the same take.
    req.gen.on_candidates = [st, job](const std::vector<int> & kept) {
        std::lock_guard<std::mutex>  lock(st->mtx);
        std::vector<MM3TakeOutput>   next;
        for (int t : kept) {
            if (t >= 0 && (size_t) t < st->takes.size()) {
                next.push_back(st->takes[(size_t) t]);
            }
        }
        if (next.empty()) {
            return;
        }
        st->takes_planned = st->n_takes;
        st->takes_dropped = st->n_takes - (int) next.size();
        st->takes         = std::move(next);
        st->n_takes       = (int) st->takes.size();
        st->require_eos   = true;
        if (!st->takes.empty()) {
            st->stream = st->takes[0].stream;
        }
        fprintf(stderr, "[MM3-Job] %s: candidates compacted after planning - %d of %d kept\n", job->id.c_str(),
                st->n_takes, st->takes_planned);
    };

    int                       K = st->n_takes > 0 ? st->n_takes : 1;
    std::vector<MM3GenResult> rs((size_t) K);
    const bool ok = mm3_generate_takes(g_mm3, req.gen, &g_mm3_tokenizer, progress, rs.data(), K, &err);
    if (!ok) {
        if (err == MM3_ERR_CANCELLED) {
            fprintf(stderr, "[MM3-Job] %s: cancelled\n", job->id.c_str());
            fail(3, "cancelled", "cancelled");
        } else {
            fprintf(stderr, "[MM3-Job] %s: generation failed: %s\n", job->id.c_str(), err.c_str());
            fail(2, "failed", err.empty() ? "MM3 generation failed" : err);
        }
        return;
    }
    if (!req.gen.a2a_src.empty()) {
        fprintf(stderr, "[MM3-Flow] a2a: strength %.2f hold %.2f src %lld cols windows %lld\n",
                (double) req.gen.a2a_strength, (double) req.gen.a2a_hold, (long long) req.gen.a2a_cols,
                (long long) rs[0].n_windows);
    }
    // Natural-ending candidates: the capped takes were never rendered; take
    // them out of the job here so everything downstream (take 0 = the primary
    // result, GET /mm3/take, the job JSON) only ever sees songs that ended.
    // The pipeline guarantees at least one survivor (it fails otherwise).
    // A minimum-length floor drops candidates on the same machinery, so it has
    // to compact them here too — otherwise a plan the pipeline rejected as too
    // short would still be rendered and served.
    if ((req.gen.require_eos || req.gen.min_frames > 0) && !st->interleaved) {
        std::vector<MM3GenResult> kept;
        std::string               dropped_seeds;
        // Every round's count: earlier rounds may have kept plans too.
        const int capped    = rs[0].cand_capped;
        const int too_short = rs[0].cand_short;
        for (MM3GenResult & x : rs) {
            if (x.dropped) {
                dropped_seeds += (dropped_seeds.empty() ? "" : ", ") + std::to_string(x.ar.seed);
            } else {
                kept.push_back(std::move(x));
            }
        }
        if (kept.empty()) {
            fail(2, "failed",
                 req.gen.min_frames > 0 && too_short > 0
                     ? "every candidate ended before the minimum length"
                     : "no candidate ended naturally");
            return;
        }
        // K is the ORIGINAL take count (rs was sized before on_candidates ran).
        const int planned = K * kept[0].eos_rounds_used;
        rs.swap(kept);
        K = (int) rs.size();
        {
            std::lock_guard<std::mutex> lock(st->mtx);
            st->n_takes         = K;
            st->takes.resize((size_t) K);
            for (int t = 0; t < K; t++) {
                st->takes[(size_t) t].seed  = rs[(size_t) t].ar.seed;
                st->takes[(size_t) t].round = rs[(size_t) t].round;
            }
            st->require_eos     = true;
            st->eos_rounds_used = rs[0].eos_rounds_used;
            st->takes_planned   = planned;
            st->takes_dropped   = planned - K;
            st->takes_capped    = capped;
            st->takes_short     = too_short;
            st->takes_rescued   = rs[0].cand_rescued;
            st->eos_fallback    = rs[0].eos_fallback;
        }
        if (rs[0].eos_fallback) {
            fprintf(stderr,
                    "[MM3-Job] %s: NO candidate met the ending/length check; rendering the longest plan anyway "
                    "(%lld frames, %.0fs) - the song will not end naturally\n",
                    job->id.c_str(), (long long) rs[0].ar.n_frames, (double) rs[0].ar.n_frames / 25.0);
        }
        const std::string tail = dropped_seeds.empty() ? std::string() : " (dropped seeds in the last round: " + dropped_seeds + ")";
        fprintf(stderr, "[MM3-Job] %s: candidates - %d planned over %d round(s), %d kept and rendered (%d rescued "
                        "by the base handoff), %d capped, %d too short, %d other candidates not selected%s\n",
                job->id.c_str(), planned, rs[0].eos_rounds_used, K, rs[0].cand_rescued, capped, too_short,
                planned - K - capped - too_short, tail.c_str());
    }
    // Take 0 is the job's primary result: it fills the upstream Job exactly as
    // a one-take render always has, so nothing downstream needs to know the
    // others exist.
    MM3GenResult & r = rs[0];

    // ── AR cache: restore on a hit, fill on a miss ─────────────────────────
    //
    // The pipeline only ever borrowed the hidden block, so on a hit `r.ar` is
    // otherwise empty. The stage-1 BYPRODUCTS — the codes, the LRC, the EOS
    // flag — are cached alongside it and put back here, so a cache hit and a
    // fresh plan are indistinguishable to everything downstream (plank capture,
    // x-lrc-text, the job detail).
    if (ar_hit) {
        r.ar.semantic_all = g_mm3_ar_cache.semantic_all;
        r.ar.acoustic_all = g_mm3_ar_cache.acoustic_all;
        r.ar.lrc          = g_mm3_ar_cache.lrc;
        r.ar.n_frames     = g_mm3_ar_cache.frames;
        r.ar.eos_hit      = g_mm3_ar_cache.eos_hit;
    } else if (r.rescued && (req.reuse_ar || req.save_frame_hiddens)) {
        // A rescued take is a splice of two conditioning histories; one hidden
        // block cannot replay it, so it neither fills the slot nor saves a plan.
        fprintf(stderr, "[MM3-Job] %s: AR cache not filled and no plan saved - take 0 was rescued by the base "
                        "handoff (two conditioning histories)\n", job->id.c_str());
    } else if ((req.reuse_ar || req.save_frame_hiddens) && r.frames > 0 && !r.ar.frame_hiddens.empty()) {
        // `save_frame_hiddens` fills the slot too, and it has to: the save below
        // writes FROM the slot, so gating the fill on `reuse_ar` alone would
        // either write nothing or — worse, and this is the failure mode worth
        // naming — write whatever an EARLIER render happened to leave in there,
        // under the name the user just typed. Same move, no extra copy, and the
        // next miss frees it as usual.
        // MOVED, not copied: the run is finished with the block and this is the
        // only reason host RAM never holds two of them.
        g_mm3_ar_cache.key          = ar_key;
        g_mm3_ar_cache.frames       = r.frames;
        g_mm3_ar_cache.hiddens      = std::move(r.ar.frame_hiddens);
        g_mm3_ar_cache.semantic_all = r.ar.semantic_all;
        g_mm3_ar_cache.acoustic_all = r.ar.acoustic_all;
        g_mm3_ar_cache.lrc          = r.ar.lrc;
        g_mm3_ar_cache.eos_hit      = r.ar.eos_hit;
        g_mm3_ar_cache.hits         = 0;
        fprintf(stderr, "[MM3-Job] %s: AR cache filled - %lld frames, %.0f MB held for the next render\n",
                job->id.c_str(), (long long) r.frames, (double) mm3_ar_cache_bytes() / 1048576.0);
    }

    // ── AR cache: write the slot to disk ───────────────────────────────────
    //
    // Written from the SLOT, not from `r.ar`, for two reasons: the block was
    // moved out of `r.ar` by the fill above, and on a hit or a file replay the
    // slot is the only place the data exists at all. Both branches leave the
    // slot holding exactly what this render used, so saving after a replay
    // simply copies a plan under a new name — which is the cheap way to fork one.
    //
    // A failed save is a WARNING, never a failure: the audio is already rendered
    // and the file was a convenience.
    if (req.save_frame_hiddens && !req.frame_hiddens_save_path.empty() && !r.rescued) {
        const int64_t want = g_mm3_ar_cache.frames * (int64_t) g_mm3.lm_cfg.num_codebooks *
                             (int64_t) g_mm3.lm_cfg.embedding_length;
        if (g_mm3_ar_cache.frames <= 0 || (int64_t) g_mm3_ar_cache.hiddens.size() != want) {
            // Reachable when the run took a path that leaves no block — an
            // ensemble, say. Better to say nothing was saved than to leave a
            // file that looks like it worked.
            fprintf(stderr,
                    "[MM3-Job] %s: WARNING: nothing to save to %s — this render kept no hidden block "
                    "(ensembles plan per take and do not fill the slot)\n",
                    job->id.c_str(), req.frame_hiddens_save_path.c_str());
        } else {
            MM3HiddensFile fh;
            fh.frames        = g_mm3_ar_cache.frames;
            fh.num_codebooks = (int64_t) g_mm3.lm_cfg.num_codebooks;
            fh.embedding_len = (int64_t) g_mm3.lm_cfg.embedding_length;
            fh.model_key     = mm3_ar_model_key(g_mm3, req, merge_backend);
            fh.full_key      = g_mm3_ar_cache.key;
            fh.semantic_all  = g_mm3_ar_cache.semantic_all;
            fh.acoustic_all  = g_mm3_ar_cache.acoustic_all;
            fh.lrc           = g_mm3_ar_cache.lrc;
            fh.eos_hit       = g_mm3_ar_cache.eos_hit;
            // The block goes by pointer, straight out of the live slot — a copy
            // just to pass it would be another 600 MB of host RAM for a 200 s song.
            std::string werr;
            if (mm3_hiddens_write(req.frame_hiddens_save_path, fh, g_mm3_ar_cache.hiddens.data(), &werr)) {
                fprintf(stderr, "[MM3-Job] %s: plan saved - %lld frames (%.0f MB) -> %s\n", job->id.c_str(),
                        (long long) fh.frames, (double) (want * (int64_t) sizeof(float)) / 1048576.0,
                        req.frame_hiddens_save_path.c_str());
            } else {
                fprintf(stderr, "[MM3-Job] %s: WARNING: could not save the plan: %s\n", job->id.c_str(),
                        werr.c_str());
            }
        }
    }

    // ── encode ──
    job_set_phase(*job, JobPhase::ENCODING_OUTPUT);
    set_stage("encoding", -1, r.n_windows, 0, 0);
    const WavFormat fmt = req.wav_bits == 32 ? WAV_F32 : (req.wav_bits == 24 ? WAV_S24 : WAV_S16);
    job->result_body = audio_encode_wav(r.audio.data(), (int) r.n_samples, r.sample_rate, fmt);
    job->result_mime = "audio/wav";
    // LRC rides the SAME transport ACE uses: Job::result_lrc is base64 and
    // the shared /job?result=1 handler emits it as x-lrc-text, so the Node
    // side needs no MM3-specific parsing.
    if (!r.ar.lrc.empty()) {
        job->result_lrc = mm3_b64_encode(r.ar.lrc);
        fprintf(stderr, "[MM3-Job] %s: LRC %zu bytes\n", job->id.c_str(), r.ar.lrc.size());
    }

    // ── MM3 Plank: serialise the AR stage's codes ──────────────────────────
    // Flat little-endian i32 blob, retrieved via GET /mm3/job?id=<id>&ar=1:
    //   [i32] n_semantic
    //   [i32 * n_semantic] semantic_all
    //   [i32] n_acoustic
    //   [i32 * n_acoustic] acoustic_all
    // Iteration-indexed, entry 0 un-emitted — the exact shape mm3-ar-loop.h
    // wants back as forced_semantic/forced_acoustic, so a replay is a
    // byte-for-byte round trip with no reindexing at either end.
    if (req.get_ar_codes && !r.ar.semantic_all.empty()) {
        const int32_t n_sem = (int32_t) r.ar.semantic_all.size();
        const int32_t n_ac  = (int32_t) r.ar.acoustic_all.size();
        job->result_ar_codes.resize(sizeof(int32_t) * (2 + (size_t) n_sem + (size_t) n_ac));
        char * wp = &job->result_ar_codes[0];
        memcpy(wp, &n_sem, sizeof(int32_t));
        wp += sizeof(int32_t);
        memcpy(wp, r.ar.semantic_all.data(), (size_t) n_sem * sizeof(int32_t));
        wp += (size_t) n_sem * sizeof(int32_t);
        memcpy(wp, &n_ac, sizeof(int32_t));
        wp += sizeof(int32_t);
        memcpy(wp, r.ar.acoustic_all.data(), (size_t) n_ac * sizeof(int32_t));
        fprintf(stderr, "[MM3-Job] %s: AR codes captured — %d semantic + %d acoustic i32 (%.1f KB)\n",
                job->id.c_str(), n_sem, n_ac, (double) job->result_ar_codes.size() / 1024.0);
    }

    // ── takes 1..K-1: encode into the MM3-side table ──────────────────────
    // Take 0 was written to the upstream Job above; these are fetched with
    // GET /mm3/take?id=<job>&take=<n>.
    for (int t = 0; t < K; t++) {
        MM3GenResult & rt = rs[(size_t) t];
        std::lock_guard<std::mutex> lock(st->mtx);
        MM3TakeOutput & to = st->takes[(size_t) t];
        to.frames      = rt.frames;
        to.n_windows   = rt.n_windows;
        to.n_samples   = rt.n_samples;
        to.sample_rate = rt.sample_rate;
        to.duration_s  = rt.sample_rate > 0 ? (double) rt.n_samples / (double) rt.sample_rate : 0.0;
        to.rms         = rt.rms;
        to.peak        = rt.peak;
        to.eos         = rt.ar.eos_hit;
        to.has_nan     = rt.has_nan;
        to.rescued      = rt.rescued;
        to.handoff_cue  = rt.handoff_cue;
        to.handoff_eos  = rt.handoff_eos;
        to.handoff_seed = rt.handoff_seed;
        to.seed        = rt.ar.seed ? rt.ar.seed
                                     : (req.gen.ar_seed_set ? req.gen.ar_seed : req.gen.seed) + (uint64_t) t;
        to.lrc         = rt.ar.lrc;
        mm3_log_take_diag(job->id, t, K, rt, req);
        if (t == 0) {
            continue;  // already in job->result_body; do not hold a second copy
        }
        to.wav = audio_encode_wav(rt.audio.data(), (int) rt.n_samples, rt.sample_rate, fmt);
        if (req.get_ar_codes && !rt.ar.semantic_all.empty()) {
            const int32_t n_sem = (int32_t) rt.ar.semantic_all.size();
            const int32_t n_ac  = (int32_t) rt.ar.acoustic_all.size();
            to.ar_codes.resize(sizeof(int32_t) * (2 + (size_t) n_sem + (size_t) n_ac));
            char * wp = &to.ar_codes[0];
            memcpy(wp, &n_sem, sizeof(int32_t));
            wp += sizeof(int32_t);
            memcpy(wp, rt.ar.semantic_all.data(), (size_t) n_sem * sizeof(int32_t));
            wp += (size_t) n_sem * sizeof(int32_t);
            memcpy(wp, &n_ac, sizeof(int32_t));
            wp += sizeof(int32_t);
            memcpy(wp, rt.ar.acoustic_all.data(), (size_t) n_ac * sizeof(int32_t));
        }
    }
    if (K > 1) {
        std::string per;
        for (int t = 0; t < K; t++) {
            per += (t ? ", " : "") + std::to_string(st->takes[(size_t) t].duration_s).substr(0, 5) + "s";
        }
        fprintf(stderr, "[MM3-Job] %s: %d takes encoded — %s\n", job->id.c_str(), K, per.c_str());
    }

    {
        std::lock_guard<std::mutex> lock(st->mtx);
        st->have_result = true;
        st->stage       = "done";
        st->frames      = r.frames;
        st->n_windows   = r.n_windows;
        st->n_samples   = r.n_samples;
        st->sample_rate = r.sample_rate;
        st->duration_s  = r.sample_rate > 0 ? (double) r.n_samples / (double) r.sample_rate : 0.0;
        st->rms         = r.rms;
        st->peak        = (double) r.peak;
        st->eos         = r.ar.eos_hit;
        st->has_nan     = r.has_nan;
        st->ar_ms       = r.ar_ms;
        st->cond_ms     = r.cond_ms;
        st->flow_ms     = r.flow_ms;
        st->voc_ms      = r.voc_ms;
        st->total_ms    = r.total_ms;
    }

    // A cancel that lands between the last progress poll and here still counts.
    if (job->cancel.load()) {
        fail(3, "cancelled", "cancelled after generation, before delivery");
        return;
    }

    stream_closer.why.clear();  // clean end — a reader sees EOF, not an error
    if (st->stream) {
        fprintf(stderr, "[MM3-Stream] %s: %lld chunk(s), %.1f MB streamed\n", job->id.c_str(),
                (long long) st->stream->n_chunks.load(), (double) st->stream->bytes_total.load() / 1048576.0);
    }

    job_set_phase(*job, JobPhase::DONE);
    job->status.store(1);
    fprintf(stderr, "[MM3-Job] %s: done - %lld frames, %lld samples/ch (%.2f s @ %d Hz), rms %.4f, %.0f ms\n",
            job->id.c_str(), (long long) r.frames, (long long) r.n_samples,
            r.sample_rate > 0 ? (double) r.n_samples / (double) r.sample_rate : 0.0, r.sample_rate, r.rms, r.total_ms);

    // Result is already encoded into job->result_body, so dropping the weights
    // here cannot affect delivery.
    release_if_transient();
}

// ── POST /mm3/synth ─────────────────────────────────────────────────────────
//
// The PRODUCTION generation endpoint. Body is JSON; see mm3-request.h for the
// full field contract. Returns {"id":"<job id>"} immediately — poll
// GET /job?id=<id> (or GET /mm3/job?id=<id> for MM3 stage detail), fetch the
// WAV with GET /job?id=<id>&result=1, cancel with POST /job?id=<id>&cancel=1.
//
// Everything that can be rejected synchronously IS: a bad field type, a blank
// caption, a missing duration, an over-long prompt. Only work that needs the
// GPU is deferred to the job, so a 200 here means "this will actually run".
static void mm3_handle_synth(const httplib::Request & hreq, httplib::Response & res) {
    if (!mm3_available(g_mm3)) {
        mm3_json_error(res, 501, "MiniMax-Music3 model files were not found (see GET /mm3/props)");
        return;
    }

    yyjson_doc * doc  = hreq.body.empty() ? nullptr : yyjson_read(hreq.body.data(), hreq.body.size(), 0);
    yyjson_val * root = doc ? yyjson_doc_get_root(doc) : nullptr;
    if (!root || !yyjson_is_obj(root)) {
        if (doc) {
            yyjson_doc_free(doc);
        }
        mm3_json_error(res, 400, "body must be a JSON object");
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

    MM3SynthRequest req;
    std::string     err;
    if (!mm3_parse_synth_request(g_mm3, root, &req, &err)) {
        mm3_json_error(res, 400, err);
        return;
    }

    // Tokenise + enforce the 5,000-token limit here, on the httplib thread: it
    // is a header-only GGUF read, it works cold, and a caller deserves the
    // rejection now rather than as a failed job later.
    {
        std::lock_guard<std::mutex> lock(g_mm3_mutex);
        if (!mm3_request_tokenize(g_mm3, &g_mm3_tokenizer, &req, &err)) {
            mm3_json_error(res, 400, err);
            return;
        }
    }

    auto job = job_create();
    auto st  = std::make_shared<MM3JobState>();
    // Allocated here, not in the worker: the caller opens GET /mm3/stream as
    // soon as this response lands, which is long before the job reaches the
    // front of the FIFO. The queue has to exist for that reader to attach to,
    // or the stream would 409 on every render that had to wait its turn.
    //
    // ONE QUEUE PER TAKE, for the same reason and with the same timing: a
    // caller streaming four takes opens four readers immediately. Clamped here
    // so `takes` reflects what will actually be rendered — a reader asking for
    // take 3 on a checkpoint that only allows two must 404 now, not silently
    // wait forever on a queue nothing will ever push to.
    // The plan dial halves the budget (mm3_max_takes). The adapter is not
    // loaded yet, so a soft-prompt adapter (which ignores the dial) is clamped
    // too: fewer takes than allowed, never more.
    st->n_takes = mm3_clamp_takes(g_mm3.lm_cfg, req.takes,
                                  req.lm_adapter_plan < 1.0f && !req.lm_adapter.empty() && req.lm_adapter_mode != "merge");
    st->takes.resize((size_t) st->n_takes);
    const uint64_t take_seed0 = req.gen.ar_seed_set ? req.gen.ar_seed : req.gen.seed;
    for (int t = 0; t < st->n_takes; t++) {
        st->takes[(size_t) t].seed = take_seed0 + (uint64_t) t;
        if (req.stream) {
            st->takes[(size_t) t].stream = std::make_shared<MM3StreamQueue>();
        }
    }
    if (req.stream) {
        st->stream = st->takes[0].stream;  // alias, see MM3JobState::stream
    }
    st->seed         = req.gen.seed;
    st->max_frames   = req.max_frames;
    st->n_tokens     = req.n_tokens;
    st->instrumental = req.instrumental;
    mm3_job_state_put(job->id, st);

    fprintf(stderr, "[MM3-Job] %s created - %lld prompt tokens, %lld frames (%.1f s), seed %llu, %d steps, cfg %.2f%s\n",
            job->id.c_str(), (long long) req.n_tokens, (long long) req.max_frames, req.duration,
            (unsigned long long) req.gen.seed, req.gen.steps, (double) req.gen.cfg_flow,
            req.instrumental ? ", instrumental" : "");

    // Caption echo. The ACE side prints its CoT block ([LM-Phase2] CoT[0]) so an
    // operator can see what the model was actually handed; without an equivalent
    // here, a caption that arrived mangled — or never arrived — is invisible
    // until you listen to the result. What is printed is the CLEANED caption,
    // i.e. the text as it sits inside the assembled template after
    // mm3_clean_caption stripped markdown/bullets/rules, NOT the raw box
    // contents: the difference is exactly what a Structured Caption pasted from
    // a markdown-emitting tool loses. MM3_LOG_PROMPT=1 dumps the whole assembled
    // template (caption + lyric block + control tags) instead.
    if (std::getenv("MM3_LOG_PROMPT")) {
        fprintf(stderr, "[MM3-Job] %s prompt (%zu bytes, assembled):\n%s\n", job->id.c_str(), req.prompt.size(),
                req.prompt.c_str());
    } else {
        const std::string cap = mm3_clean_caption(req.caption);
        fprintf(stderr, "[MM3-Job] %s caption (%zu bytes in, %zu cleaned), lyrics %zu bytes:\n%s\n", job->id.c_str(),
                req.caption.size(), cap.size(), req.lyrics.size(), cap.c_str());
    }

    work_push([job, st, req]() mutable { mm3_synth_worker(job, st, std::move(req)); });

    yyjson_mut_doc * o    = yyjson_mut_doc_new(NULL);
    yyjson_mut_val * orot = yyjson_mut_obj(o);
    yyjson_mut_doc_set_root(o, orot);
    yyjson_mut_obj_add_strcpy(o, orot, "job_id", job->id.c_str());
    yyjson_mut_obj_add_strcpy(o, orot, "id", job->id.c_str());  // the ACE /synth spelling
    yyjson_mut_obj_add_uint(o, orot, "seed", req.gen.seed);
    // A uint64 seed does NOT survive a JSON number in a JavaScript client:
    // 18226392072674864222, ...223 and ...224 all parse to the same float64,
    // so three distinct takes report one seed and none of them can be
    // reproduced. The decimal string is the lossless spelling; `seed` stays
    // for every existing reader.
    yyjson_mut_obj_add_strcpy(o, orot, "seed_str", std::to_string(req.gen.seed).c_str());
    // The CLAMPED take count. The caller asked for something; this is what the
    // checkpoint's row budget actually allows, and therefore how many songs
    // and how many streams will exist.
    yyjson_mut_obj_add_int(o, orot, "takes", st->n_takes);
    // Echoed so a caller can prove the AR-side fields landed: ar_seed is the
    // RESOLVED value (equal to seed unless it was split), reuse_ar is what the
    // job will actually do a lookup with.
    yyjson_mut_obj_add_uint(o, orot, "ar_seed", req.gen.ar_seed_set ? req.gen.ar_seed : req.gen.seed);
    yyjson_mut_obj_add_bool(o, orot, "reuse_ar", req.reuse_ar);
    // Whether GET /mm3/stream will actually serve this job. Today it is simply
    // what was asked for — the serial pipeline can always emit windows as they
    // finish. It is echoed rather than assumed because the co-residency work
    // (sliding AR/flow pipeline) has a VRAM gate that CAN decline, and when it
    // does the caller must be told here rather than discovering it as a
    // silent absence of audio. Never a reason to fail a render.
    yyjson_mut_obj_add_bool(o, orot, "streaming", req.stream);
    yyjson_mut_obj_add_uint(o, orot, "max_frames", req.max_frames);
    yyjson_mut_obj_add_real(o, orot, "duration", req.duration);
    yyjson_mut_obj_add_uint(o, orot, "prompt_tokens", req.n_tokens);
    yyjson_mut_obj_add_uint(o, orot, "prompt_token_limit", MM3_MAX_PROMPT_TOKENS);
    yyjson_mut_obj_add_bool(o, orot, "instrumental", req.instrumental);
    yyjson_mut_obj_add_uint(o, orot, "steps", req.gen.steps);
    yyjson_mut_obj_add_real(o, orot, "cfg_flow", (double) req.gen.cfg_flow);
    yyjson_mut_obj_add_uint(o, orot, "flow_uncond_interval", (unsigned) req.gen.flow_uncond_interval);
    yyjson_mut_obj_add_uint(o, orot, "wav_bits", req.wav_bits);
    // Echo the sampler-plugin selection back. Absent from the response == the
    // native flow loop ran, which is the answer to "did my picks actually
    // reach the engine?" without reading the engine log.
    if (req.gen.plugins.any()) {
        yyjson_mut_val * pl = yyjson_mut_obj(o);
        yyjson_mut_obj_add_strcpy(o, pl, "solver", req.gen.plugins.solver.c_str());
        yyjson_mut_obj_add_strcpy(o, pl, "scheduler", req.gen.plugins.scheduler.c_str());
        yyjson_mut_obj_add_strcpy(o, pl, "guidance", req.gen.plugins.guidance.c_str());
        yyjson_mut_obj_add_real(o, pl, "shift", (double) req.gen.plugins.shift);
        yyjson_mut_obj_add_uint(o, pl, "n_params", req.gen.plugins.params.size());
        yyjson_mut_obj_add_val(o, orot, "sampler_plugins", pl);
    }
    char * json = yyjson_mut_write(o, 0, NULL);
    yyjson_mut_doc_free(o);
    res.set_content(json ? json : "{}", "application/json");
    if (json) {
        free(json);
    }
}

// ── POST /mm3/preflight ─────────────────────────────────────────────────────
//
// Dry run of the stage-1 VRAM fit for a /mm3/synth body: the same parse,
// tokenizer, take clamp, mm3_fit_inputs and mm3_vram_admit as the worker,
// against what is free now. Never loads, never queues. Answers
// {verdict, need_bytes, free_bytes, budget_bytes, detail}: free_bytes is the budget
// without unloading anything, budget_bytes after unloading the idle ACE modules
// (the worker evicts them) and the other families (Node frees those before every
// render: evictOtherFamilies). Verdicts as in mm3_preflight_verdict, plus
// "unknown" while the GPU worker runs a job.
// Differences from the worker: a saved plan (forced_frame_hiddens_file) is
// not read, and a merge-mode adapter's AR key needs a backend, so both are
// fitted as fresh plans. That can only over-report.
//
// g_mm3_preflight_others: the other families' idle VRAM (HeartMuLa, YuE2). Their
// globals come later in hot-step-server.cpp, which sets it before serving.
static uint64_t (*g_mm3_preflight_others)() = nullptr;

static void mm3_handle_preflight(const httplib::Request & hreq, httplib::Response & res) {
    auto answer = [&](const char * verdict, size_t need, size_t budget, size_t free_b, const std::string & detail) {
        yyjson_mut_doc * o = yyjson_mut_doc_new(NULL);
        yyjson_mut_val * r = yyjson_mut_obj(o);
        yyjson_mut_doc_set_root(o, r);
        yyjson_mut_obj_add_str(o, r, "verdict", verdict);
        yyjson_mut_obj_add_uint(o, r, "need_bytes", need);
        yyjson_mut_obj_add_uint(o, r, "budget_bytes", budget);
        yyjson_mut_obj_add_uint(o, r, "free_bytes", free_b);
        yyjson_mut_obj_add_strcpy(o, r, "detail", detail.c_str());
        char * json = yyjson_mut_write(o, 0, NULL);
        yyjson_mut_doc_free(o);
        res.set_content(json ? json : "{}", "application/json");
        free(json);
    };
    // Before the first g_mm3 read: select-model reprobes it under this mutex, and
    // the worker holds it for a whole MM3 job, so never wait on it here.
    std::unique_lock<std::mutex> lock(g_mm3_mutex, std::try_to_lock);
    if (g_work_busy || !lock.owns_lock()) {
        answer("unknown", 0, 0, 0, "the GPU is busy with another job");
        return;
    }
    if (!mm3_available(g_mm3)) {
        mm3_json_error(res, 501, "MiniMax-Music3 model files were not found (see GET /mm3/props)");
        return;
    }
    yyjson_doc * doc  = hreq.body.empty() ? nullptr : yyjson_read(hreq.body.data(), hreq.body.size(), 0);
    yyjson_val * root = doc ? yyjson_doc_get_root(doc) : nullptr;
    MM3SynthRequest req;
    std::string     err;
    const bool      parsed = root && yyjson_is_obj(root) && mm3_parse_synth_request(g_mm3, root, &req, &err);
    if (doc) {
        yyjson_doc_free(doc);
    }
    if (!parsed) {
        mm3_json_error(res, 400, err.empty() ? "body must be a JSON object" : err);
        return;
    }
    if (!mm3_request_tokenize(g_mm3, &g_mm3_tokenizer, &req, &err)) {
        mm3_json_error(res, 400, err);
        return;
    }
    const int          takes = mm3_clamp_takes(g_mm3.lm_cfg, req.takes, mm3_plan_rows(req));
    const MM3FitInputs in    = mm3_fit_inputs(req, req.dit_backend);
    auto slot_hit = [&](bool q8, int t) {
        if (!req.reuse_ar || t > 1 || (!req.lm_adapter.empty() && req.lm_adapter_mode == "merge")) {
            return false;
        }
        MM3SynthRequest r = req;
        r.lm_kv_q8        = q8 == in.q8_in ? req.lm_kv_q8 : true;
        return mm3_ar_slot_holds(mm3_ar_cache_key(g_mm3, r, ""));
    };
    // MM3_VRAM_BUDGET_GB stands in for the whole budget, as in the worker.
    const size_t others = in.env_gb > 0.0 || !g_mm3_preflight_others ? 0 : (size_t) g_mm3_preflight_others();
    const size_t budget = in.budget + others;
    const MM3AdmitResult adm = mm3_vram_admit(slot_hit, in.measured, budget, in.weights, in.kv_row, in.rows_take,
                                              takes, in.q8_in, in.can_q8, in.one_song);
    const size_t own = in.env_gb > 0.0 ? in.budget : in.budget - in.ace;
    const MM3Preflight v = mm3_preflight_verdict(adm, in.measured, in.q8_in, takes, own);
    const MM3VramFit & f = adm.fit;
    std::string detail;
    if (v == MM3Preflight::UNKNOWN) {
        detail = "no VRAM measurement on this device";
    } else if (v == MM3Preflight::REFUSED) {
        detail = "planning does not fit even with the planner cache at Q8_0";
    } else if (v == MM3Preflight::PASSES) {
        if (f.q8 != in.q8_in) detail = "planner cache at Q8_0";
        if (f.takes != takes) {
            detail += (detail.empty() ? "" : ", ") + std::string("ending candidates cut from ") + std::to_string(takes) +
                      " to " + std::to_string(f.takes);
        }
        if (detail.empty()) detail = "idle models of other backends are unloaded first";
    }
    if (adm.what == MM3Admit::HIT) {
        detail += (detail.empty() ? "" : "; ") + std::string("the plan is in the AR cache, so planning is skipped");
    }
    answer(mm3_preflight_str(v), f.need, budget, own, detail);
}

// ── GET /mm3/job?id=... ─────────────────────────────────────────────────────
//
// MM3-native progress. GET /job?id=... already gives coarse status plus the
// mapped ACE phase; this adds the real stage name ("ar" / "cond" / "flow" /
// "vocode" / "stitch"), the window index, the resolved seed, and — once the
// job is done — the run's shape and per-stage timings. Never takes
// g_mm3_mutex, so it answers instantly while a generation is running.
static void mm3_handle_job(const httplib::Request & hreq, httplib::Response & res) {
    if (!hreq.has_param("id")) {
        mm3_json_error(res, 400, "missing ?id=<job id>");
        return;
    }
    const std::string id = hreq.get_param_value("id");
    auto              st = mm3_job_state_get(id);
    if (!st) {
        mm3_json_error(res, 404, "no MM3 job with that id (it may have been evicted)");
        return;
    }
    auto job = job_find(id);

    // ── MM3 Plank retrieval: ?ar=1 returns the raw code blob ───────────────
    // Deliberately ahead of the state lock — this path touches only the job's
    // completed result, never the progress record, and the blob can be several
    // hundred kB. Layout is documented at the capture site in mm3_synth_worker.
    if (hreq.has_param("ar") && hreq.get_param_value("ar") == "1") {
        if (!job || job->status.load() != 1 || job->result_ar_codes.empty()) {
            mm3_json_error(res, 404,
                           "AR codes not available (job unfinished, get_ar_codes was not set, or none captured)");
            return;
        }
        res.set_content(job->result_ar_codes, "application/octet-stream");
        return;
    }

    std::lock_guard<std::mutex> lock(st->mtx);

    yyjson_mut_doc * o    = yyjson_mut_doc_new(NULL);
    yyjson_mut_val * orot = yyjson_mut_obj(o);
    yyjson_mut_doc_set_root(o, orot);
    yyjson_mut_obj_add_strcpy(o, orot, "id", id.c_str());
    yyjson_mut_obj_add_strcpy(o, orot, "status", job ? job_status_str(job->status.load()) : "unknown");
    yyjson_mut_obj_add_strcpy(o, orot, "phase", job ? job_phase_str(job->phase.load()) : "unknown");
    yyjson_mut_obj_add_strcpy(o, orot, "stage", st->stage.c_str());
    yyjson_mut_obj_add_int(o, orot, "window", st->window);
    yyjson_mut_obj_add_int(o, orot, "n_windows", st->n_windows);
    yyjson_mut_obj_add_int(o, orot, "step", st->step);
    yyjson_mut_obj_add_int(o, orot, "n_steps", st->n_steps);
    yyjson_mut_obj_add_uint(o, orot, "seed", st->seed);
    yyjson_mut_obj_add_strcpy(o, orot, "seed_str", std::to_string(st->seed).c_str());
    yyjson_mut_obj_add_int(o, orot, "max_frames", st->max_frames);
    yyjson_mut_obj_add_int(o, orot, "prompt_tokens", st->n_tokens);
    yyjson_mut_obj_add_bool(o, orot, "instrumental", st->instrumental);
    // AR cache: true means stage 1 was skipped entirely for this job. Reported
    // live (not only on the finished result) so a poller can say so while the
    // flow stage is still running.
    yyjson_mut_obj_add_bool(o, orot, "ar_cached", st->ar_cached);
    yyjson_mut_obj_add_bool(o, orot, "ar_from_file", st->ar_from_file);
    // Streaming: whether GET /mm3/stream can serve this job, and how much has
    // gone out so far. Reported live so a poller can distinguish "streaming is
    // on but the AR stage has not produced a window yet" from "not streaming".
    yyjson_mut_obj_add_bool(o, orot, "streaming", (bool) st->stream);
    // Whether windows were dispatched DURING planning. Decided on the worker
    // thread after the VRAM check, so it cannot be echoed at submit time.
    yyjson_mut_obj_add_bool(o, orot, "stream_interleaved", st->interleaved);
    if (st->stream) {
        yyjson_mut_obj_add_int(o, orot, "stream_chunks", st->stream->n_chunks.load());
        yyjson_mut_obj_add_real(o, orot, "stream_mb", (double) st->stream->bytes_total.load() / 1048576.0);
        yyjson_mut_obj_add_bool(o, orot, "stream_reader", st->stream->attached.load());
    }
    yyjson_mut_obj_add_int(o, orot, "evicted_modules", st->evicted_modules);
    yyjson_mut_obj_add_real(o, orot, "evicted_mb", (double) st->evicted_bytes / 1048576.0);
    yyjson_mut_obj_add_real(o, orot, "arbitrate_ms", st->arbitrate_ms);
    yyjson_mut_obj_add_real(o, orot, "warm_ms", st->warm_ms);
    if (!st->error.empty()) {
        yyjson_mut_obj_add_strcpy(o, orot, "error", st->error.c_str());
    }
    if (st->have_result) {
        yyjson_mut_val * rr = yyjson_mut_obj(o);
        yyjson_mut_obj_add_val(o, orot, "result", rr);
        yyjson_mut_obj_add_int(o, rr, "frames", st->frames);
        yyjson_mut_obj_add_int(o, rr, "n_samples", st->n_samples);
        yyjson_mut_obj_add_int(o, rr, "sample_rate", st->sample_rate);
        yyjson_mut_obj_add_int(o, rr, "channels", 2);
        yyjson_mut_obj_add_real(o, rr, "duration_sec", st->duration_s);
        yyjson_mut_obj_add_real(o, rr, "rms", st->rms);
        yyjson_mut_obj_add_real(o, rr, "peak", st->peak);
        yyjson_mut_obj_add_bool(o, rr, "eos", st->eos);
        yyjson_mut_obj_add_bool(o, rr, "has_nan", st->has_nan);
        // MM3 Plank: whether GET /mm3/job?id=<id>&ar=1 will return a blob.
        yyjson_mut_obj_add_bool(o, rr, "ar_codes_available", job && !job->result_ar_codes.empty());
        yyjson_mut_val * ms = yyjson_mut_obj(o);
        yyjson_mut_obj_add_val(o, rr, "ms", ms);
        yyjson_mut_obj_add_real(o, ms, "ar", st->ar_ms);
        yyjson_mut_obj_add_real(o, ms, "cond", st->cond_ms);
        yyjson_mut_obj_add_real(o, ms, "flow", st->flow_ms);
        yyjson_mut_obj_add_real(o, ms, "voc", st->voc_ms);
        yyjson_mut_obj_add_real(o, ms, "total", st->total_ms);
    }

    // Always reported, so a caller can tell a one-take render from an ensemble
    // without inspecting the request it sent.
    yyjson_mut_obj_add_int(o, orot, "takes", st->n_takes);
    // VRAM fit: the planner's KV type and candidates per round as run (0 until
    // the worker starts), and why, when the fit changed them.
    yyjson_mut_obj_add_strcpy(o, orot, "lm_kv_type", st->lm_kv_type.c_str());
    yyjson_mut_obj_add_int(o, orot, "fit_takes", st->fit_takes);
    if (!st->vram_note.empty()) {
        yyjson_mut_obj_add_strcpy(o, orot, "vram_note", st->vram_note.c_str());
    }
    // Natural-ending candidates: what was planned vs what survived. The
    // per-take array is emitted whenever candidates were in play, even for a
    // single survivor, so a client can read its seed and round.
    yyjson_mut_obj_add_bool(o, orot, "require_eos", st->require_eos);
    yyjson_mut_obj_add_int(o, orot, "eos_rounds_used", st->eos_rounds_used);
    yyjson_mut_obj_add_int(o, orot, "takes_planned", st->takes_planned);
    yyjson_mut_obj_add_int(o, orot, "takes_dropped", st->takes_dropped);
    yyjson_mut_obj_add_int(o, orot, "takes_capped", st->takes_capped);
    yyjson_mut_obj_add_int(o, orot, "takes_short", st->takes_short);
    yyjson_mut_obj_add_int(o, orot, "takes_rescued", st->takes_rescued);
    yyjson_mut_obj_add_bool(o, orot, "eos_fallback", st->eos_fallback);
    if (st->n_takes > 1 || st->require_eos) {
        yyjson_mut_val * arr = yyjson_mut_arr(o);
        for (int t = 0; t < (int) st->takes.size(); t++) {
            const MM3TakeOutput & to = st->takes[(size_t) t];
            yyjson_mut_val *      e  = yyjson_mut_obj(o);
            yyjson_mut_obj_add_int(o, e, "take", t);
            yyjson_mut_obj_add_uint(o, e, "seed", to.seed);
            // Lossless — see the note on the synth response. Without this the
            // three takes of an ensemble are indistinguishable by seed.
            yyjson_mut_obj_add_strcpy(o, e, "seed_str", std::to_string(to.seed).c_str());
            yyjson_mut_obj_add_int(o, e, "frames", to.frames);
            yyjson_mut_obj_add_real(o, e, "duration_s", to.duration_s);
            yyjson_mut_obj_add_bool(o, e, "eos", to.eos);
            yyjson_mut_obj_add_int(o, e, "round", to.round);
            yyjson_mut_obj_add_bool(o, e, "rescued", to.rescued);
            if (to.rescued) {
                yyjson_mut_obj_add_real(o, e, "handoff_cue_s", to.handoff_cue);
                yyjson_mut_obj_add_real(o, e, "handoff_eos_s", to.handoff_eos);
                yyjson_mut_obj_add_strcpy(o, e, "handoff_seed", std::to_string(to.handoff_seed).c_str());
            }
            yyjson_mut_obj_add_real(o, e, "rms", to.rms);
            yyjson_mut_obj_add_real(o, e, "peak", to.peak);
            // Take 0's audio comes from the shared GET /job?id=&result=1; the
            // rest from GET /mm3/take. Reported rather than implied so a client
            // does not have to special-case index 0 from memory.
            yyjson_mut_obj_add_bool(o, e, "audio_ready", t == 0 ? st->have_result : !to.wav.empty());
            yyjson_mut_obj_add_bool(o, e, "streaming", (bool) to.stream);
            yyjson_mut_arr_add_val(arr, e);
        }
        yyjson_mut_obj_add_val(o, orot, "take_detail", arr);
    }
    char * json = yyjson_mut_write(o, 0, NULL);
    yyjson_mut_doc_free(o);
    res.set_content(json ? json : "{}", "application/json");
    if (json) {
        free(json);
    }
}

// ── GET /mm3/stream?id=... ──────────────────────────────────────────────────
//
// The audio of a still-running job, as a chunked HTTP body of concatenated
// self-contained WAVs — the SAME transport POST /api/generate/storm/stream
// already uses, so the browser-side WAV extractor is shared rather than
// reinvented.
//
// Requires the job to have been submitted with `"stream": true`. Answers 409
// rather than 404 when it was not, because "this job exists but produces no
// stream" and "no such job" are different problems for a caller to handle.
//
// NEVER takes g_mm3_mutex. The generation it is streaming holds that lock for
// its whole run, so acquiring it here would deadlock the feature against
// itself — the same rule GET /mm3/job follows.
//
// One reader at a time PER TAKE. Chunks are CONSUMED as they are written, so a
// second reader on the same take would silently steal half the song from the
// first; a reconnect after a drop cannot resume for the same reason, and gets
// what is still queued.
//
// `?take=<n>` selects which song of an ensemble render to stream — the takes
// have their own queues and are decoded in lockstep, so K readers can be open
// at once and all advance together. Omitted means take 0, which is what a
// one-take render has always served.
static void mm3_handle_stream(const httplib::Request & hreq, httplib::Response & res) {
    if (!hreq.has_param("id")) {
        mm3_json_error(res, 400, "missing ?id=<job id>");
        return;
    }
    const std::string id = hreq.get_param_value("id");
    auto              st = mm3_job_state_get(id);
    if (!st) {
        mm3_json_error(res, 404, "no MM3 job with that id (it may have been evicted)");
        return;
    }
    int take = 0;
    if (hreq.has_param("take")) {
        take = atoi(hreq.get_param_value("take").c_str());
    }
    if (take < 0 || (size_t) take >= st->takes.size()) {
        mm3_json_error(res, 404,
                       "this job rendered " + std::to_string(st->takes.size()) + " take(s); no take " +
                           std::to_string(take));
        return;
    }
    auto q = st->takes[(size_t) take].stream;
    if (!q) {
        mm3_json_error(res, 409, "this job was not submitted with \"stream\": true");
        return;
    }
    {
        std::lock_guard<std::mutex> lock(q->mtx);
        if (q->abandoned) {
            mm3_json_error(res, 409, "the stream was dropped (nothing was reading it) - the render is unaffected");
            return;
        }
        if (q->attached.load()) {
            mm3_json_error(res, 409, "this job's stream already has a reader");
            return;
        }
        if (q->finished && q->chunks.empty()) {
            mm3_json_error(res, 409, "this job has already finished - fetch the WAV from GET /job?id=&result=1");
            return;
        }
        q->attached.store(true);
    }

    fprintf(stderr, "[MM3-Stream] %s: reader attached to take %d\n", id.c_str(), take);
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");  // stop any proxy from buffering the point of the feature
    res.set_chunked_content_provider(
        "audio/wav",
        [q](size_t, httplib::DataSink & sink) -> bool {
            std::unique_lock<std::mutex> lock(q->mtx);
            // A 1 s ceiling rather than an open wait: httplib re-enters the
            // provider in a loop and checks peer liveness between calls, so
            // returning empty-handed is how a dropped client gets noticed.
            q->cv.wait_for(lock, std::chrono::seconds(1),
                           [&] { return !q->chunks.empty() || q->finished || q->abandoned; });
            while (!q->chunks.empty()) {
                std::string c = std::move(q->chunks.front());
                q->chunks.pop_front();
                q->bytes_queued -= (int64_t) c.size();
                lock.unlock();
                // Never a zero-length write: DataSink reads that as done().
                if (c.empty() || !sink.write(c.data(), c.size())) {
                    return false;
                }
                lock.lock();
            }
            if (q->finished || q->abandoned) {
                lock.unlock();
                sink.done();
                return true;
            }
            return true;
        },
        [q](bool success) {
            q->attached.store(false);
            fprintf(stderr, "[MM3-Stream] reader detached (%s), %lld chunk(s) sent\n",
                    success ? "complete" : "disconnected", (long long) q->n_chunks.load());
        });
}

// ── GET /mm3/take?id=...&take=N ────────────────────────────────────────────
//
// The finished audio of one take of an ensemble render. Take 0 is ALSO served
// by the shared GET /job?id=&result=1 (it fills the upstream Job like any
// single-track render), so this exists for takes 1..K-1 — but it accepts 0 too,
// so a client can fetch every take through one uniform URL instead of
// special-casing the first.
//
// `&lrc=1` returns that take's LRC as text/plain; `&ar=1` its AR code blob.
// Never takes g_mm3_mutex, for the same reason GET /mm3/job does not.
static void mm3_handle_take(const httplib::Request & hreq, httplib::Response & res) {
    if (!hreq.has_param("id")) {
        mm3_json_error(res, 400, "missing ?id=<job id>");
        return;
    }
    const std::string id = hreq.get_param_value("id");
    auto              st = mm3_job_state_get(id);
    if (!st) {
        mm3_json_error(res, 404, "no MM3 job with that id (it may have been evicted)");
        return;
    }
    const int take = hreq.has_param("take") ? atoi(hreq.get_param_value("take").c_str()) : 0;
    if (take < 0 || (size_t) take >= st->takes.size()) {
        mm3_json_error(res, 404,
                       "this job rendered " + std::to_string(st->takes.size()) + " take(s); no take " +
                           std::to_string(take));
        return;
    }

    std::string wav, lrc, codes;
    bool        ready = false;
    {
        std::lock_guard<std::mutex> lock(st->mtx);
        const MM3TakeOutput &       to = st->takes[(size_t) take];
        ready                          = st->have_result;
        lrc                            = to.lrc;
        codes                          = to.ar_codes;
        wav                            = to.wav;
    }
    if (!ready) {
        mm3_json_error(res, 409, "this job has not finished yet");
        return;
    }
    // Take 0's bytes live on the upstream Job, not in the side table — one copy
    // of a multi-megabyte WAV, not two.
    if (take == 0) {
        auto job = job_find(id);
        if (!job || job->status.load() != 1) {
            mm3_json_error(res, 409, "this job has not finished yet");
            return;
        }
        wav   = job->result_body;
        codes = job->result_ar_codes;
    }

    if (hreq.has_param("lrc") && hreq.get_param_value("lrc") == "1") {
        if (lrc.empty()) {
            mm3_json_error(res, 404, "no LRC for this take");
            return;
        }
        res.set_content(lrc, "text/plain; charset=utf-8");
        return;
    }
    if (hreq.has_param("ar") && hreq.get_param_value("ar") == "1") {
        if (codes.empty()) {
            mm3_json_error(res, 404, "AR codes not available (get_ar_codes was not set, or none captured)");
            return;
        }
        res.set_content(codes, "application/octet-stream");
        return;
    }
    if (wav.empty()) {
        mm3_json_error(res, 404, "no audio for this take");
        return;
    }
    res.set_content(wav, "audio/wav");
}

// The second half of the hook. Called next to mm3_register_routes().
static void mm3_register_job_routes(httplib::Server & svr) {
    svr.Post("/mm3/synth", mm3_handle_synth);
    svr.Post("/mm3/preflight", mm3_handle_preflight);
    svr.Get("/mm3/take", mm3_handle_take);
    svr.Get("/mm3/job", mm3_handle_job);
    svr.Get("/mm3/stream", mm3_handle_stream);
}
