#pragma once
// dit-pause.h — pause / resume for `ace-train train-dit`, for checkpoint
// previews (2026-12-04).
//
// The DiT trainer owns the card (a ~15 GB F32 mirror, then a crop fitted to
// what is left), so a preview of the weights at step N cannot render beside
// it on most cards. The loop is the MM3 LM one (mm3-lm-resume.h, read its
// rationale): train -> --pause-at N -> write the current weights as a PEFT
// dir and this state -> exit 3 -> the server renders -> relaunch with
// --resume-state. That is only honest if the resume is EXACT, so the state is
// everything the epoch loop carries between optimizer windows:
//
//   * every optimizer parameter (LoRA / LoKr / DoRA m / HRA / artist token),
//     by name, and its moments (AdamW m+v, Muon m, Prodigy s + x0)
//   * opt_step / opt_iter and Prodigy's d, r
//   * the five RNG streams (order is re-derived from seed + epoch)
//   * the position: epoch, the next window's first song, the epoch's running
//     sums so far
//   * the epoch history the MA5, the best-export test and the milestone
//     ladder read, and what has been exported so far
//   * the RESOLVED crop, depth, batch and checkpoint split. The auto-fit
//     reads free VRAM, which differs after a render; a resumed segment that
//     re-fitted to a different crop would be a different run.
//
// The pause lands at a window boundary only: DoRA norms are refreshed per
// window and the gradient accumulators are zero there, so nothing in flight
// is lost. Single machine, host-endian, written and read by the same binary.

#include "train/dit-export.h"
#include "train/lm-common.h"
#include "train/lm-optim.h"
#include "train/mm3-lm-resume.h"  // mm3_rs_* binary helpers
#include "yyjson.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

static const char     DIT_PAUSE_MAGIC[8] = { 'D', 'I', 'T', 'P', 'A', 'U', 'S', 'E' };
static const uint32_t DIT_PAUSE_VERSION  = 1;

struct DitPauseState {
    // Fingerprint: a resume into a different run shape is refused.
    int32_t     seed = 0, n_samples = 0, n_params = 0, epochs = 0, total_steps = 0;
    std::string optimizer, adapter_type;

    // The resolved fit, adopted by the resumed segment instead of re-fitting.
    int32_t crop = 0, layers = 0, batch = 1, ckpt = 0;

    // Position: the NEXT window to run is (epoch, w0).
    int32_t epoch = 0, w0 = 0, global_step = 0, n_micro = 0;
    double  running = 0.0, running_raw = 0.0;
    float   last_lr = 0.0f, last_grad_norm = 0.0f, last_clip = 1.0f;

    uint64_t rng[5][4] = {};
    int32_t  opt_step = 0, opt_iter = 0;
    double   prodigy_d = 0.0, prodigy_r = 0.0;

    // Epoch-loop history.
    std::vector<double> ep_hist;
    double              ladder = 0.0;
    int32_t             ladder_seed = 0;
    int64_t             ep_ms_sum = 0;

    // DitTrainOutcome / DitTrainLog fields the loop has written so far.
    double      best_loss = -1.0, final_loss = -1.0, saved_ma5 = -1.0;
    int32_t     best_epoch = 0, saved_epoch = 0, epochs_run = 0, exported = 0, export_tensors = 0;
    std::string saved_reason;
    std::vector<DitEpochRec>     epochs_log;
    std::vector<DitMilestoneRec> milestones;
};

static inline std::string dit_pause_state_path(const std::string & out_dir) {
    return out_dir + "/pause-state.bin";
}

/** <out>/checkpoints/step-<N>: the weights at step N, for a preview. */
static inline std::string dit_checkpoint_dir(const std::string & out_dir, int step) {
    return out_dir + "/checkpoints/step-" + std::to_string(step);
}

/** Every tensor the state carries, in one list: parameters, then moments. */
static std::vector<ggml_tensor *> dit_pause_tensors(const LmOptim & opt) {
    std::vector<ggml_tensor *> v(opt.params.begin(), opt.params.end());
    for (size_t j = 0; j < opt.mom_m.size(); j++) {
        if (opt.mom_m[j]) v.push_back(opt.mom_m[j]);
        if (j < opt.mom_v.size() && opt.mom_v[j]) v.push_back(opt.mom_v[j]);
    }
    for (ggml_tensor * t : opt.pg_s) if (t) v.push_back(t);
    for (ggml_tensor * t : opt.pg_x0) if (t) v.push_back(t);
    return v;
}

static bool dit_pause_save(const std::string & path, const DitPauseState & st, const LmOptim & opt, std::string * err) {
    const std::string tmp = path + ".tmp";
    FILE *            f   = hs_fopen(tmp, "wb");
    if (!f) {
        *err = "cannot open " + tmp + " for writing";
        return false;
    }
    bool ok = fwrite(DIT_PAUSE_MAGIC, 1, sizeof(DIT_PAUSE_MAGIC), f) == sizeof(DIT_PAUSE_MAGIC);
    ok = ok && mm3_rs_w(f, DIT_PAUSE_VERSION);
    ok = ok && mm3_rs_w(f, st.seed) && mm3_rs_w(f, st.n_samples) && mm3_rs_w(f, st.n_params);
    ok = ok && mm3_rs_w(f, st.epochs) && mm3_rs_w(f, st.total_steps);
    ok = ok && mm3_rs_w_str(f, st.optimizer) && mm3_rs_w_str(f, st.adapter_type);
    ok = ok && mm3_rs_w(f, st.crop) && mm3_rs_w(f, st.layers) && mm3_rs_w(f, st.batch) && mm3_rs_w(f, st.ckpt);
    ok = ok && mm3_rs_w(f, st.epoch) && mm3_rs_w(f, st.w0) && mm3_rs_w(f, st.global_step) && mm3_rs_w(f, st.n_micro);
    ok = ok && mm3_rs_w(f, st.running) && mm3_rs_w(f, st.running_raw);
    ok = ok && mm3_rs_w(f, st.last_lr) && mm3_rs_w(f, st.last_grad_norm) && mm3_rs_w(f, st.last_clip);
    for (int r = 0; r < 5; r++) for (int i = 0; i < 4; i++) ok = ok && mm3_rs_w(f, st.rng[r][i]);
    ok = ok && mm3_rs_w(f, st.opt_step) && mm3_rs_w(f, st.opt_iter);
    ok = ok && mm3_rs_w(f, st.prodigy_d) && mm3_rs_w(f, st.prodigy_r);
    {
        const uint32_t n = (uint32_t) st.ep_hist.size();
        ok = ok && mm3_rs_w(f, n) && (n == 0 || fwrite(st.ep_hist.data(), sizeof(double), n, f) == n);
    }
    ok = ok && mm3_rs_w(f, st.ladder) && mm3_rs_w(f, st.ladder_seed) && mm3_rs_w(f, st.ep_ms_sum);
    ok = ok && mm3_rs_w(f, st.best_loss) && mm3_rs_w(f, st.final_loss) && mm3_rs_w(f, st.saved_ma5);
    ok = ok && mm3_rs_w(f, st.best_epoch) && mm3_rs_w(f, st.saved_epoch) && mm3_rs_w(f, st.epochs_run);
    ok = ok && mm3_rs_w(f, st.exported) && mm3_rs_w(f, st.export_tensors) && mm3_rs_w_str(f, st.saved_reason);
    {
        const uint32_t n = (uint32_t) st.epochs_log.size();
        ok = ok && mm3_rs_w(f, n);
        for (const DitEpochRec & e : st.epochs_log) {
            ok = ok && mm3_rs_w(f, e.epoch) && mm3_rs_w(f, e.loss) && mm3_rs_w(f, e.ma5) && mm3_rs_w(f, e.raw_loss)
                 && mm3_rs_w(f, e.lr) && mm3_rs_w(f, e.grad_norm) && mm3_rs_w(f, e.ms);
        }
    }
    {
        const uint32_t n = (uint32_t) st.milestones.size();
        ok = ok && mm3_rs_w(f, n);
        for (const DitMilestoneRec & m : st.milestones) {
            ok = ok && mm3_rs_w(f, m.loss) && mm3_rs_w(f, m.epoch) && mm3_rs_w_str(f, m.path);
        }
    }
    {
        const std::vector<ggml_tensor *> ts = dit_pause_tensors(opt);
        std::vector<uint8_t>             scratch;
        const uint32_t                   n = (uint32_t) ts.size();
        ok = ok && mm3_rs_w(f, n);
        for (size_t j = 0; ok && j < ts.size(); j++) ok = mm3_rs_write_tensor(f, ts[j], &scratch);
    }
    const uint32_t eof_marker = 0xD09EF00Du;
    ok = ok && mm3_rs_w(f, eof_marker);
    if (fclose(f) != 0) ok = false;
    if (!ok) {
        *err = "write failed (disk full?) — " + tmp;
        hs_remove(tmp);
        return false;
    }
    hs_remove(path);
    if (hs_rename(tmp, path) != 0) {
        *err = "cannot rename " + tmp + " into place";
        return false;
    }
    return true;
}

/** Read the header only (fingerprint + resolved fit), before the model loads,
 *  so the resumed segment can pin the fit. Tensors come later, in _load. */
static bool dit_pause_read_header(const std::string & path, DitPauseState * st, std::string * err) {
    FILE * f = hs_fopen(path, "rb");
    if (!f) {
        *err = "cannot open " + path;
        return false;
    }
    char     magic[sizeof(DIT_PAUSE_MAGIC)] = { 0 };
    uint32_t ver = 0;
    bool     ok  = fread(magic, 1, sizeof(magic), f) == sizeof(magic) && memcmp(magic, DIT_PAUSE_MAGIC, sizeof(magic)) == 0;
    if (!ok) {
        fclose(f);
        *err = path + " is not a train-dit pause state";
        return false;
    }
    if (!mm3_rs_r(f, &ver) || ver != DIT_PAUSE_VERSION) {
        fclose(f);
        *err = path + ": pause state version " + std::to_string(ver) + ", this build reads " +
               std::to_string(DIT_PAUSE_VERSION);
        return false;
    }
    ok = mm3_rs_r(f, &st->seed) && mm3_rs_r(f, &st->n_samples) && mm3_rs_r(f, &st->n_params);
    ok = ok && mm3_rs_r(f, &st->epochs) && mm3_rs_r(f, &st->total_steps);
    ok = ok && mm3_rs_r_str(f, &st->optimizer) && mm3_rs_r_str(f, &st->adapter_type);
    ok = ok && mm3_rs_r(f, &st->crop) && mm3_rs_r(f, &st->layers) && mm3_rs_r(f, &st->batch) && mm3_rs_r(f, &st->ckpt);
    fclose(f);
    if (!ok) *err = path + ": truncated pause-state header";
    return ok;
}

/** Restore a paused run. `st` arrives holding THIS run's fingerprint; it is
 *  compared, then replaced by the file's state. Tensors match by name and a
 *  partial restore is refused. */
static bool dit_pause_load(const std::string & path, DitPauseState * st, LmOptim & opt, std::string * err) {
    FILE * f = hs_fopen(path, "rb");
    if (!f) {
        *err = "cannot open " + path;
        return false;
    }
    auto fail = [&](const std::string & why) {
        *err = why;
        fclose(f);
        return false;
    };
    char     magic[sizeof(DIT_PAUSE_MAGIC)] = { 0 };
    uint32_t ver = 0;
    if (fread(magic, 1, sizeof(magic), f) != sizeof(magic) || memcmp(magic, DIT_PAUSE_MAGIC, sizeof(magic)) != 0 ||
        !mm3_rs_r(f, &ver) || ver != DIT_PAUSE_VERSION) {
        return fail(path + " is not a readable train-dit pause state");
    }
    DitPauseState in;
    bool          ok = mm3_rs_r(f, &in.seed) && mm3_rs_r(f, &in.n_samples) && mm3_rs_r(f, &in.n_params);
    ok = ok && mm3_rs_r(f, &in.epochs) && mm3_rs_r(f, &in.total_steps);
    ok = ok && mm3_rs_r_str(f, &in.optimizer) && mm3_rs_r_str(f, &in.adapter_type);
    ok = ok && mm3_rs_r(f, &in.crop) && mm3_rs_r(f, &in.layers) && mm3_rs_r(f, &in.batch) && mm3_rs_r(f, &in.ckpt);
    ok = ok && mm3_rs_r(f, &in.epoch) && mm3_rs_r(f, &in.w0) && mm3_rs_r(f, &in.global_step) && mm3_rs_r(f, &in.n_micro);
    ok = ok && mm3_rs_r(f, &in.running) && mm3_rs_r(f, &in.running_raw);
    ok = ok && mm3_rs_r(f, &in.last_lr) && mm3_rs_r(f, &in.last_grad_norm) && mm3_rs_r(f, &in.last_clip);
    for (int r = 0; r < 5; r++) for (int i = 0; i < 4; i++) ok = ok && mm3_rs_r(f, &in.rng[r][i]);
    ok = ok && mm3_rs_r(f, &in.opt_step) && mm3_rs_r(f, &in.opt_iter);
    ok = ok && mm3_rs_r(f, &in.prodigy_d) && mm3_rs_r(f, &in.prodigy_r);
    if (!ok) return fail(path + ": truncated pause-state header");
    {
        uint32_t n = 0;
        if (!mm3_rs_r(f, &n) || n > (1u << 20)) return fail("bad epoch history length");
        in.ep_hist.resize(n);
        if (n && fread(in.ep_hist.data(), sizeof(double), n, f) != n) return fail("truncated epoch history");
    }
    ok = mm3_rs_r(f, &in.ladder) && mm3_rs_r(f, &in.ladder_seed) && mm3_rs_r(f, &in.ep_ms_sum);
    ok = ok && mm3_rs_r(f, &in.best_loss) && mm3_rs_r(f, &in.final_loss) && mm3_rs_r(f, &in.saved_ma5);
    ok = ok && mm3_rs_r(f, &in.best_epoch) && mm3_rs_r(f, &in.saved_epoch) && mm3_rs_r(f, &in.epochs_run);
    ok = ok && mm3_rs_r(f, &in.exported) && mm3_rs_r(f, &in.export_tensors) && mm3_rs_r_str(f, &in.saved_reason);
    if (!ok) return fail(path + ": truncated run history");
    {
        uint32_t n = 0;
        if (!mm3_rs_r(f, &n) || n > (1u << 20)) return fail("bad epoch log length");
        in.epochs_log.resize(n);
        for (DitEpochRec & e : in.epochs_log) {
            if (!(mm3_rs_r(f, &e.epoch) && mm3_rs_r(f, &e.loss) && mm3_rs_r(f, &e.ma5) && mm3_rs_r(f, &e.raw_loss) &&
                  mm3_rs_r(f, &e.lr) && mm3_rs_r(f, &e.grad_norm) && mm3_rs_r(f, &e.ms))) {
                return fail("truncated epoch log");
            }
        }
    }
    {
        uint32_t n = 0;
        if (!mm3_rs_r(f, &n) || n > 4096) return fail("bad milestone count");
        in.milestones.resize(n);
        for (DitMilestoneRec & m : in.milestones) {
            if (!(mm3_rs_r(f, &m.loss) && mm3_rs_r(f, &m.epoch) && mm3_rs_r_str(f, &m.path))) {
                return fail("truncated milestone list");
            }
        }
    }
    if (in.seed != st->seed || in.n_samples != st->n_samples || in.n_params != st->n_params ||
        in.epochs != st->epochs || in.total_steps != st->total_steps || in.optimizer != st->optimizer ||
        in.adapter_type != st->adapter_type) {
        return fail("the pause state is from a different run (seed, songs, parameters, epochs, optimizer or adapter "
                    "type changed), so this would be a new run, not a resume");
    }
    std::unordered_map<std::string, ggml_tensor *> live;
    for (ggml_tensor * t : dit_pause_tensors(opt)) live[ggml_get_name(t)] = t;
    uint32_t n = 0;
    if (!mm3_rs_r(f, &n)) return fail("truncated tensor block header");
    std::vector<uint8_t> scratch;
    size_t               restored = 0;
    for (uint32_t i = 0; i < n; i++) {
        std::string name;
        uint64_t    bytes = 0;
        if (!mm3_rs_r_str(f, &name) || !mm3_rs_r(f, &bytes)) return fail("truncated tensor record");
        auto it = live.find(name);
        if (it == live.end()) return fail("pause state has tensor \"" + name + "\", this run does not");
        if (ggml_nbytes(it->second) != (size_t) bytes) return fail("tensor \"" + name + "\" changed size");
        scratch.resize((size_t) bytes);
        if (fread(scratch.data(), 1, (size_t) bytes, f) != (size_t) bytes) return fail("truncated data for \"" + name + "\"");
        ggml_backend_tensor_set(it->second, scratch.data(), 0, (size_t) bytes);
        restored++;
    }
    uint32_t eof_marker = 0;
    if (!mm3_rs_r(f, &eof_marker) || eof_marker != 0xD09EF00Du) return fail("pause state is truncated");
    if (restored != live.size() || restored != n) {
        return fail("restored " + std::to_string(restored) + " of " + std::to_string(live.size()) +
                    " tensors — a partial resume is not a resume");
    }
    fclose(f);
    *st = in;
    return true;
}

/** Live pacing (--params-file): {"rev":N,"pause_at":S,"checkpoint_every":C}.
 *  Re-read between windows; a rev no newer than `*rev` is ignored, and an
 *  unreadable file leaves the pacing as it was. */
static void dit_read_params_file(const std::string & file, int * rev, int * pause_at, int * checkpoint_every) {
    if (file.empty()) return;
    yyjson_doc * doc = yyjson_read_file(file.c_str(), 0, NULL, NULL);
    if (!doc) return;
    yyjson_val * root = yyjson_doc_get_root(doc);
    yyjson_val * r    = yyjson_obj_get(root, "rev");
    if (yyjson_is_int(r) && (int) yyjson_get_int(r) > *rev) {
        *rev            = (int) yyjson_get_int(r);
        yyjson_val * pa = yyjson_obj_get(root, "pause_at");
        yyjson_val * ce = yyjson_obj_get(root, "checkpoint_every");
        if (yyjson_is_int(pa) && yyjson_get_int(pa) >= 0) *pause_at = (int) yyjson_get_int(pa);
        if (yyjson_is_int(ce) && yyjson_get_int(ce) >= 0) *checkpoint_every = (int) yyjson_get_int(ce);
        fprintf(stderr, "[train-dit] live pacing rev %d: pause at %d, checkpoint every %d\n", *rev, *pause_at,
                *checkpoint_every);
    }
    yyjson_doc_free(doc);
}
