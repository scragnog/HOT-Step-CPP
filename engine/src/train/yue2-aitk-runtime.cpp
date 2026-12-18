// lm-common.h (pulled in through yue2-aitk-joint-step.h -> lm-optim.h)
// forward-declares jl(); the ace-train CLI defines it against its own --jsonl
// stream. This standalone runtime streams its own event() lines and the lm_*
// log helpers are never called on this path, so a stub keeps the include
// chain self-contained for the kernels translation unit.
static void jl(const char * fmt, ...) { (void) fmt; }

#include "yue2-aitk-runtime.h"
#include "yue2-aitk-dataset.h"
#include "yue2-aitk-sha256.h"
#include "yue2-aitk-sampler.h"
#include "yue2-aitk-joint-step.h"
#include "yue2-aitk-resume.h"
#include "yue2-aitk-planner-best.h"
#include "yue2-aitk-embedding-dequant.h"
#include "yue2-aitk-fixture-replay.h"
// ace-train.cpp already compiles the minimp3 implementation through
// yue2-preprocess-run.h; include only its declarations here so this archive
// member does not define a second copy of the decoder.
#define AUDIO_IO_MP3DEC_IMPL
#include "vendor/minimp3/minimp3.h"
#include "yue2-aitk-audio.h"
#include "../yue2/yue2-lm-name.h"

#include <cstring>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <unordered_set>
#include <algorithm>
#include <cctype>
#include <chrono>
#include "yyjson.h"

namespace {
volatile std::sig_atomic_t g_cancel = 0;
void on_sigint(int) { g_cancel = 1; }

bool fail(std::string * error, const char * message) {
    if (error) *error = message;
    return false;
}

// --audio-loss lifetime: VAE weights + decoder twin on the joint backend, and
// a schedule for the frozen decoder/STFT backward graph.
struct AudioState {
    Yue2Model            vae;
    Yue2AudioLoss        al;
    Yue2AlRefCache       refc;
    ggml_backend_t       cpu   = nullptr;
    ggml_backend_sched_t sched = nullptr;
    bool                 loaded = false;
    bool                 al_ready = false;
    ~AudioState() {
        if (sched) ggml_backend_sched_free(sched);
        if (al_ready) yue2_al_free(&al);
        if (loaded) { vae.backend_ref = false; yue2_unload(&vae); }
        if (cpu) ggml_backend_free(cpu);
    }
};

bool fresh_output(const std::filesystem::path & path, std::string * error) {
    std::error_code ec;
    if (path.empty() || std::filesystem::exists(path, ec) || ec)
        return fail(error, "joint-train output must be a new directory");
    return true;
}
void event(const char * stage, int step = -1) { std::cout << "{\"stage\":\"" << stage << "\"" << (step >= 0 ? ",\"step\":" + std::to_string(step) : "") << "}\n" << std::flush; }
// Live interval edits (GH #307). The server rewrites --params-file while the
// run trains; an unchanged mtime costs one stat, so this runs every step. A
// file that does not parse is retried next step (it may be mid-write); a bad
// value is logged and skipped; unknown keys are ignored. Only a revision newer
// than --params-rev applies: older ones are already in the arguments, and an
// edit made after the server built them, before startup, still lands.
struct ParamsWatch { std::filesystem::file_time_type seen{}, bad{}; std::int64_t rev = 0; };
void poll_params(yue2_aitk_runtime::Config & config, ParamsWatch & watch) {
    if (config.params_file.empty()) return;
    std::error_code ec;
    const auto path = std::filesystem::u8path(config.params_file);
    const auto mtime = std::filesystem::last_write_time(path, ec);
    if (ec || mtime == watch.seen) return;
    std::ifstream in(path, std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    yyjson_doc * doc = yyjson_read(text.data(), text.size(), 0);
    yyjson_val * root = yyjson_doc_get_root(doc);
    if (!yyjson_is_obj(root)) {
        if (mtime != watch.bad) std::fprintf(stderr, "[yue2-aitk] %s is not a JSON object; retrying next step\n", config.params_file.c_str());
        watch.bad = mtime; yyjson_doc_free(doc); return;
    }
    watch.seen = mtime;
    yyjson_val * rev = yyjson_obj_get(root, "rev");
    if (!yyjson_is_uint(rev) || (std::int64_t) yyjson_get_uint(rev) <= watch.rev) { yyjson_doc_free(doc); return; }
    watch.rev = (std::int64_t) yyjson_get_uint(rev);
    const auto apply = [&](const char * key, std::int32_t * field, std::int32_t lo) {
        yyjson_val * v = yyjson_obj_get(root, key);
        if (!v) return;
        if (!yyjson_is_uint(v) || yyjson_get_uint(v) < (std::uint64_t) lo || yyjson_get_uint(v) > (std::uint64_t) config.steps) {
            std::fprintf(stderr, "[yue2-aitk] params: %s must be an integer from %d to %d; skipped\n", key, lo, config.steps);
            return;
        }
        const auto value = (std::int32_t) yyjson_get_uint(v);
        if (value != *field) std::fprintf(stderr, "[yue2-aitk] params: %s %d -> %d\n", key, *field, value);
        *field = value;
    };
    apply("save_every", &config.save_every, 1);
    apply("pause_at", &config.pause_at, 0);
    yyjson_doc_free(doc);
}
std::string lower_hash(std::string value) {
    for (char & c : value) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return value;
}

// Checkpoint weight file name, <trigger>_yue2_joint_<half>_step<N>.safetensors,
// so a file copied out of its run folder still says what it is. The trigger is
// cleaned the way the server names the run folder (yue2AitkRuns.ts).
std::string joint_weight_name(const std::string & trigger, const char * half, int step) {
    std::string name;
    for (char c : trigger) {
        const bool keep = std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '_' || c == '-';
        if (keep) name += c; else if (name.empty() || name.back() != '_') name += '_';
    }
    while (!name.empty() && (name.front() == '.' || name.front() == '_')) name.erase(0, 1);
    if (name.size() > 48) name.resize(48);
    while (!name.empty() && (name.back() == '.' || name.back() == '_')) name.pop_back();
    return (name.empty() ? "" : name + "_") + "yue2_joint_" + half + "_step" + std::to_string(step) + ".safetensors";
}

struct ResumePlan { yue2_aitk::ResumeRecord record; std::vector<size_t> order; size_t cursor = 0; int completed = 0; std::string sampler; };
bool str_field(yyjson_val * v, std::string * out) { if (!yyjson_is_str(v) || yyjson_get_len(v) != std::strlen(yyjson_get_str(v))) return false; out->assign(yyjson_get_str(v), yyjson_get_len(v)); return true; }
// LmOptim scalars that travel in the metadata JSON rather than the binary
// record: the bias-correction counter and Prodigy's adaptive d / r.
struct ResumeBinding {
    int opt_iter = -1;
    double prodigy_d = -1.0;
    double prodigy_r = -1.0;
    // The stop windows' recent values. Without them every preview resume
    // restarted the windows empty, so no target stop could fire for the first
    // window's worth of steps of each segment: up to 20 steps of overshoot.
    std::vector<double> kl_history, loss_history;
    // Step at which the planner was frozen (--nar-extra-steps); -1 = live.
    int planner_frozen_at = -1;
    // Spike guard state: recent applied gradient norms and recent skip steps.
    std::vector<double> gnorm_history, spike_steps;
    // Reconstruction meter at each checkpoint since the planner froze.
    std::vector<double> recon_history;
    // The last KL rung a checkpoint was written for (--kl-checkpoint-every);
    // the next segment continues from the rung after it.
    double kl_mark_last = 0.0;
    // Planner refinement: the step the planner was unfrozen at (warmup counts
    // from it) and the adaptive rate multiplier.
    int unfrozen_at = -1;
    double rung_lr_mult = 1.0;
    // wsd: the step its decay tail started at; -1 = on the plateau.
    int lr_decaying_from = -1;
    // Held-out planner gate (--planner-gate-every) and why the planner froze:
    // kl, planner_ce or manual (empty in records written before reasons).
    yue2_aitk_runtime::PlannerGate gate;
    std::string frozen_reason;
    // The gate's best planner was written back at the freeze, from this step:
    // the held planner is the best one (GH #346). -1 = frozen where it stood.
    int planner_restored_from = -1;
};
// Steps in the KL trend fit. Kept in step with Yue2AitkTrainCard's chart.
constexpr int kKlTrendWindow = 30;
// A least-squares line through `v`, read at its last point.
double trend_at_end(const std::vector<double> & v) {
    const double n = (double) v.size(), xm = (n - 1.0) / 2.0;
    double ym = 0.0; for (double y : v) ym += y; ym /= n;
    double sxy = 0.0, sxx = 0.0;
    for (size_t i = 0; i < v.size(); ++i) { const double dx = (double) i - xm; sxy += dx * (v[i] - ym); sxx += dx * dx; }
    return ym + (sxx > 0.0 ? sxy / sxx : 0.0) * (n - 1.0 - xm);
}
// The same least-squares line's slope, per step.
double trend_slope(const std::vector<double> & v) {
    const double n = (double) v.size(), xm = (n - 1.0) / 2.0;
    double ym = 0.0; for (double y : v) ym += y; ym /= n;
    double sxy = 0.0, sxx = 0.0;
    for (size_t i = 0; i < v.size(); ++i) { const double dx = (double) i - xm; sxy += dx * (v[i] - ym); sxx += dx * dx; }
    return sxx > 0.0 ? sxy / sxx : 0.0;
}
bool parse_resume_meta(const std::string & text, const std::string & checkpoint, const std::string & dataset, const std::string & source,
                       uint64_t seed, int cuda_index, size_t item_count, ResumePlan * plan, std::string * error,
                       float * cursor_weight, bool cursor_explicit,
                       const yue2_aitk_runtime::Config & config, ResumeBinding * binding) {
    yyjson_doc * doc = yyjson_read(text.data(), text.size(), 0); if (!doc) return fail(error, "resume metadata is invalid JSON");
    struct Guard { yyjson_doc * d; ~Guard() { yyjson_doc_free(d); } } guard{doc}; yyjson_val * root = yyjson_doc_get_root(doc);
    if (!yyjson_is_obj(root) || !yue2_aitk::dataset_detail::unique_keys(root)) return fail(error, "resume metadata object is malformed");
    auto * cursor_value=yyjson_obj_get(root,"cursor_weight");
    const float saved_cursor=cursor_value?float(yyjson_get_num(cursor_value)):0.0f;
    if((cursor_value&&!yyjson_is_num(cursor_value)) || !std::isfinite(saved_cursor) || saved_cursor<0 || saved_cursor>10 ||
       (cursor_explicit&&*cursor_weight!=saved_cursor)) return fail(error,"resume lyric timing configuration mismatch");
    *cursor_weight=saved_cursor;
    std::string recipe, cp, ds, sm, sampler;
    // Records written before the optimizer fields existed default to the
    // legacy constants (AdamW8bit, rank 32, alpha 32), so an old record still
    // resumes a default-shaped run.
    std::string rec_optimizer="adamw"; int rec_rank=32; float rec_alpha=32.0f;
    if(yyjson_val * v=yyjson_obj_get(root,"optimizer")) { if(!str_field(v,&rec_optimizer)) return fail(error,"resume optimizer field is malformed"); }
    if(yyjson_val * v=yyjson_obj_get(root,"rank")) { if(!yyjson_is_int(v)) return fail(error,"resume rank field is malformed"); rec_rank=int(yyjson_get_sint(v)); }
    if(yyjson_val * v=yyjson_obj_get(root,"alpha")) { if(!yyjson_is_num(v) || !std::isfinite(float(yyjson_get_num(v)))) return fail(error,"resume alpha field is malformed"); rec_alpha=float(yyjson_get_num(v)); }
    if(rec_optimizer!=config.optimizer || rec_rank!=config.rank || rec_alpha!=config.alpha) {
        return fail(error,"resume optimizer, rank or alpha mismatch; start a new run");
    }
    // Records written before LoKr existed carry no adapter_type: they are LoRA.
    std::string rec_adapter="lora"; int rec_lokr_dim=0, rec_lokr_factor=0;
    if(yyjson_val * v=yyjson_obj_get(root,"adapter_type")) { if(!str_field(v,&rec_adapter)) return fail(error,"resume adapter_type field is malformed"); }
    if(yyjson_val * v=yyjson_obj_get(root,"lokr_dim")) { if(!yyjson_is_int(v)) return fail(error,"resume lokr_dim field is malformed"); rec_lokr_dim=int(yyjson_get_sint(v)); }
    if(yyjson_val * v=yyjson_obj_get(root,"lokr_factor")) { if(!yyjson_is_int(v)) return fail(error,"resume lokr_factor field is malformed"); rec_lokr_factor=int(yyjson_get_sint(v)); }
    if(rec_adapter!=config.adapter_type || (config.adapter_type=="lokr" && (rec_lokr_dim!=config.lokr_dim || rec_lokr_factor!=config.lokr_factor))) {
        return fail(error,"resume adapter type or LoKr shape mismatch; start a new run");
    }
    // Same rule as the optimizer name: a modifier changes the update rule, so
    // a run resumed under a different one is a different experiment.
    bool rec_cautious=false;
    if(yyjson_val * v=yyjson_obj_get(root,"cautious")) { if(!yyjson_is_bool(v)) return fail(error,"resume cautious field is malformed"); rec_cautious=yyjson_get_bool(v); }
    if(rec_cautious!=config.cautious) return fail(error,"resume optimizer modifier (cautious) mismatch; start a new run");
    // Schedule knobs that only reshape the run from here on: note, don't refuse.
    { yyjson_val * v=yyjson_obj_get(root,"lr"); if(v&&yyjson_is_num(v)&&double(yyjson_get_num(v))!=double(config.lr)) std::fprintf(stderr,"[yue2-aitk] resume note: lr changed from %.9g to %.9g; the run continues with the new value\n", double(yyjson_get_num(v)), (double)config.lr); }
    { yyjson_val * v=yyjson_obj_get(root,"warmup"); if(v&&yyjson_is_int(v)&&int(yyjson_get_sint(v))!=config.warmup) std::fprintf(stderr,"[yue2-aitk] resume note: warmup changed from %d to %d; the run continues with the new value\n", int(yyjson_get_sint(v)), config.warmup); }
    { std::string was="cosine"; if(yyjson_val * v=yyjson_obj_get(root,"lr_schedule")) str_field(v,&was); if(was!=config.lr_schedule) std::fprintf(stderr,"[yue2-aitk] resume note: lr schedule changed from %s to %s; the run continues with the new one\n", was.c_str(), config.lr_schedule.c_str()); }
    { yyjson_val * v=yyjson_obj_get(root,"weight_decay"); if(v&&yyjson_is_num(v)&&double(yyjson_get_num(v))!=double(config.weight_decay)) std::fprintf(stderr,"[yue2-aitk] resume note: weight-decay changed from %.9g to %.9g; the run continues with the new value\n", double(yyjson_get_num(v)), (double)config.weight_decay); }
    // Base-matched knobs. Records without them are runs at the defaults. The
    // betas shape the moments and ar_targets defines the objective, so a
    // change refuses; the loss weight and accumulation only reshape the run.
    { float b1=0.9f, b2=0.999f;
      if(yyjson_val * v=yyjson_obj_get(root,"beta1")) { if(!yyjson_is_num(v)) return fail(error,"resume beta1 field is malformed"); b1=float(yyjson_get_num(v)); }
      if(yyjson_val * v=yyjson_obj_get(root,"beta2")) { if(!yyjson_is_num(v)) return fail(error,"resume beta2 field is malformed"); b2=float(yyjson_get_num(v)); }
      if(b1!=config.beta1 || b2!=config.beta2) return fail(error,"resume Adam betas mismatch; start a new run"); }
    { float eps=0.0f; if(yyjson_val * v=yyjson_obj_get(root,"adam_eps")) { if(!yyjson_is_num(v)) return fail(error,"resume adam_eps field is malformed"); eps=float(yyjson_get_num(v)); }
      if(eps!=config.adam_eps) return fail(error,"resume --adam-eps mismatch; start a new run"); }
    { std::string was="tuned"; if(yyjson_val * v=yyjson_obj_get(root,"ar_targets")) str_field(v,&was); if(was!=config.ar_targets) return fail(error,"resume ar_targets mismatch; start a new run"); }
    { yyjson_val * v=yyjson_obj_get(root,"ar_loss_weight"); const double was=v&&yyjson_is_num(v)?yyjson_get_num(v):1.0; if(was!=double(config.ar_loss_weight)) std::fprintf(stderr,"[yue2-aitk] resume note: ar-loss-weight changed from %.9g to %.9g; the run continues with the new value\n", was, (double)config.ar_loss_weight); }
    { yyjson_val * v=yyjson_obj_get(root,"grad_accum"); const int was=v&&yyjson_is_int(v)?int(yyjson_get_sint(v)):1; if(was!=config.grad_accum) std::fprintf(stderr,"[yue2-aitk] resume note: grad-accum changed from %d to %d; the run continues with the new value\n", was, config.grad_accum); }
    yyjson_val * vrecipe=yyjson_obj_get(root,"recipe"), *vcp=yyjson_obj_get(root,"checkpoint_sha256"), *vds=yyjson_obj_get(root,"dataset_sha256"), *vsm=yyjson_obj_get(root,"source_manifest_sha256"), *vseed=yyjson_obj_get(root,"seed"), *vdev=yyjson_obj_get(root,"cuda_index"), *vstep=yyjson_obj_get(root,"completed_step"), *vcursor=yyjson_obj_get(root,"order_cursor"), *vorder=yyjson_obj_get(root,"order"), *vsampler=yyjson_obj_get(root,"sampler_state");
    if (!str_field(vrecipe,&recipe) || recipe!="yue2-aitk-runtime-v1" || !str_field(vcp,&cp) || cp!=checkpoint || !str_field(vds,&ds) || ds!=dataset || !str_field(vsm,&sm) || sm!=source || !yyjson_is_uint(vseed) || yyjson_get_uint(vseed)!=seed || !yyjson_is_int(vdev) || yyjson_get_sint(vdev)!=cuda_index || !yyjson_is_int(vstep) || yyjson_get_sint(vstep)<0 || yyjson_get_sint(vstep)>INT_MAX || !yyjson_is_uint(vcursor) || !yyjson_is_arr(vorder) || !str_field(vsampler,&sampler)) return fail(error,"resume metadata binding mismatch");
    std::vector<size_t> saved_holdout;
    if (yyjson_val * split = yyjson_obj_get(root, "holdout_items")) {
        if (!yyjson_is_arr(split)) return fail(error, "resume hold-out split is malformed");
        size_t i = 0, max = 0; yyjson_val * x = nullptr;
        yyjson_arr_foreach(split, i, max, x) {
            if (!yyjson_is_uint(x) || yyjson_get_uint(x) >= item_count) return fail(error, "resume hold-out split is malformed");
            saved_holdout.push_back(static_cast<size_t>(yyjson_get_uint(x)));
        }
    }
    plan->completed=static_cast<int>(yyjson_get_sint(vstep)); plan->cursor=static_cast<size_t>(yyjson_get_uint(vcursor)); plan->sampler=std::move(sampler); plan->order.clear(); std::unordered_set<size_t> seen; size_t i=0,max=0; yyjson_val * x=nullptr; yyjson_arr_foreach(vorder,i,max,x) { if(!yyjson_is_uint(x) || yyjson_get_uint(x)>=item_count || !seen.insert(static_cast<size_t>(yyjson_get_uint(x))).second) return fail(error,"resume order is not a permutation"); plan->order.push_back(static_cast<size_t>(yyjson_get_uint(x))); }
    if (!yue2_aitk_runtime::detail::validate_resume_order(item_count, config.holdout_items, saved_holdout,
                                                       plan->order, yyjson_get_uint(vcursor), error)) return false;
    if (binding) {
        auto history=[&](const char * key, std::vector<double> * out) {
            yyjson_val * a=yyjson_obj_get(root,key); if(!yyjson_is_arr(a)) return;
            size_t hi=0, hmax=0; yyjson_val * hv=nullptr;
            yyjson_arr_foreach(a,hi,hmax,hv) if(yyjson_is_num(hv) && std::isfinite(yyjson_get_num(hv))) out->push_back(yyjson_get_num(hv));
        };
        history("kl_history",&binding->kl_history); history("loss_history",&binding->loss_history);
        history("gnorm_history",&binding->gnorm_history); history("spike_steps",&binding->spike_steps);
        history("recon_history",&binding->recon_history);
        if(yyjson_val * v=yyjson_obj_get(root,"kl_mark_last")) { if(yyjson_is_num(v) && std::isfinite(yyjson_get_num(v))) binding->kl_mark_last=yyjson_get_num(v); }
        if(yyjson_val * v=yyjson_obj_get(root,"unfrozen_at")) { if(yyjson_is_int(v) && yyjson_get_sint(v)>=0) binding->unfrozen_at=int(yyjson_get_sint(v)); }
        if(yyjson_val * v=yyjson_obj_get(root,"lr_decaying_from")) { if(yyjson_is_int(v) && yyjson_get_sint(v)>=0) binding->lr_decaying_from=int(yyjson_get_sint(v)); }
        if(yyjson_val * v=yyjson_obj_get(root,"rung_lr_mult")) { if(yyjson_is_num(v) && std::isfinite(yyjson_get_num(v)) && yyjson_get_num(v)>0) binding->rung_lr_mult=yyjson_get_num(v); }
        if(yyjson_val * v=yyjson_obj_get(root,"planner_frozen_at")) {
            if(!yyjson_is_int(v) || yyjson_get_sint(v)<0 || yyjson_get_sint(v)>plan->completed) return fail(error,"resume planner_frozen_at field is malformed");
            binding->planner_frozen_at=int(yyjson_get_sint(v));
        }
        if(yyjson_val * v=yyjson_obj_get(root,"planner_frozen_reason")) { if(!str_field(v,&binding->frozen_reason)) return fail(error,"resume planner_frozen_reason field is malformed"); }
        if(yyjson_val * v=yyjson_obj_get(root,"planner_restored_from")) {
            if(!yyjson_is_int(v) || yyjson_get_sint(v)<0 || yyjson_get_sint(v)>plan->completed) return fail(error,"resume planner_restored_from field is malformed");
            binding->planner_restored_from=int(yyjson_get_sint(v));
        }
    }
    // The gate's settings bind the run like the split does: a resumed segment
    // must reach the verdict a continuous run would, so they cannot change.
    // Scoring a checkpoint (--eval-adapted, --meter-only) trains nothing.
    if (!config.eval_adapted && !config.meter_only) {
        yyjson_val * g=yyjson_obj_get(root,"planner_gate");
        if((g!=nullptr)!=(config.planner_gate_every>0)) return fail(error,"resume planner gate mismatch: pass the same --planner-gate-* flags as the run started with");
        if(g) {
            yyjson_val * every=yyjson_obj_get(g,"every"), * floor=yyjson_obj_get(g,"min_epochs"), * patience=yyjson_obj_get(g,"patience"), * eps=yyjson_obj_get(g,"epsilon"),
                       * eseed=yyjson_obj_get(g,"eval_seed"), * ewin=yyjson_obj_get(g,"eval_window"), * draws=yyjson_obj_get(g,"draws"),
                       * best=yyjson_obj_get(g,"best"), * best_step=yyjson_obj_get(g,"best_step"), * stale=yyjson_obj_get(g,"stale");
            const uint64_t eval_seed=config.eval_seed_set?config.eval_seed:seed;
            if(!yyjson_is_obj(g) || !yyjson_is_int(every) || !yyjson_is_int(floor) || !yyjson_is_int(patience) || !yyjson_is_num(eps) || !yyjson_is_uint(eseed) ||
               !yyjson_is_int(ewin) || !yyjson_is_int(draws) || yyjson_get_sint(draws)<0 ||
               !yyjson_is_int(best_step) || !yyjson_is_int(stale) || yyjson_get_sint(stale)<0 || yyjson_get_sint(best_step)<-1 || yyjson_get_sint(best_step)>plan->completed ||
               (yyjson_get_sint(best_step)>=0)!=(best!=nullptr) || (best && (!yyjson_is_num(best) || !std::isfinite(yyjson_get_num(best)))))
                return fail(error,"resume planner gate state is malformed");
            if(yyjson_get_sint(every)!=config.planner_gate_every || yyjson_get_sint(floor)!=config.planner_gate_min_epochs || yyjson_get_sint(patience)!=config.planner_gate_patience ||
               float(yyjson_get_num(eps))!=config.planner_gate_epsilon || yyjson_get_uint(eseed)!=eval_seed || yyjson_get_sint(ewin)!=yue2_aitk_runtime::PlannerGate::eval_window(config))
                return fail(error,"resume planner gate mismatch: pass the same --planner-gate-* flags, --eval-seed and evaluation window (--eval-nar-window, else --nar-crop-frames) as the run started with");
            if(binding) {
                if(best) binding->gate.best=yyjson_get_num(best);
                binding->gate.best_step=int(yyjson_get_sint(best_step)); binding->gate.stale=int(yyjson_get_sint(stale));
                binding->gate.draws=yyjson_get_sint(draws);
            }
        }
    }
    if (config.optimizer!="adamw" && binding) {
        yyjson_val * vopt=yyjson_obj_get(root,"opt_iter");
        if(!vopt || !yyjson_is_int(vopt) || yyjson_get_sint(vopt)<0) return fail(error,"resume record is missing the optimizer iteration counter");
        binding->opt_iter=int(yyjson_get_sint(vopt));
        if (config.optimizer=="prodigy") {
            yyjson_val * vd=yyjson_obj_get(root,"prodigy_d"), *vr=yyjson_obj_get(root,"prodigy_r");
            if(!vd || !yyjson_is_num(vd) || !std::isfinite(double(yyjson_get_num(vd))) || double(yyjson_get_num(vd))<=0.0 ||
               !vr || !yyjson_is_num(vr) || !std::isfinite(double(yyjson_get_num(vr)))) return fail(error,"resume record is missing Prodigy state");
            binding->prodigy_d=double(yyjson_get_num(vd)); binding->prodigy_r=double(yyjson_get_num(vr));
        }
    }
    return true;
}
std::string make_resume_meta(const std::string & cp, const std::string & ds, const std::string & sm, uint64_t seed, int device, int completed, size_t cursor, const std::vector<size_t> & order, const std::string & sampler, float cursor_weight,
                             const yue2_aitk_runtime::Config & config, int opt_iter, double prodigy_d, double prodigy_r,
                             const std::vector<double> & kl_history, const std::vector<double> & loss_history, int planner_frozen_at,
                             const std::vector<double> & gnorm_history, const std::vector<double> & spike_steps,
                             const std::vector<double> & recon_history = {}, double kl_mark_last = 0.0, int unfrozen_at = -1, double rung_lr_mult = 1.0, int lr_decaying_from = -1,
                             const yue2_aitk_runtime::PlannerGate & gate = {}, const std::string & frozen_reason = {}, int planner_restored_from = -1) {
    yyjson_mut_doc * doc=yyjson_mut_doc_new(nullptr);
    if (!doc) return {};
    yyjson_mut_val * root=yyjson_mut_obj(doc), * arr=yyjson_mut_arr(doc);
    if (!root || !arr) { yyjson_mut_doc_free(doc); return {}; }
    yyjson_mut_doc_set_root(doc,root);
    yyjson_mut_val * split = yyjson_mut_arr(doc);
    if (!split) { yyjson_mut_doc_free(doc); return {}; }
    for (size_t k : config.holdout_items) yyjson_mut_arr_add_uint(doc, split, k);
    yyjson_mut_obj_add_val(doc, root, "holdout_items", split);
    if(cursor_weight>0) yyjson_mut_obj_add_real(doc,root,"cursor_weight",cursor_weight);
    yyjson_mut_obj_add_strcpy(doc,root,"recipe","yue2-aitk-runtime-v1"); yyjson_mut_obj_add_strcpy(doc,root,"checkpoint_sha256",cp.c_str()); yyjson_mut_obj_add_strcpy(doc,root,"dataset_sha256",ds.c_str()); yyjson_mut_obj_add_strcpy(doc,root,"source_manifest_sha256",sm.c_str()); yyjson_mut_obj_add_uint(doc,root,"seed",seed); yyjson_mut_obj_add_int(doc,root,"cuda_index",device); yyjson_mut_obj_add_int(doc,root,"completed_step",completed); yyjson_mut_obj_add_uint(doc,root,"order_cursor",cursor); for(size_t x:order) yyjson_mut_arr_add_uint(doc,arr,x); yyjson_mut_obj_add_val(doc,root,"order",arr); yyjson_mut_obj_add_strcpy(doc,root,"sampler_state",sampler.c_str());
    yyjson_mut_obj_add_strcpy(doc,root,"optimizer",config.optimizer.c_str()); yyjson_mut_obj_add_int(doc,root,"rank",config.rank); yyjson_mut_obj_add_real(doc,root,"alpha",config.alpha); yyjson_mut_obj_add_real(doc,root,"lr",config.lr); yyjson_mut_obj_add_int(doc,root,"warmup",config.warmup); yyjson_mut_obj_add_real(doc,root,"weight_decay",config.weight_decay); yyjson_mut_obj_add_real(doc,root,"prodigy_d0",config.prodigy_d0); yyjson_mut_obj_add_real(doc,root,"muon_lr_scale",config.muon_lr_scale); yyjson_mut_obj_add_int(doc,root,"muon_ns_steps",config.muon_ns_steps);
    // Only LoKr records carry these keys, so a LoRA record is byte-identical
    // to one written before LoKr existed (the reader defaults to lora).
    if (config.adapter_type=="lokr") { yyjson_mut_obj_add_strcpy(doc,root,"adapter_type","lokr"); yyjson_mut_obj_add_int(doc,root,"lokr_dim",config.lokr_dim); yyjson_mut_obj_add_int(doc,root,"lokr_factor",config.lokr_factor); }
    else if (config.adapter_type=="dora") yyjson_mut_obj_add_strcpy(doc,root,"adapter_type","dora");
    if (config.cautious) yyjson_mut_obj_add_bool(doc,root,"cautious",true);
    yyjson_mut_obj_add_real(doc,root,"kl_weight",config.kl_weight); yyjson_mut_obj_add_real(doc,root,"abc_dropout",config.abc_dropout); yyjson_mut_obj_add_real(doc,root,"caption_dropout",config.caption_dropout); yyjson_mut_obj_add_real(doc,root,"planner_lr_scale",config.planner_lr_scale); yyjson_mut_obj_add_real(doc,root,"target_kl",config.target_kl);
    // Only runs with a target stop carry these, so other records are unchanged.
    for (auto [key, hist] : { std::pair<const char *, const std::vector<double> *>{"kl_history",&kl_history}, {"loss_history",&loss_history} }) {
        if (hist->empty()) continue;
        yyjson_mut_val * a=yyjson_mut_arr(doc); for(double v:*hist) yyjson_mut_arr_add_real(doc,a,v); yyjson_mut_obj_add_val(doc,root,key,a);
    }
    if (config.target_kl_mode!="mean") yyjson_mut_obj_add_strcpy(doc,root,"target_kl_mode",config.target_kl_mode.c_str());
    // Base-matched knobs: written only off their defaults, so every earlier
    // record and every tuned run's record stays byte-identical.
    if (config.ar_loss_weight!=1.0f) yyjson_mut_obj_add_real(doc,root,"ar_loss_weight",config.ar_loss_weight);
    if (config.beta1!=0.9f) yyjson_mut_obj_add_real(doc,root,"beta1",config.beta1);
    if (config.beta2!=0.999f) yyjson_mut_obj_add_real(doc,root,"beta2",config.beta2);
    if (config.adam_eps>0.0f) yyjson_mut_obj_add_real(doc,root,"adam_eps",config.adam_eps);
    if (config.ar_targets!="tuned") yyjson_mut_obj_add_strcpy(doc,root,"ar_targets",config.ar_targets.c_str());
    if (config.grad_accum!=1) yyjson_mut_obj_add_int(doc,root,"grad_accum",config.grad_accum);
    if (config.text_dropout>0.0f) yyjson_mut_obj_add_real(doc,root,"text_dropout",config.text_dropout);
    if (config.lyric_dropout>0.0f) yyjson_mut_obj_add_real(doc,root,"lyric_dropout",config.lyric_dropout);
    if (config.uncond_dropout>0.0f) yyjson_mut_obj_add_real(doc,root,"uncond_dropout",config.uncond_dropout);
    if (config.nar_lr_scale!=1.0f) yyjson_mut_obj_add_real(doc,root,"nar_lr_scale",config.nar_lr_scale);  // absent = 1.0, keeps old records byte-identical
    if (planner_frozen_at>=0) { yyjson_mut_obj_add_int(doc,root,"planner_frozen_at",planner_frozen_at); yyjson_mut_obj_add_int(doc,root,"nar_extra_steps",config.nar_extra_steps); }
    if (planner_frozen_at>=0 && !frozen_reason.empty()) yyjson_mut_obj_add_strcpy(doc,root,"planner_frozen_reason",frozen_reason.c_str());
    if (planner_frozen_at>=0 && planner_restored_from>=0) yyjson_mut_obj_add_int(doc,root,"planner_restored_from",planner_restored_from);
    // Only gated runs carry this, so other records are unchanged. No best
    // until the first reading (JSON has no infinity).
    if (config.planner_gate_every>0) {
        yyjson_mut_val * g=yyjson_mut_obj(doc);
        yyjson_mut_obj_add_int(doc,g,"every",config.planner_gate_every); yyjson_mut_obj_add_int(doc,g,"min_epochs",config.planner_gate_min_epochs);
        yyjson_mut_obj_add_int(doc,g,"patience",config.planner_gate_patience); yyjson_mut_obj_add_real(doc,g,"epsilon",config.planner_gate_epsilon);
        yyjson_mut_obj_add_uint(doc,g,"eval_seed",config.eval_seed_set?config.eval_seed:seed);
        yyjson_mut_obj_add_int(doc,g,"eval_window",yue2_aitk_runtime::PlannerGate::eval_window(config)); yyjson_mut_obj_add_int(doc,g,"draws",gate.draws);
        if (gate.best_step>=0) yyjson_mut_obj_add_real(doc,g,"best",gate.best);
        yyjson_mut_obj_add_int(doc,g,"best_step",gate.best_step); yyjson_mut_obj_add_int(doc,g,"stale",gate.stale);
        yyjson_mut_obj_add_val(doc,root,"planner_gate",g);
    }
    // Only guarded runs carry these, so other records are unchanged.
    if (config.spike_factor > 0.0f) for (auto [key, hist] : { std::pair<const char *, const std::vector<double> *>{"gnorm_history",&gnorm_history}, {"spike_steps",&spike_steps} }) {
        yyjson_mut_val * a=yyjson_mut_arr(doc); for(double v:*hist) yyjson_mut_arr_add_real(doc,a,v); yyjson_mut_obj_add_val(doc,root,key,a);
    }
    if (!recon_history.empty()) { yyjson_mut_val * a=yyjson_mut_arr(doc); for(double v:recon_history) yyjson_mut_arr_add_real(doc,a,v); yyjson_mut_obj_add_val(doc,root,"recon_history",a); }
    if (kl_mark_last > 0.0) yyjson_mut_obj_add_real(doc,root,"kl_mark_last",kl_mark_last);
    // Only non-default schedules carry these, so cosine records are unchanged.
    if (config.lr_schedule!="cosine") yyjson_mut_obj_add_strcpy(doc,root,"lr_schedule",config.lr_schedule.c_str());
    if (lr_decaying_from >= 0) yyjson_mut_obj_add_int(doc,root,"lr_decaying_from",lr_decaying_from);
    if (unfrozen_at >= 0) { yyjson_mut_obj_add_int(doc,root,"unfrozen_at",unfrozen_at); yyjson_mut_obj_add_real(doc,root,"rung_lr_mult",rung_lr_mult); }
    if (config.optimizer!="adamw") {
        yyjson_mut_obj_add_int(doc,root,"opt_iter",opt_iter);
        if (config.optimizer=="prodigy") {
            yyjson_mut_obj_add_real(doc,root,"prodigy_d",prodigy_d);
            yyjson_mut_obj_add_real(doc,root,"prodigy_r",prodigy_r);
        }
    }
    size_t n=0; char * raw=yyjson_mut_write(doc,0,&n); std::string out=raw?std::string(raw,n):std::string(); std::free(raw); yyjson_mut_doc_free(doc); return out;
}
}

namespace yue2_aitk_runtime {

void yue2_aitk_install_sigint_handler() { std::signal(SIGINT, on_sigint); }
bool yue2_aitk_cancel_requested() { return g_cancel != 0; }
void yue2_aitk_clear_cancel() { g_cancel = 0; }

static int run_impl(Config config, std::string * error) {
    ParamsWatch params_watch;
    params_watch.rev = config.params_rev;
    if (!fresh_output(std::filesystem::u8path(config.output), error)) return 1;
    if (config.seed > UINT32_MAX) { fail(error, "native-v1 runtime seed must fit uint32_t"); return 1; }
    if (config.steps <= 0 || config.save_every <= 0 || config.cuda_index < 0 || config.cuda_index > 127) { fail(error, "invalid runtime configuration"); return 1; }
    const bool cuda_device = config.device_name.rfind("CUDA", 0) == 0;
    if (!YUE2_AITK_CUDA_RUNTIME && cuda_device) { fail(error, "this build has no CUDA backend; pass --device Vulkan0, MTL0 or CPU"); return 1; }
    if (!cuda_device && config.optimizer == "adamw") {
        // The 8-bit AdamW is a CUDA kernel; LmOptim's AdamW is the same update
        // with full-precision moments, built from ggml ops.
        std::fprintf(stderr, "[yue2-aitk] --optimizer adamw is the CUDA 8-bit kernel; running LmOptim AdamW (adamw-lm) on %s\n",
                     config.device_name.c_str());
        config.optimizer = "adamw-lm";
    }
    if (config.rank < 1 || config.rank > 65536 || !std::isfinite(config.alpha) || config.alpha <= 0.0f || config.alpha > 1e6f ||
        (config.optimizer != "adamw" && config.optimizer != "adamw-lm" && config.optimizer != "prodigy" && config.optimizer != "muon") ||
        !std::isfinite(config.lr) || config.lr <= 0.0f ||
        config.warmup < 0 || config.warmup > config.steps ||
        !std::isfinite(config.weight_decay) || config.weight_decay < 0.0f ||
        !std::isfinite(config.prodigy_d0) || config.prodigy_d0 <= 0.0f ||
        !std::isfinite(config.muon_lr_scale) || config.muon_lr_scale <= 0.0f ||
        config.muon_ns_steps < 1 || config.muon_ns_steps > 20 ||
        !std::isfinite(config.target_loss) || config.target_loss < 0.0f ||
        !std::isfinite(config.target_kl) || config.target_kl < 0.0f ||
        config.target_loss_window < 1 ||
        !std::isfinite(config.kl_weight) || config.kl_weight < 0.0f ||
        !std::isfinite(config.abc_dropout) || config.abc_dropout < 0.0f || config.abc_dropout > 1.0f ||
        !std::isfinite(config.caption_dropout) || config.caption_dropout < 0.0f || config.caption_dropout > 1.0f ||
        !std::isfinite(config.planner_lr_scale) || config.planner_lr_scale <= 0.0f ||
        !std::isfinite(config.nar_lr_scale) || config.nar_lr_scale <= 0.0f || config.nar_extra_steps < 0) {
        fail(error, "invalid runtime configuration"); return 1;
    }
    if (config.nar_extra_steps > 0 && !(config.target_kl > 0.0f) && config.planner_gate_every <= 0) {
        fail(error, "--nar-extra-steps needs --target-kl or --planner-gate-every: what freezes the planner"); return 1;
    }
    if (!validate_planner_gate(config, error)) return 1;
    if (!std::isfinite(config.ar_loss_weight) || config.ar_loss_weight <= 0.0f || config.ar_loss_weight > 10.0f ||
        !std::isfinite(config.beta1) || config.beta1 < 0.0f || config.beta1 >= 1.0f ||
        !std::isfinite(config.beta2) || config.beta2 < 0.0f || config.beta2 >= 1.0f ||
        (config.ar_targets != "tuned" && config.ar_targets != "base") || config.grad_accum < 1 || config.grad_accum > 256) {
        fail(error, "invalid runtime configuration"); return 1;
    }
    if (config.grad_accum > 1 && config.cursor_weight > 0.0f) {
        // The cursor head's gradient is formed by its own kernel, which the
        // accumulation path does not sum; nothing that accumulates uses it.
        fail(error, "--grad-accum above 1 needs --cursor-weight 0"); return 1;
    }
    if (config.ar_crop_frames > 0 && config.cursor_weight > 0.0f) {
        // The cursor binds lyric columns to every frame of the song; a
        // truncated planner sequence no longer has them all.
        fail(error, "--ar-crop-frames needs --cursor-weight 0"); return 1;
    }
    const bool base_targets = config.ar_targets == "base";
    const float condition_dropout = config.text_dropout + config.lyric_dropout + config.uncond_dropout;
    if (!std::isfinite(config.text_dropout) || config.text_dropout < 0.0f || !std::isfinite(config.lyric_dropout) || config.lyric_dropout < 0.0f ||
        !std::isfinite(config.uncond_dropout) || config.uncond_dropout < 0.0f || condition_dropout > 1.0f) {
        fail(error, "--text-dropout, --lyric-dropout and --both-dropout must be nonnegative and sum to at most 1"); return 1;
    }
    if (condition_dropout > 0.0f && config.caption_dropout > 0.0f) {
        fail(error, "--caption-dropout and the condition dropouts (--text-dropout / --lyric-dropout / --both-dropout) are two recipes for the same prompt slot; use one"); return 1;
    }
    if (condition_dropout > 0.0f && config.cursor_weight > 0.0f) {
        // The dropped-prompt variants carry no cursor bindings (their lyric
        // columns move or vanish); the base-matched recipe runs without timing.
        fail(error, "the condition dropouts need --cursor-weight 0"); return 1;
    }
    if (config.optimizer == "muon" && (config.planner_lr_scale != 1.0f || config.nar_lr_scale != 1.0f)) {
        // Muon's update is bucketed by shape and scaled once per bucket
        // (lm-optim.h), so lr_mul would apply to the AdamW-ruled parameters
        // only — a HALF-honoured split is worse than a refused one.
        fail(error, "--planner-lr-scale / --nar-lr-scale are not supported with --optimizer muon"); return 1;
    }
    if (config.adam_eps > 0.0f && config.optimizer != "adamw-lm" && config.optimizer != "muon") {
        // The 8-bit kernel keeps its own eps (1e-6) and Prodigy its own; a
        // flag they would ignore is refused instead.
        fail(error, "--adam-eps needs the LmOptim AdamW rule: --optimizer adamw-lm or muon"); return 1;
    }
    if (config.lr_schedule != "cosine" && config.optimizer == "adamw") {
        // The native AdamW8bit branch has always been flat after warmup; a
        // schedule it would silently ignore is refused instead.
        fail(error, "--lr-schedule needs an LmOptim optimizer: --optimizer adamw-lm, prodigy or muon"); return 1;
    }
    if (config.cautious && config.optimizer == "adamw") {
        fail(error, "--cautious needs an LmOptim optimizer: --optimizer adamw-lm, prodigy or muon (the native AdamW8bit kernel has no update tensor to mask)"); return 1;
    }
    const bool lokr = config.adapter_type == "lokr";
    const bool dora = config.adapter_type == "dora";
    if (!lokr && !dora && config.adapter_type != "lora") { fail(error, "invalid runtime configuration"); return 1; }
    if (lokr) {
        if (config.lokr_dim < 1 || config.lokr_dim > 65536 || config.lokr_factor < 1 || config.lokr_factor > 65536) {
            fail(error, "--lokr-dim and --lokr-factor must be within [1, 65536]"); return 1;
        }
        // LyCORIS convention: alpha == dim is scale 1. Resolved here so the
        // resume record and the export carry the number actually trained with.
        if (!config.alpha_explicit) config.alpha = (float) config.lokr_dim;
    }
    event("preflight");
    yue2_aitk::Dataset dataset;
    if (!yue2_aitk::read_dataset(config.dataset, &dataset, error)) return 1;
    if (config.caption_dropout > 0.0f) {
        // Refuse up front rather than at the first draw, a model load later:
        // a dataset prepared before the trigger-only prefixes existed cannot
        // train with caption dropout and must be re-prepared.
        for (const auto & item : dataset.items) {
            if (!item.prompt.has_nocap()) { fail(error, "--caption-dropout needs trigger-only prefixes for every item; this dataset was prepared before they existed — re-run preparation"); return 1; }
            if (config.cursor_weight > 0.0f && item.prompt.cursor.present && !item.prompt.cursor.instrumental && item.prompt.cursor.enabled && !item.prompt.cursor.has_nocap()) {
                fail(error, "--caption-dropout with lyric timing needs trigger-only cursor bindings; re-run preparation"); return 1;
            }
        }
        std::fprintf(stderr, "[yue2-aitk] caption dropout %.2f: trigger-only style on that share of steps\n", (double) config.caption_dropout);
    }
    if (condition_dropout > 0.0f) {
        for (const auto & item : dataset.items)
            if (!item.prompt.has_condition_variants()) { fail(error, "the condition dropouts need text/lyric/unconditional prefixes for every item; this dataset was prepared before they existed — re-run preparation"); return 1; }
        std::fprintf(stderr, "[yue2-aitk] condition dropout: text %.2f, lyrics %.2f, both %.2f of steps\n",
                     (double) config.text_dropout, (double) config.lyric_dropout, (double) config.uncond_dropout);
    }
    if (config.ar_loss_weight != 1.0f || config.beta1 != 0.9f || config.beta2 != 0.999f || base_targets || config.grad_accum > 1)
        std::fprintf(stderr, "[yue2-aitk] base-matched knobs: ar-loss-weight %.3g, betas (%.3g, %.4g), ar-targets %s, grad-accum %d\n",
                     (double) config.ar_loss_weight, (double) config.beta1, (double) config.beta2, config.ar_targets.c_str(), config.grad_accum);
    yue2_aitk::sha256::digest checkpoint_hash, dataset_hash;
    if (!yue2_aitk::sha256::file(std::filesystem::u8path(config.checkpoint), checkpoint_hash, error)) return 1;
    // Any base trains on the same prepared dataset: preparation records a base
    // checkpoint as provenance but computes nothing from it (codes, latents
    // and prompts come from the tokenizer and the VAE). The resume record
    // still binds the run to this file's hash.
    const bool gguf_base = std::filesystem::u8path(config.checkpoint).extension() == ".gguf";
    if (checkpoint_hash.hex() != lower_hash(dataset.base_sha256))
        std::fprintf(stderr, "[yue2-aitk] base differs from the one the dataset was prepared beside (provenance only)\n");
    if (!yue2_aitk::sha256::file(std::filesystem::u8path(config.dataset), dataset_hash, error)) return 1;
    const auto source_copy = std::filesystem::u8path(config.dataset).parent_path() / "source-manifest.json";
    yue2_aitk::sha256::digest source_hash;
    if (!yue2_aitk::sha256::file(source_copy, source_hash, error)) return 1;
    if (source_hash.hex() != lower_hash(dataset.source_manifest_sha256)) { fail(error, "dataset source-manifest.json SHA-256 does not match source_manifest_sha256"); return 1; }
    // The cache's tokenizer pairing (yue2-tokenize's codec_ids_companion). Codes
    // from a tokenizer that renders without the companion (WannabeTokenizer)
    // train without it, and the adapter says so for the renderer.
    std::string codec_tokenizer;
    bool        companion_off = false;
    std::unordered_map<std::string, yue2_aitk::audio::Source> audio_sources;
    if (yyjson_doc * sm = yyjson_read_file(source_copy.u8string().c_str(), 0, nullptr, nullptr)) {
        yyjson_val * r  = yyjson_doc_get_root(sm);
        yyjson_val * cc = yyjson_obj_get(r, "codec_ids_companion");
        yyjson_val * tk = yyjson_obj_get(r, "codec_ids_tokenizer");
        companion_off   = cc && yyjson_is_bool(cc) && !yyjson_get_bool(cc);
        if (tk && yyjson_is_str(tk)) codec_tokenizer = yyjson_get_str(tk);
        if (config.audio_loss > 0.0f || config.audio_check)
            yue2_aitk::audio::parse_sources(r, source_copy.parent_path(), &audio_sources);
        yyjson_doc_free(sm);
    }
    if (config.audio_loss > 0.0f || config.audio_check) {
        if (audio_sources.empty()) { fail(error, "audio-loss: source-manifest.json has no resolvable sources[]"); return 1; }
        for (const auto & item : dataset.items) {
            const auto it = audio_sources.find(item.id);
            if (it == audio_sources.end()) { fail(error, ("audio-loss: no source audio for item: " + item.id).c_str()); return 1; }
            if (!it->second.has_gain || !std::filesystem::is_regular_file(std::filesystem::u8path(it->second.path))) {
                fail(error, ("audio-loss: source audio missing or has no loudness gain: " + it->second.path).c_str());
                return 1;
            }
        }
    }
    if (companion_off && !config.companion.empty()) {
        std::fprintf(stderr, "[yue2-aitk] codes from %s render without the companion: --companion ignored\n", codec_tokenizer.c_str());
        config.companion.clear();
    }
    // The companion was trained on the base model's decoder, and the renderer
    // skips it on every fine-tune (yue2_apply_companion). Training a fine-tune
    // over it would fit the adapter to a decoder it never renders with.
    const std::string base_variant = yue2_lm_variant(yue2_lm_type_of(config.checkpoint));
    if (!base_variant.empty() && !config.companion.empty()) {
        std::fprintf(stderr, "[yue2-aitk] fine-tune base (variant %s) renders without the companion: --companion ignored\n", base_variant.c_str());
        config.companion.clear();
    }
    // What a render needs to know about this adapter travels in its own
    // header: the CoT modes it trained (an item with a lead sheet trains full
    // unless --abc-dropout drops every one; off comes from the dropout or an
    // item without a sheet) and the server's style norms.
    std::vector<std::pair<std::string, std::string>> adapter_meta;
    {
        bool with_abc = false, without_abc = false;
        for (const auto & item : dataset.items) (item.prompt.abc_ids.empty() ? without_abc : with_abc) = true;
        std::string cot;
        if (without_abc || config.abc_dropout > 0.0f) cot = "off";
        if (with_abc && config.abc_dropout < 1.0f) cot += cot.empty() ? "full" : ",full";
        if (!cot.empty()) adapter_meta.push_back({"cot", cot});
        if (!config.style_norms.empty()) adapter_meta.push_back({"style_norms", config.style_norms});
        if (!dataset.trigger.empty()) adapter_meta.push_back({"style_template", dataset.style_template});
        // The LM it trained on, as the NAR and AR trainers record it: the
        // renderer reads its variant from this name (yue2_lm_type_of) and
        // re-bases an adapter it believes came from another variant.
        adapter_meta.push_back({"base_sha", config.checkpoint});
        if (companion_off) {
            adapter_meta.push_back({"decoder_companion", "off"});  // yue2_adapter_wants_companion
            adapter_meta.push_back({"codec_tokenizer", codec_tokenizer});
        } else if (!base_variant.empty()) {
            // Trained without it, so a re-based render on the base model goes without it too.
            adapter_meta.push_back({"decoder_companion", "off"});
        }
    }
    yue2_aitk::Yue2NativeSampler sampler(config.seed);
    std::vector<size_t> order;
    if (!detail::training_order(dataset.items.size(), config.holdout_items, &order, error)) return 1;
    size_t cursor = 0; int completed = 0;
    float cursor_weight=config.cursor_weight;
    if(!std::isfinite(cursor_weight)||cursor_weight<0||cursor_weight>10) { fail(error,"invalid lyric timing weight"); return 1; }
    ResumePlan resume_plan;
    ResumeBinding resume_binding;
    if (!config.resume.empty()) {
        if (!yue2_aitk::yue2_aitk_read_resume(config.resume.c_str(), &resume_plan.record)) { fail(error, "cannot read resume record"); return 1; }
        if (!parse_resume_meta(resume_plan.record.runner_metadata, checkpoint_hash.hex(), dataset_hash.hex(), source_hash.hex(), config.seed, config.cuda_index, dataset.items.size(), &resume_plan, error,&cursor_weight,config.cursor_weight_explicit,config,&resume_binding)) return 1;
        if (resume_plan.completed > config.steps || resume_plan.completed > INT_MAX || resume_plan.record.state.step != resume_plan.completed) { fail(error, "resume completed step is invalid"); return 1; }
        if (!sampler.import_rng_state(resume_plan.sampler)) { fail(error, "resume sampler state is invalid"); return 1; }
        if (resume_binding.planner_frozen_at >= 0 && config.nar_extra_steps <= 0 && !config.unfreeze_planner) { fail(error, "this run's planner is frozen; resume it with --nar-extra-steps (or --unfreeze-planner)"); return 1; }
        if (config.freeze_planner_now && config.nar_extra_steps <= 0) { fail(error, "--freeze-planner-now needs --nar-extra-steps (the decoder's budget after the freeze)"); return 1; }
        order = resume_plan.order; cursor = resume_plan.cursor; completed = resume_plan.completed;
    } else if (config.freeze_planner_now) {
        fail(error, "--freeze-planner-now needs --resume: it freezes the checkpoint's planner"); return 1;
    }
    if (config.resume.empty() && !config.freeze_planner_now) { sampler.rng().shuffle(order); }
    if(cursor_weight>0) for(const auto & item:dataset.items) {
        const auto & binding=item.prompt.cursor;
        // present && !enabled && !instrumental = lyrical but untimed: allowed,
        // it simply contributes no timing loss.
        if(!binding.present || (!binding.instrumental && binding.enabled &&
           (binding.L<=0 || binding.full_frame_ranges.size()!=item.song.semantic_tokens.size() ||
            binding.off_frame_ranges.size()!=item.song.semantic_tokens.size()))) {
            if(error)*error="lyric timing requires valid alignment for track "+item.id+"; prepare with alignment or use --cursor-weight 0";
            return 1;
        }
    }
    if (config.pause_at < 0 || config.pause_at > config.steps ||
        (config.pause_at > 0 && config.pause_at <= completed)) {
        fail(error, "pause boundary must be after the resumed step and within total steps"); return 1;
    }
    // TF32 for the F32 GEMMs that remain in bf16 mode (quantized bases, the
    // companion decoder): the BF16 products already round harder than TF32.
    // strict-f32 keeps strict FP32. cuBLAS ignores TF32 below sm_80 and other
    // backends never read the variable. An inherited NVIDIA_TF32_OVERRIDE=0
    // still wins, which is how an A/B turns it off.
    if (yue2_aitk_graph::strict_f32()) {
#ifdef _WIN32
        if (_putenv_s("NVIDIA_TF32_OVERRIDE", "0") != 0) { fail(error, "cannot set NVIDIA_TF32_OVERRIDE=0"); return 1; }
#else
        if (setenv("NVIDIA_TF32_OVERRIDE", "0", 1) != 0) { fail(error, "cannot set NVIDIA_TF32_OVERRIDE=0"); return 1; }
#endif
    }
    {
        const char * o = std::getenv("NVIDIA_TF32_OVERRIDE");
        std::fprintf(stderr, "[yue2-aitk] F32 GEMMs: %s\n",
                     o && std::string(o) == "0" ? "strict FP32 (NVIDIA_TF32_OVERRIDE=0)" : "TF32 tensor cores allowed");
    }
    yue2_aitk_clear_cancel(); yue2_aitk_install_sigint_handler();
    std::error_code ec;
    if (!std::filesystem::create_directory(std::filesystem::u8path(config.output), ec) || ec) { fail(error, "cannot create new training output directory"); return 1; }
    ggml_backend_load_all();
    const auto device = ggml_backend_dev_by_name(config.device_name.c_str());
    const char * reg_name = device ? ggml_backend_reg_name(ggml_backend_dev_backend_reg(device)) : nullptr;
    if (!reg_name) { fail(error, ("no ggml device named " + config.device_name).c_str()); return 1; }
    if (cuda_device != (std::strncmp(reg_name, "CUDA", 4) == 0)) { fail(error, "requested device is not the backend its name says"); return 1; }
    struct Backend { ggml_backend_t value = nullptr; ~Backend() { if (value) ggml_backend_free(value); } } backend{device ? ggml_backend_dev_init(device, nullptr) : nullptr};
    if (!backend.value) { fail(error, "requested backend is unavailable"); return 1; }
    {
        // Fused training attention where the backend has it (CUDA, CPU); the
        // exact math attention elsewhere.
        ggml_init_params ip = { 64 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * probe = ggml_init(ip);
        ggml_tensor * q = ggml_new_tensor_4d(probe, GGML_TYPE_F32, 128, 16, 16, 1);
        ggml_tensor * k = ggml_new_tensor_4d(probe, GGML_TYPE_F32, 128, 16, 8, 1);
        ggml_tensor * v = ggml_new_tensor_4d(probe, GGML_TYPE_F32, 128, 16, 8, 1);
        ggml_tensor * m = ggml_new_tensor_2d(probe, GGML_TYPE_F16, 16, 16);
        yue2_aitk_graph::math_attention() = !ggml_backend_supports_op(backend.value, ggml_flash_attn_train(probe, q, k, v, m, 1.0f)) ||
                                            std::getenv("YUE2_AITK_MATH_ATTENTION") != nullptr;
        // S2c: BF16 attention only where the backend takes BOTH directions of
        // the op as the graph builds them: contiguous BF16 Q/K/V at D = 128
        // with GGML_PREC_BF16. CUDA says yes on sm_80+ only; CPU and Vulkan
        // refuse, and the graph keeps today's F32/TF32 dispatch.
        if (!yue2_aitk_graph::math_attention()) {
            ggml_tensor * qb = ggml_new_tensor_4d(probe, GGML_TYPE_BF16, 128, 16, 16, 1);
            ggml_tensor * kb = ggml_new_tensor_4d(probe, GGML_TYPE_BF16, 128, 16, 8, 1);
            ggml_tensor * vb = ggml_new_tensor_4d(probe, GGML_TYPE_BF16, 128, 16, 8, 1);
            ggml_tensor * fwd = ggml_flash_attn_train(probe, qb, kb, vb, m, 1.0f);
            ggml_flash_attn_train_set_prec(fwd, GGML_PREC_BF16);
            ggml_tensor * bwd = ggml_flash_attn_train_back(probe, qb, kb, vb, m, fwd, fwd, 1.0f);
            ggml_flash_attn_train_set_prec(bwd, GGML_PREC_BF16);
            yue2_aitk_graph::bf16_attention_supported() =
                ggml_backend_supports_op(backend.value, fwd) && ggml_backend_supports_op(backend.value, bwd);
        }
        // bf16 mode casts the LoRA factors to BF16, so their activation backward
        // is OUT_PROD with a BF16 src0. CUDA takes it; Metal and CPU refuse
        // (#240), so those take mm-backward's mul_mat form, as GGUF bases do.
        // Latched on the first backward, so it is set before any graph is built.
        ggml_tensor * w = ggml_new_tensor_2d(probe, GGML_TYPE_BF16, 128, 16);
        ggml_tensor * g = ggml_new_tensor_2d(probe, GGML_TYPE_F32, 16, 128);
        if (!yue2_aitk_graph::strict_f32() &&
            !ggml_backend_supports_op(backend.value, ggml_out_prod(probe, w, ggml_transpose(probe, g)))) {
#ifdef _WIN32
            _putenv("GGML_BACKWARD_MM=1");
#else
            setenv("GGML_BACKWARD_MM", "1", 1);
#endif
        }
        // ConvRot8's BF16 training kernels need Ampere tensor cores (sm_80+);
        // on Turing (sm_75) the backward faults "backend does not support" and
        // LoRA training on an int8 ConvRot base dies. Probe both
        // directions at a production shape; where the backend refuses BF16 the
        // ConvRot8 nodes keep the F32 path, which every backend runs.
        {
            ggml_tensor * cw = ggml_new_tensor_2d(probe, GGML_TYPE_I8, 2048, 256);
            ggml_tensor * cx = ggml_new_tensor_2d(probe, GGML_TYPE_F32, 2048, 16);
            ggml_tensor * cs = ggml_new_tensor_1d(probe, GGML_TYPE_F32, 256);
            ggml_tensor * cfwd = ggml_convrot8(probe, cw, cx, cs, nullptr, 256, true);
            ggml_tensor * cdy = ggml_new_tensor_2d(probe, GGML_TYPE_F32, 256, 16);
            ggml_tensor * cbwd = cfwd ? ggml_convrot8_back(probe, cdy, cfwd) : nullptr;
            yue2_aitk_graph::bf16_convrot_supported() =
                cfwd && cbwd && ggml_backend_supports_op(backend.value, cfwd) &&
                ggml_backend_supports_op(backend.value, cbwd);
        }
        if (!yue2_aitk_graph::bf16_convrot_supported()) {
            std::fprintf(stderr, "[yue2-aitk] ConvRot8 BF16 unsupported on this backend; using the F32 path\n");
        }
        ggml_free(probe);
    }
    std::fprintf(stderr, "[yue2-aitk] training device %s via %s; attention %s\n", ggml_backend_dev_name(device), reg_name,
                 yue2_aitk_graph::math_attention() ? "exact (no fused training kernel on this backend)" : "fused");
    if (!yue2_aitk_graph::precision_valid()) {
        fail(error, (std::string("YUE2_AITK_PRECISION must be bf16 or strict-f32, not ") + yue2_aitk_graph::precision_name()).c_str());
        return 1;
    }
    std::fprintf(stderr, "[yue2-aitk] training precision %s: GEMM %s, attention %s\n",
                 yue2_aitk_graph::strict_f32() ? "strict-f32" : "bf16",
                 yue2_aitk_graph::strict_f32() ? "F32 (GGML_PREC_F32, the pre-S2a path)"
                                               : "BF16 tensor-core, FP32 accumulate (quantized GGUF weights stay F32)",
                 !yue2_aitk_graph::strict_f32() && yue2_aitk_graph::bf16_attention_supported()
                     ? "BF16 Q/K/V (unless YUE2_AITK_STRICT_F32/BASELINE)" : "dispatch unchanged");
    using AttentionPrecision = const char * (*)(int);
    const auto attention_precision = reinterpret_cast<AttentionPrecision>(ggml_backend_reg_get_proc_address(
        ggml_backend_dev_backend_reg(device), "ggml_backend_cuda_fattn_train_last_prec"));
    try {
        event("load"); Yue2AitkModel model; Yue2AitkTrainState state; AudioState audio;
        if (config.audio_loss > 0.0f || config.audio_check) {
            event("audio");
            if (config.vae_path.empty()) { fail(error, "--audio-loss/--audio-check needs --vae <yue2-vae-standard-*.gguf>"); return 1; }
            const auto vpath = std::filesystem::u8path(config.vae_path);
            if (!std::filesystem::is_regular_file(vpath)) { fail(error, "--vae file not found"); return 1; }
            // Probe the exact file named by --vae: discovery would otherwise pick
            // the best-ranked yue2-vae-* file in its folder and silently ignore
            // the requested path (or load a standard file when a dec2x/rs-x3 was named).
            Yue2FileInfo vfi{};
            Yue2VaeConfig vcfg{};
            std::vector<std::string> vperrs;
            yue2_probe_file(vpath.u8string(), &vfi, false, nullptr, &vcfg, &vperrs);
            if (!vfi.probe_ok || vcfg.variant != "standard") {
                const std::string why = !vfi.probe_ok ? (vperrs.empty() ? vfi.probe_error : vperrs[0])
                                                       : ("variant is '" + vcfg.variant + "', expected 'standard'");
                fail(error, ("--vae must be a yue2-vae-standard-*.gguf file: " + why).c_str()); return 1;
            }
            const std::string vdir = vpath.parent_path().u8string();
            yue2_discover(&audio.vae, vdir.c_str());
            audio.vae.vae_file[YUE2_VAE_STANDARD] = vfi;
            // Share the joint trainer's backend: the VAE weights and the decoder
            // twin live there, and the joint runtime owns that backend's lifetime.
            audio.vae.backend     = backend.value;
            audio.vae.cpu_backend = backend.value;
            audio.vae.backend_ref = true;
            std::string verr;
            if (!yue2_load_parts(&audio.vae, false, true, YUE2_VAE_STANDARD, false, &verr)) {
                fail(error, ("audio-loss: VAE load: " + verr).c_str()); return 1;
            }
            audio.loaded = true;
            audio.vae.backend_ref = false;  // do not release the joint backend in yue2_unload
            if ((int64_t) config.audio_frames * (int64_t) audio.vae.vae_cfg.downsampling_ratio < 2048) {
                fail(error, "--audio-frames too short: the scored span must be at least 2048 samples (the widest STFT window)"); return 1;
            }
            if (!yue2_al_init(audio.vae, config.audio_frames, config.audio_margin, &audio.al, error)) return 1;
            audio.al_ready = true;
            audio.refc.ffmpeg  = "ffmpeg";
            audio.refc.tmp_wav = (std::filesystem::u8path(config.output) / "yue2_audio_ref.wav").u8string();
            audio.cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
            if (!audio.cpu) { fail(error, "audio-loss: CPU backend unavailable for the decoder scheduler"); return 1; }
            ggml_backend_t ab[2] = { backend.value, audio.cpu };
            ggml_backend_buffer_type_t abt[2] = { ggml_backend_get_default_buffer_type(backend.value),
                                                  ggml_backend_get_default_buffer_type(audio.cpu) };
            audio.sched = ggml_backend_sched_new(ab, abt, 2, 8192, false, true);
            if (!audio.sched) { fail(error, "audio-loss: decoder scheduler unavailable"); return 1; }
            // Startup gate: decode the clean latents of one real clip and check
            // them against the source audio. A misaligned reference (wrong gain,
            // wrong file, wrong VAE) stops the run before any step is spent.
            const int64_t W = audio.al.win();
            int64_t gate_idx = -1, gate_s0 = 0;
            for (size_t i = 0; i < dataset.items.size(); ++i) {
                const int64_t frames = (int64_t) dataset.items[i].song.semantic_tokens.size();
                if (frames >= W) { gate_idx = (int64_t) i; gate_s0 = (frames - W) / 2; break; }
            }
            if (gate_idx < 0) { fail(error, "audio-loss: no dataset item is long enough for one audio window"); return 1; }
            const auto & gate_item = dataset.items[(size_t) gate_idx];
            const auto sit = audio_sources.find(gate_item.id);
            if (sit == audio_sources.end()) { fail(error, "audio-loss: gate item has no source audio"); return 1; }
            std::string rerr;
            const std::vector<float> * track = yue2_al_ref_track(&audio.refc, sit->second.path, sit->second.gain_db, &rerr);
            if (!track) { fail(error, ("audio-loss: reference decode: " + rerr).c_str()); return 1; }
            const int64_t win_start = gate_s0 * audio.al.ratio;
            if (!yue2_aitk::audio::align(audio.sched, audio.al, gate_item.song.latents, audio.al.latent_dim, gate_s0, *track, win_start, error)) return 1;
            std::fprintf(stderr, "[yue2-audio] --audio-loss %.4f: t <= %.2f, %lld scored frames + %lld margin each side, weight on x0_hat window (-t * weight * d aux/d x0)\n",
                         (double) config.audio_loss, (double) config.audio_tmax, (long long) audio.al.frames, (long long) audio.al.margin);
            if (config.audio_check) {
                // Exercise the backward graph once on real data: x0_hat = the
                // clean window, reference = the same window's scored span.
                std::vector<float> ref, grad;
                if (!yue2_al_ref_slice(*track, win_start + audio.al.margin * audio.al.ratio, audio.al.samples(), &ref)) {
                    fail(error, "audio-loss: reference slice for the aux graph is out of range"); return 1;
                }
                std::vector<float> x0((size_t) (audio.al.win() * audio.al.latent_dim));
                std::copy(gate_item.song.latents.begin() + (size_t) (gate_s0 * audio.al.latent_dim),
                          gate_item.song.latents.begin() + (size_t) ((gate_s0 + audio.al.win()) * audio.al.latent_dim), x0.begin());
                float aux = 0.0f;
                if (!yue2_aitk::audio::aux_grad(audio.sched, audio.al, x0, ref, &grad, &aux, error)) return 1;
                double g2 = 0.0; bool finite = std::isfinite(aux);
                for (float v : grad) { g2 += (double) v * v; finite = finite && std::isfinite(v); }
                const double gnorm = std::sqrt(g2);
                std::fprintf(stderr, "[yue2-audio] aux graph check: aux %.6f, |d aux/d x0| %.4e, %zu values%s\n",
                             (double) aux, gnorm, grad.size(), finite ? "" : " NONFINITE");
                if (!finite || !(gnorm > 0.0)) { fail(error, "audio-loss: aux gradient check failed (nonfinite or zero)"); return 1; }
                event("done"); return 0;
            }
        }
        if (gguf_base) {
            // A GGUF weight reaches the graph through mul_mat, whose activation
            // backward is otherwise an OUT_PROD that no GPU backend takes for a
            // BF16 or quantized weight. mm-backward.patch's mul_mat form latches
            // on the first backward, so it is set before any graph is built.
#ifdef _WIN32
            _putenv("GGML_BACKWARD_MM=1");
#else
            setenv("GGML_BACKWARD_MM", "1", 1);
#endif
        }
        if (!(gguf_base ? model.load_gguf(config.checkpoint.c_str(), backend.value, error)
                        : model.load(config.checkpoint.c_str(), backend.value, yue2_aitk_load_embedding_bf16, error)) ||
            (!config.companion.empty() && !model.apply_companion(config.companion.c_str(), error))) return 1;
        if (config.eval_base_loss) {
            // --eval-base-loss: every item once, in dataset order, no adapter.
            // The planner CE uses the full prompt (lead sheet kept, no dropout,
            // --ar-targets as training). The decoder MSE uses one seeded crop
            // per item (its own sampler, so it repeats run to run) at three
            // noise levels, conditioned by the base planner's prefix.
            event("eval");
            std::ofstream out(std::filesystem::u8path(config.output) / "base-loss.jsonl", std::ios::binary);
            if (!out) { fail(error, "cannot create base-loss JSONL"); return 1; }
            const auto esc = [](const std::string & v) { std::string r; for (char c : v) { if (c == '"' || c == '\\') r += '\\'; if ((unsigned char) c >= 0x20) r += c; } return r; };
            const float levels[3] = {250.0f, 500.0f, 750.0f};
            double ar_sum = 0.0, nar_sum = 0.0, ar_weighted = 0.0; size_t ar_tokens_total = 0;
            for (size_t i = 0; i < dataset.items.size(); ++i) {
                if (yue2_aitk_cancel_requested()) { fail(error, "cancelled"); return 1; }
                const auto & item = dataset.items[i];
                const auto t0 = std::chrono::steady_clock::now();
                const size_t frames = item.song.semantic_tokens.size();
                size_t window = config.nar_crop_frames > 0 ? (size_t) config.nar_crop_frames : frames;
                {
                    const auto & p = item.prompt;
                    const size_t used = std::max({p.retained_prefix_ids.size() + p.abc_ids.size(), p.dropped_prefix_ids.size(),
                                                  p.retained_nocap_prefix_ids.size() + p.abc_ids.size(), p.dropped_nocap_prefix_ids.size()}) + 5;
                    const size_t fit = used < yue2_aitk::dataset_detail::kMaxFrames ? (yue2_aitk::dataset_detail::kMaxFrames - used) / 2 : 1;
                    window = std::max<size_t>(1, std::min(window, fit));
                }
                double ar_ce = 0.0, nar[3] = {0, 0, 0}; size_t ar_tokens = 0;
                Yue2AitkPrefixHost prefix;
                for (int k = 0; k < 3; ++k) {
                    yue2_aitk::Yue2NativeSampler item_sampler(config.seed * 1000003ull + 104729ull * (i + 1));
                    auto sampled = item_sampler.sample(item.song, item.prompt, window, std::vector<float>{levels[k]}, 0.0f, 0, 0, 0.0f, base_targets);
                    if (k == 0) {
                        if (!yue2_aitk_joint::base_ar_ce(backend.value, model, sampled.batch, &ar_ce, &ar_tokens, error)) return 1;
                        if (!yue2_aitk_joint::nar_probe_prefix(backend.value, model, sampled.batch, &prefix, error)) return 1;
                    }
                    std::vector<float> prediction;
                    if (!yue2_aitk_joint::nar_probe_predict(backend.value, model, nullptr, prefix, sampled.noisy_bf16, sampled.timestep_bf16, &prediction, error)) return 1;
                    double sq = 0.0;
                    for (size_t j = 0; j < prediction.size(); ++j) { const double d = double(prediction[j]) - sampled.target_f32[j]; sq += d * d; }
                    nar[k] = prediction.empty() ? 0.0 : sq / double(prediction.size());
                }
                const double nar_mse = (nar[0] + nar[1] + nar[2]) / 3.0;
                if (!std::isfinite(nar_mse)) { fail(error, "nonfinite base decoder MSE"); return 1; }
                ar_sum += ar_ce; nar_sum += nar_mse; ar_weighted += ar_ce * double(ar_tokens); ar_tokens_total += ar_tokens;
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                std::ostringstream line; line.precision(9);
                line << "{\"stage\":\"eval\",\"item\":" << i << ",\"id\":\"" << esc(item.id) << "\",\"frames\":" << frames << ",\"window\":" << window
                     << ",\"ar_tokens\":" << ar_tokens << ",\"ar_ce\":" << ar_ce << ",\"nar_mse\":" << nar_mse
                     << ",\"nar_mse_t\":[" << nar[0] << "," << nar[1] << "," << nar[2] << "],\"ms\":" << ms << "}\n";
                out << line.str() << std::flush; std::cout << line.str() << std::flush;
            }
            const size_t n = dataset.items.size();
            std::ostringstream summary; summary.precision(9);
            summary << "{\"stage\":\"eval_summary\",\"items\":" << n << ",\"ar_ce_mean\":" << (n ? ar_sum / n : 0.0)
                    << ",\"ar_ce_token_mean\":" << (ar_tokens_total ? ar_weighted / ar_tokens_total : 0.0)
                    << ",\"nar_mse_mean\":" << (n ? nar_sum / n : 0.0) << ",\"nar_timesteps\":[250,500,750],\"nar_window\":" << config.nar_crop_frames
                    << ",\"ar_targets\":\"" << config.ar_targets << "\",\"companion\":" << (model.companion() ? "true" : "false") << "}\n";
            out << summary.str() << std::flush; std::cout << summary.str() << std::flush;
            event("done");
            return 0;
        }
        if (!state.initialize(backend.value, static_cast<uint32_t>(config.seed), error,cursor_weight>0,config.rank,config.alpha,
                              lokr ? config.lokr_dim : 0, lokr ? config.lokr_factor : 0, dora, (int)model.ar().layers.size())) return 1;
        if (dora) {
            if (!state.init_dora(model, error)) return 1;
            std::fprintf(stderr, "[yue2-aitk] adapter dora: rank %d alpha %.4g, %zu trainable parameters, norm pass %.0f ms\n",
                         config.rank, (double) config.alpha, state.parameter_count(), state.dora_refresh_ms());
        }
        if (gguf_base) std::fprintf(stderr, "[yue2-aitk] base: GGUF %s\n", config.checkpoint.c_str());
        if (model.companion()) std::fprintf(stderr, "[yue2-aitk] companion decoder adapter: %s (frozen)\n", config.companion.c_str());
        if (lokr) std::fprintf(stderr, "[yue2-aitk] adapter lokr: dim %d factor %d alpha %.4g, %zu trainable parameters\n",
                               config.lokr_dim, config.lokr_factor, (double) config.alpha, state.parameter_count());
        // Decoder drift probes: 3 songs spread across the dataset x 3 noise
        // levels, one fixed crop and noise per song (its own sampler, so the
        // training RNG stream is untouched). The reference is the decoder at
        // its seed-derived INITIAL adapters, taken here, before any resume
        // restore: the same code path as every later reading, so the adapted
        // path's own numerics cancel (the adapter-free base path read a
        // ~3e-4 floor against it). Rebuilt identically on resume.
        // Reconstruction (nar_recon): the same probes read against the REAL
        // latent instead of the base decoder. One-step denoise, x0_hat =
        // x_t - t * v_hat (x_t = (1-t) x0 + t eps, v = eps - x0), relative
        // squared error to x0. "How well does the decoder reproduce this
        // album's sound", which is where likeness lives; expected to fall and
        // then plateau, unlike drift, which saturates in the first steps.
        struct DriftProbe { yue2_aitk::Batch batch; std::vector<std::vector<float>> noisy, base, clean; std::vector<float> timestep, t01; };
        std::vector<DriftProbe> probes;
        const auto measure_drift = [&](const Yue2AitkExpertAdapters * nar, bool fill_base, double * drift, double * recon = nullptr) -> bool {
            double sum = 0.0, rsum = 0.0; size_t count = 0;
            for (auto & probe : probes) {
                Yue2AitkPrefixHost prefix;
                if (!yue2_aitk_joint::nar_probe_prefix(backend.value, model, probe.batch, &prefix, error)) return false;
                for (size_t k = 0; k < probe.noisy.size(); ++k) {
                    std::vector<float> prediction;
                    if (!yue2_aitk_joint::nar_probe_predict(backend.value, model, nar, prefix, probe.noisy[k], probe.timestep[k], &prediction, error)) return false;
                    if (fill_base) { probe.base.push_back(std::move(prediction)); continue; }
                    const auto & b = probe.base[k];
                    double num = 0.0, den = 0.0;
                    for (size_t i = 0; i < b.size(); ++i) { const double d = double(prediction[i]) - b[i]; num += d * d; den += double(b[i]) * b[i]; }
                    sum += den > 0.0 ? num / den : 0.0; ++count;
                    const auto & x0 = probe.clean[k]; const auto & xt = probe.noisy[k]; const double t = probe.t01[k];
                    double rnum = 0.0, rden = 0.0;
                    for (size_t i = 0; i < x0.size(); ++i) { const double hat = double(xt[i]) - t * double(prediction[i]); const double d = hat - x0[i]; rnum += d * d; rden += double(x0[i]) * x0[i]; }
                    rsum += rden > 0.0 ? rnum / rden : 0.0;
                }
            }
            if (drift) *drift = count ? sum / double(count) : 0.0;
            if (recon) *recon = count ? rsum / double(count) : 0.0;
            return true;
        };
        if (config.nar_drift) {
            const size_t n = dataset.items.size();
            const float levels[3] = {250.0f, 500.0f, 750.0f};
            for (size_t s = 0; s < std::min<size_t>(3, n); ++s) {
                const auto & item = dataset.items[s * n / std::min<size_t>(3, n)];
                DriftProbe probe;
                for (float level : levels) {
                    // Same seed per song: the crop and noise repeat, only the level moves.
                    yue2_aitk::Yue2NativeSampler probe_sampler(config.seed * 1000003ull + 7919ull * (s + 1));
                    auto sampled = probe_sampler.sample(item.song, item.prompt, 1500, std::vector<float>{level}, 0.0f, 0, 0, 0.0f);
                    if (probe.noisy.empty()) probe.batch = sampled.batch;
                    probe.noisy.push_back(std::move(sampled.noisy_bf16)); probe.timestep.push_back(sampled.timestep_bf16);
                    probe.clean.push_back(std::move(sampled.clean_f32)); probe.t01.push_back(sampled.timestep_bf16);
                }
                probes.push_back(std::move(probe));
            }
            const auto t0 = std::chrono::steady_clock::now();
            if (!measure_drift(&state.nar_adapters(), true, nullptr)) return 1;
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            // A second read of the untouched adapters is the meter's floor:
            // anything but ~0 means the forward is not deterministic.
            double floor = 0.0;
            if (!measure_drift(&state.nar_adapters(), false, &floor)) return 1;
            std::fprintf(stderr, "[yue2-aitk] decoder drift: %zu probes, %.1f s per reading, floor %.3g\n", probes.size() * 3, seconds, floor);
        }
        const bool use_lm = (config.optimizer != "adamw");
        struct LmOptimHolder {
            LmOptim opt;
            ggml_backend_sched_t osched = nullptr;
            ggml_backend_t cpu_backend = nullptr;
            ggml_context * scal_ctx = nullptr;
            ggml_backend_buffer_t scal_buf = nullptr;
            ~LmOptimHolder() {
                if (osched) ggml_backend_sched_free(osched);
                lm_optim_free(&opt);
                if (cpu_backend) ggml_backend_free(cpu_backend);
                if (scal_buf) ggml_backend_buffer_free(scal_buf);
                if (scal_ctx) ggml_free(scal_ctx);
            }
        };
        std::unique_ptr<LmOptimHolder> lm;
        std::unique_ptr<yue2_aitk::Optimizer> adamw;
        {
            const auto named = state.named_tensors();
            if (use_lm) {
                auto holder = std::make_unique<LmOptimHolder>();
                LmOptim & o = holder->opt;
                o.optimizer = config.optimizer == "adamw-lm" ? "adamw" : config.optimizer;
                o.cautious  = config.cautious;
                // LmOptim's built-in schedule is neutralised: {floor 1, total 1,
                // warmup 0} makes lm_lr_lambda identically 1.0, and base_lr is
                // set per step below, exactly as the Legacy YuE2 trainers do.
                o.lr_floor = 1.0f; o.total_steps = 1; o.warmup_steps = 0;
                o.weight_decay = config.weight_decay;
                o.grad_clip = 0.0f;  // state.clip_gradients(1.0) is the only clipper
                o.adam_beta1 = config.beta1; o.adam_beta2 = config.beta2;
                if (config.adam_eps > 0.0f) {
                    o.adam_eps = config.adam_eps;
                    std::fprintf(stderr, "[yue2-aitk] AdamW eps %.3g\n", (double) o.adam_eps);
                }
                o.prodigy_d0 = config.prodigy_d0;
                o.muon.lr_scale = config.muon_lr_scale;
                o.muon.ns_steps = config.muon_ns_steps;
                o.base_lr = config.optimizer == "prodigy" ? 1.0f : config.lr;
                ggml_init_params sp = { 8 * ggml_tensor_overhead(), nullptr, /*no_alloc*/ true };
                holder->scal_ctx = ggml_init(sp);
                if (!holder->scal_ctx) { fail(error, "optimizer scalar context failed"); return 1; }
                o.t_lossgrad = ggml_new_tensor_1d(holder->scal_ctx, GGML_TYPE_F32, 1);
                o.t_adamw = ggml_new_tensor_1d(holder->scal_ctx, GGML_TYPE_F32, 7);
                o.t_clip = ggml_new_tensor_1d(holder->scal_ctx, GGML_TYPE_F32, 1);
                o.t_eps = ggml_new_tensor_1d(holder->scal_ctx, GGML_TYPE_F32, 1);
                o.t_gnorm2 = ggml_new_tensor_1d(holder->scal_ctx, GGML_TYPE_F32, 1);
                if (!o.t_lossgrad || !o.t_adamw || !o.t_clip || !o.t_eps || !o.t_gnorm2) { fail(error, "optimizer scalar allocation failed"); return 1; }
                ggml_set_name(o.t_lossgrad, "lossgrad"); ggml_set_name(o.t_adamw, "adamw_params"); ggml_set_name(o.t_clip, "grad_clip"); ggml_set_name(o.t_eps, "eps"); ggml_set_name(o.t_gnorm2, "gnorm2");
                holder->scal_buf = ggml_backend_alloc_ctx_tensors(holder->scal_ctx, backend.value);
                if (!holder->scal_buf) { fail(error, "optimizer scalar buffer allocation failed"); return 1; }
                const float one = 1.0f, eps = 1e-6f;
                ggml_backend_tensor_set(o.t_lossgrad, &one, 0, sizeof(one));
                ggml_backend_tensor_set(o.t_clip, &one, 0, sizeof(one));
                ggml_backend_tensor_set(o.t_eps, &eps, 0, sizeof(eps));
                std::vector<ggml_tensor *> params;
                params.reserve(named.size());
                for (const auto & p : named) params.push_back(p.parameter);
                std::string lm_err;
                if (!lm_optim_init(&o, params, backend.value, &lm_err)) { fail(error, ("optimizer init: " + lm_err).c_str()); return 1; }
                // Same split the AdamW path makes below: the planner's adapters
                // are the "text_encoders." slots. lm_optim_init is what sizes
                // lr_mul, so this cannot move above it.
                if (config.planner_lr_scale != 1.0f || config.nar_lr_scale != 1.0f) {
                    size_t scaled = 0;
                    for (const auto & p : named) {
                        const bool planner = p.name.rfind("text_encoders.", 0) == 0;
                        const float mul = planner ? config.planner_lr_scale : config.nar_lr_scale;
                        if (mul == 1.0f) continue;
                        if (!lm_optim_set_lr_mul(&o, p.parameter, mul)) {
                            fail(error, "lr scale: an adapter parameter is not registered with the optimizer"); return 1;
                        }
                        ++scaled;
                    }
                    std::fprintf(stderr, "[yue2-aitk] planner lr x%.3g, decoder lr x%.3g, %zu of %zu parameters scaled (%s)\n",
                                 (double) config.planner_lr_scale, (double) config.nar_lr_scale, scaled, params.size(), config.optimizer.c_str());
                }
                // GGML's scheduler requires a CPU backend in its final slot,
                // even when all optimizer tensors are CUDA-resident.
                holder->cpu_backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
                if (!holder->cpu_backend) { fail(error, "optimizer CPU scheduler fallback is unavailable"); return 1; }
                ggml_backend_t lm_backends[2] = { backend.value, holder->cpu_backend };
                ggml_backend_buffer_type_t lm_bufts[2] = {
                    ggml_backend_get_default_buffer_type(backend.value),
                    ggml_backend_get_default_buffer_type(holder->cpu_backend),
                };
                // Same headroom lm_optim_step gives its own graph cap when a modifier is
                // on: the unfused AdamW form is ~30 nodes per parameter, and the
                // scheduler's hash set must hold every node and leaf of that graph.
                const int sched_nodes = o.est_nodes + (o.cautious ? (int) params.size() * 48 + (int) o.muon_buckets.size() * 8 : 0);
                holder->osched = ggml_backend_sched_new(lm_backends, lm_bufts, 2, std::max(16384, sched_nodes), false, true);
                if (!holder->osched) { fail(error, "optimizer scheduler allocation failed"); return 1; }
                lm = std::move(holder);
                std::fprintf(stderr, "[yue2-aitk] optimizer %s%s over %zu parameters (%d on Muon)\n", config.optimizer.c_str(), config.cautious ? " (cautious)" : "", params.size(), lm->opt.n_muon);
            } else {
                std::vector<yue2_aitk::ParameterSpec> specs;
                specs.reserve(named.size());
                // The planner's adapters are the "text_encoders." slots
                // (yue2-aitk-train-state.h build_slots); everything else is the
                // decoder and trains at --lr itself.
                for (const auto & p : named) {
                    const bool planner = p.name.rfind("text_encoders.", 0) == 0;
                    specs.push_back({p.name, p.parameter, p.gradient, planner ? config.planner_lr_scale : config.nar_lr_scale});
                }
                adamw = std::make_unique<yue2_aitk::Optimizer>(backend.value, config.cuda_index, std::move(specs));
                if (config.planner_lr_scale != 1.0f || config.nar_lr_scale != 1.0f)
                    std::fprintf(stderr, "[yue2-aitk] planner lr %.3g (x%.3g), decoder lr %.3g (x%.3g)\n",
                                 (double) config.lr * config.planner_lr_scale, (double) config.planner_lr_scale,
                                 (double) config.lr * config.nar_lr_scale, (double) config.nar_lr_scale);
            }
        }
        if (!config.resume.empty()) {
            if (use_lm) {
                if (resume_plan.record.version != 2 && resume_plan.record.version != 3) { fail(error, ("resume record format is not compatible with --optimizer " + config.optimizer).c_str()); return 1; }
                // Older records stored the moments 8-bit; they still load, but
                // the run drifts from an uninterrupted one from the next step.
                if (resume_plan.record.version == 2) std::fprintf(stderr, "[yue2-aitk] resume note: this record predates exact optimizer state (8-bit moments); the run continues, but will not match an uninterrupted one\n");
                const auto & snap = resume_plan.record.state;
                const auto named = state.named_tensors();
                if (snap.names.size() != named.size() || snap.step != resume_plan.completed) { fail(error, "resume record does not match the run shape"); return 1; }
                const bool want_v = (config.optimizer == "prodigy");
                const bool want_s = (config.optimizer == "prodigy");
                auto slot_valid = [](const std::vector<float> & fp32, const std::vector<uint8_t> & u8, const std::vector<float> & absmax, size_t n, bool required, bool * present_out) {
                    const bool f = !fp32.empty(), q = !u8.empty();
                    if (f && q) return false;
                    *present_out = f || q;
                    if (!*present_out) return !required;
                    if (f) {
                        if (fp32.size() != n) return false;
                        for (float v : fp32) if (!std::isfinite(v)) return false;
                        return true;
                    }
                    if (n < 4096 || u8.size() != n || absmax.size() != (n + 255) / 256) return false;
                    for (float v : absmax) if (!std::isfinite(v) || v < 0) return false;
                    return true;
                };
                for (size_t i = 0; i < named.size(); ++i) {
                    const size_t n = (size_t) ggml_nelements(named[i].parameter);
                    if (snap.names[i] != named[i].name || snap.elements[i] != n || snap.parameters[i].size() != n) { fail(error, "resume record shape mismatch"); return 1; }
                    for (float v : snap.parameters[i]) if (!std::isfinite(v)) { fail(error, "resume record has non-finite parameters"); return 1; }
                    bool p1 = false, p2 = false, p3 = false, p4 = false;
                    if (!slot_valid(snap.state1_fp32[i], snap.state1_u8[i], snap.absmax1[i], n, true, &p1) ||
                        !slot_valid(snap.state2_fp32[i], snap.state2_u8[i], snap.absmax2[i], n, want_v, &p2) ||
                        !slot_valid(snap.state3_fp32[i], snap.state3_u8[i], snap.absmax3[i], n, want_s, &p3) ||
                        !slot_valid(snap.state4_fp32[i], snap.state4_u8[i], snap.absmax4[i], n, want_s, &p4)) {
                        fail(error, "resume optimizer state mismatch"); return 1;
                    }
                }
                const LmOptim & o = lm->opt;
                ggml_backend_synchronize(backend.value);
                auto store_state = [&](ggml_tensor * t, const std::vector<float> & fp32, const std::vector<uint8_t> & u8, const std::vector<float> & absmax) -> bool {
                    if (!t) return true;
                    const size_t n = (size_t) ggml_nelements(t);
                    std::vector<float> values;
                    if (!u8.empty()) {
                        if (!yue2_aitk::resume_detail::dequantize_f32(u8, absmax, &values)) return false;
                    } else {
                        values = fp32;
                    }
                    if (values.size() != n) return false;
                    ggml_backend_tensor_set(t, values.data(), 0, values.size() * sizeof(float));
                    return true;
                };
                for (size_t i = 0; i < named.size(); ++i) {
                    const size_t n = (size_t) ggml_nelements(named[i].parameter);
                    ggml_backend_tensor_set(named[i].parameter, snap.parameters[i].data(), 0, n * sizeof(float));
                    if (!store_state(o.mom_m[i], snap.state1_fp32[i], snap.state1_u8[i], snap.absmax1[i]) ||
                        !store_state(o.mom_v[i], snap.state2_fp32[i], snap.state2_u8[i], snap.absmax2[i]) ||
                        !store_state(o.pg_s.empty() ? nullptr : o.pg_s[i], snap.state3_fp32[i], snap.state3_u8[i], snap.absmax3[i]) ||
                        !store_state(o.pg_x0.empty() ? nullptr : o.pg_x0[i], snap.state4_fp32[i], snap.state4_u8[i], snap.absmax4[i])) {
                        fail(error, "resume optimizer state restore failed"); return 1;
                    }
                }
                lm->opt.opt_step = resume_plan.completed;
                lm->opt.opt_iter = resume_binding.opt_iter;
                if (config.optimizer == "prodigy") { lm->opt.prodigy_d = resume_binding.prodigy_d; lm->opt.prodigy_r = resume_binding.prodigy_r; }
                std::fprintf(stderr, "[yue2-aitk] resumed %s optimizer at step %d (iteration %d)\n", config.optimizer.c_str(), lm->opt.opt_step, lm->opt.opt_iter);
                resume_plan.record = {};
            } else {
                if (resume_plan.record.version != 1) { fail(error, "resume record format is not compatible with --optimizer adamw"); return 1; }
                try { adamw->restore(resume_plan.record.state); }
                catch (const std::exception & exception) { if (error) *error = exception.what(); return 1; }
                if (adamw->step() != resume_plan.completed) { fail(error, "resume optimizer step does not match completed step"); return 1; }
                resume_plan.record = {};
            }
            // The restored A/B are not the ones init_dora normed.
            if (dora && !state.refresh_dora(model, error)) return 1;
        }
        // A frozen record resumes frozen: its planner weights, just restored,
        // are the held ones.
        int planner_frozen_at = resume_binding.planner_frozen_at;
        std::string frozen_reason = resume_binding.frozen_reason;
        PlannerGate gate = resume_binding.gate;
        if (planner_frozen_at >= 0 && config.unfreeze_planner) {
            // Planner refinement: both halves train on from here; the KL
            // ceiling (--target-kl) is the new stop. The gate keeps its best
            // and counts patience afresh.
            planner_frozen_at = -1; frozen_reason.clear(); gate.stale = 0;
            std::fprintf(stderr, "[yue2-aitk] --unfreeze-planner: planner trains on from step %d\n", completed);
        }
        if (planner_frozen_at < 0 && config.freeze_planner_now) {
            // A stop decided outside the trainer: this checkpoint's planner is
            // the one kept. Same bookkeeping as the KL freeze.
            planner_frozen_at = completed; frozen_reason = "manual";
            std::fprintf(stderr, "[yue2-aitk] --freeze-planner-now: planner frozen at the resumed step %d\n", completed);
        }
        // The gate's best planner (GH #346): kept from its best reading and
        // written back when it freezes, so the frozen planner is the best one,
        // not the one patience x every updates past it. Empty = none held.
        // Only a live planner needs it; a held one already is the best one,
        // or (frozen by KL or by hand) the planner that run chose to keep.
        Yue2AitkTrainState::PlannerCopy best_planner;
        // The last copy on disk and its best step: later checkpoints of that
        // step hard-link it. The resumed record's copy is only ever linked,
        // never changed or removed, so the checkpoint resumes the same way
        // every time.
        std::filesystem::path best_file; int best_file_step = -1;
        // The last frozen checkpoint's AR file: later frozen checkpoints link
        // it instead of storing the same planner again. On a frozen resume,
        // the record's own (the server gives each segment its own folder).
        std::filesystem::path frozen_ar;
        if (planner_frozen_at >= 0 && resume_binding.planner_frozen_at >= 0)
            frozen_ar = std::filesystem::u8path(config.resume).parent_path() / std::filesystem::u8path(joint_weight_name(dataset.trigger, "ar", completed));
        int planner_restored_from = planner_frozen_at >= 0 ? resume_binding.planner_restored_from : -1;
        if (planner_frozen_at < 0 && gate.best_step >= 0) {
            const bool at_best = resume_binding.planner_frozen_at < 0 ? gate.best_step == completed : resume_binding.planner_restored_from == gate.best_step;
            const auto beside = std::filesystem::u8path(config.resume).parent_path() / yue2_aitk_planner_best::kFile;
            if (at_best) best_planner = state.copy_planner();
            else if (yue2_aitk_planner_best::read(beside, state, gate.best_step, &best_planner)) { best_file = beside; best_file_step = gate.best_step; }
            else std::fprintf(stderr, "[yue2-aitk] warning: the gate's best planner (step %d) is not beside this checkpoint; a gate freeze keeps the planner where it stands\n", gate.best_step);
        }
        // Before the gate's freeze: the best planner back in place. Its
        // optimizer moments stay as they are: a frozen planner gets zero
        // gradients and is held after every update, so they never reach its
        // weights, and an --unfreeze-planner segment starts from the best
        // weights with moments that decayed through the frozen steps, as it
        // does after any freeze.
        const auto restore_best_planner = [&]() -> bool {
            if (gate.best_step < 0 || gate.best_step == completed) return true;
            if (best_planner.empty()) {
                std::fprintf(stderr, "[yue2-aitk] warning: no copy of the best planner (step %d); frozen where it stands at step %d\n", gate.best_step, completed);
                return true;
            }
            state.set_planner(best_planner);
            if (dora && !state.refresh_dora(model, error)) return false;
            ggml_backend_synchronize(backend.value);
            planner_restored_from = gate.best_step;
            // The best step's own checkpoint (this segment's, when it saved
            // one) holds the same planner: the frozen checkpoints link it.
            frozen_ar = std::filesystem::u8path(config.output) / ("checkpoint-step" + std::to_string(gate.best_step)) / std::filesystem::u8path(joint_weight_name(dataset.trigger, "ar", gate.best_step));
            std::fprintf(stderr, "[yue2-aitk] planner restored to its best held-out reading (step %d) before the freeze at step %d\n", gate.best_step, completed);
            return true;
        };
        const auto frozen_event = [&](const char * reason) {
            std::cout << "{\"stage\":\"planner_frozen\",\"step\":" << completed << ",\"reason\":\"" << reason << "\"";
            if (planner_restored_from >= 0) std::cout << ",\"restored_from\":" << planner_restored_from;
            std::cout << "}\n" << std::flush;
        };
        const bool pending_freeze = planner_frozen_at < 0 && gate.pending(config);
        if (pending_freeze) {
            // The record's last reading fired on a step a spike stop ended.
            if (!restore_best_planner()) return 1;
            best_planner = {};
            planner_frozen_at = completed; frozen_reason = "planner_ce";
            frozen_event("planner_ce");
            std::fprintf(stderr, "[yue2-aitk] the record's held-out reading fired at step %d: planner frozen there\n", completed);
        }
        if (planner_frozen_at >= 0) {
            state.freeze_planner();
            std::fprintf(stderr, "[yue2-aitk] planner frozen since step %d; decoder-only until step %d\n", planner_frozen_at, std::min(config.steps, planner_frozen_at + config.nar_extra_steps));
        }
        // The run's last step: --steps, or the decoder budget once frozen.
        const auto end_step = [&]() { return planner_frozen_at >= 0 ? std::min(config.steps, planner_frozen_at + config.nar_extra_steps) : config.steps; };
        if (config.meter_only) {
            if (config.resume.empty()) { fail(error, "--meter-only needs --resume"); return 1; }
            double drift = 0.0, recon = 0.0;
            if (!measure_drift(&state.nar_adapters(), false, &drift, &recon)) return 1;
            double kl = -1.0;
            if (!resume_binding.kl_history.empty()) { const auto & h = resume_binding.kl_history; const size_t n = std::min<size_t>(20, h.size()); kl = 0.0; for (size_t i = h.size() - n; i < h.size(); ++i) kl += h[i]; kl /= double(n); }
            std::ostringstream meters;
            meters << std::setprecision(9) << "{\"stage\":\"meters\",\"step\":" << completed << ",\"nar_drift\":" << drift << ",\"nar_recon\":" << recon;
            if (kl >= 0.0) meters << ",\"ar_kl_mean20\":" << kl;
            meters << ",\"planner_frozen\":" << (planner_frozen_at >= 0 ? "true" : "false") << "}\n";
            std::ofstream(std::filesystem::u8path(config.resume).parent_path() / "meters.json", std::ios::binary) << meters.str();
            std::cout << meters.str() << std::flush;
            return 0;
        }
        if (config.eval_adapted) {
            // --eval-adapted: the restored adapters scored on a held-out set.
            // Same recipe as --eval-base-loss (per-item seeded crop, t = 250 /
            // 500 / 750, full prompt, no dropout, no update), once with the base
            // and once with the adapters, on identical samples. The adapted
            // decoder is conditioned by the ADAPTED planner prefix, as at
            // generation and in a training step.
            if (config.resume.empty()) { fail(error, "--eval-adapted needs --resume (the checkpoint whose adapters are scored)"); return 1; }
            yue2_aitk::Dataset held_out;
            if (!config.eval_dataset.empty() && !yue2_aitk::read_dataset(config.eval_dataset, &held_out, error)) return 1;
            const auto & items = config.eval_dataset.empty() ? dataset.items : held_out.items;
            if (items.empty()) { fail(error, "the evaluation dataset has no items"); return 1; }
            // Items to score: all of them, or (no --eval-dataset) the --holdout-items of the training dataset.
            std::vector<size_t> eval_idx;
            if (config.eval_dataset.empty() && !config.holdout_items.empty()) eval_idx = config.holdout_items;
            else { eval_idx.resize(items.size()); std::iota(eval_idx.begin(), eval_idx.end(), size_t(0)); }
            const std::int64_t eval_window = config.eval_nar_window >= 0 ? config.eval_nar_window : config.nar_crop_frames;
            const std::uint64_t eval_seed = config.eval_seed_set ? config.eval_seed : config.seed;
            event("eval");
            std::ofstream out(std::filesystem::u8path(config.output) / "adapted-loss.jsonl", std::ios::binary);
            if (!out) { fail(error, "cannot create adapted-loss JSONL"); return 1; }
            const auto esc = [](const std::string & v) { std::string r; for (char c : v) { if (c == '"' || c == '\\') r += '\\'; if ((unsigned char) c >= 0x20) r += c; } return r; };
            const float levels[3] = {250.0f, 500.0f, 750.0f};
            double ar_b = 0.0, ar_a = 0.0, nar_b = 0.0, nar_a = 0.0, arw_b = 0.0, arw_a = 0.0; size_t tokens_total = 0;
            for (const size_t i : eval_idx) {
                if (yue2_aitk_cancel_requested()) { fail(error, "cancelled"); return 1; }
                const auto & item = items[i];
                size_t window = eval_window > 0 ? (size_t) eval_window : item.song.semantic_tokens.size();
                {
                    const auto & p = item.prompt;
                    const size_t used = std::max({p.retained_prefix_ids.size() + p.abc_ids.size(), p.dropped_prefix_ids.size(),
                                                  p.retained_nocap_prefix_ids.size() + p.abc_ids.size(), p.dropped_nocap_prefix_ids.size()}) + 5;
                    const size_t fit = used < yue2_aitk::dataset_detail::kMaxFrames ? (yue2_aitk::dataset_detail::kMaxFrames - used) / 2 : 1;
                    window = std::max<size_t>(1, std::min(window, fit));
                }
                double ce_b = 0.0, ce_a = 0.0, mse_b[3] = {0, 0, 0}, mse_a[3] = {0, 0, 0}; size_t tokens = 0;
                Yue2AitkPrefixHost prefix_b, prefix_a;
                for (int k = 0; k < 3; ++k) {
                    yue2_aitk::Yue2NativeSampler item_sampler(eval_seed * 1000003ull + 104729ull * (i + 1));
                    auto sampled = item_sampler.sample(item.song, item.prompt, window, std::vector<float>{levels[k]}, 0.0f, 0, 0, 0.0f, base_targets);
                    if (k == 0) {
                        if (!yue2_aitk_joint::base_ar_ce(backend.value, model, sampled.batch, &ce_b, &tokens, error) ||
                            !yue2_aitk_joint::base_ar_ce(backend.value, model, sampled.batch, &ce_a, nullptr, error, &state.ar_adapters()) ||
                            !yue2_aitk_joint::nar_probe_prefix(backend.value, model, sampled.batch, &prefix_b, error) ||
                            !yue2_aitk_joint::nar_probe_prefix(backend.value, model, sampled.batch, &prefix_a, error, &state.ar_adapters())) return 1;
                    }
                    for (int adapted = 0; adapted < 2; ++adapted) {
                        std::vector<float> prediction;
                        if (!yue2_aitk_joint::nar_probe_predict(backend.value, model, adapted ? &state.nar_adapters() : nullptr, adapted ? prefix_a : prefix_b,
                                                                sampled.noisy_bf16, sampled.timestep_bf16, &prediction, error)) return 1;
                        double sq = 0.0;
                        for (size_t j = 0; j < prediction.size(); ++j) { const double d = double(prediction[j]) - sampled.target_f32[j]; sq += d * d; }
                        (adapted ? mse_a : mse_b)[k] = prediction.empty() ? 0.0 : sq / double(prediction.size());
                    }
                }
                const double m_b = (mse_b[0] + mse_b[1] + mse_b[2]) / 3.0, m_a = (mse_a[0] + mse_a[1] + mse_a[2]) / 3.0;
                if (!std::isfinite(ce_a) || !std::isfinite(m_a) || !std::isfinite(m_b)) { fail(error, "nonfinite held-out loss"); return 1; }
                ar_b += ce_b; ar_a += ce_a; nar_b += m_b; nar_a += m_a; arw_b += ce_b * double(tokens); arw_a += ce_a * double(tokens); tokens_total += tokens;
                std::ostringstream line; line.precision(9);
                line << "{\"stage\":\"eval_adapted\",\"item\":" << i << ",\"id\":\"" << esc(item.id) << "\",\"window\":" << window << ",\"ar_tokens\":" << tokens
                     << ",\"ar_ce_base\":" << ce_b << ",\"ar_ce_adapted\":" << ce_a << ",\"nar_mse_base\":" << m_b << ",\"nar_mse_adapted\":" << m_a
                     << ",\"nar_mse_adapted_t\":[" << mse_a[0] << "," << mse_a[1] << "," << mse_a[2] << "]}\n";
                out << line.str() << std::flush; std::cout << line.str() << std::flush;
            }
            const double n = double(eval_idx.size());
            std::ostringstream summary; summary.precision(9);
            summary << "{\"stage\":\"eval_adapted_summary\",\"items\":" << eval_idx.size() << ",\"adapter\":\"" << config.adapter_type << "\",\"step\":" << completed
                    << ",\"held_out\":" << (config.eval_dataset.empty() && config.holdout_items.empty() ? "false" : "true")
                    << ",\"ar_ce_token_mean_base\":" << (tokens_total ? arw_b / tokens_total : 0.0) << ",\"ar_ce_token_mean_adapted\":" << (tokens_total ? arw_a / tokens_total : 0.0)
                    << ",\"ar_ce_mean_base\":" << ar_b / n << ",\"ar_ce_mean_adapted\":" << ar_a / n
                    << ",\"nar_mse_mean_base\":" << nar_b / n << ",\"nar_mse_mean_adapted\":" << nar_a / n
                    << ",\"nar_timesteps\":[250,500,750],\"nar_window\":" << eval_window << ",\"ar_targets\":\"" << config.ar_targets << "\"}\n";
            out << summary.str() << std::flush; std::cout << summary.str() << std::flush;
            event("done");
            return 0;
        }
        std::ofstream jsonl(std::filesystem::u8path(config.output) / "train.jsonl", std::ios::binary);
        if (!jsonl) { fail(error, "cannot create training JSONL"); return 1; }
        // The planner's KL at the moment a checkpoint is written, for meters.json.
        std::vector<double> kl_recent = resume_binding.kl_history;
        // An unfrozen planner puts the joint gradient norm (~10x the decoder's
        // alone) against a decoder-only baseline: every step would read as a
        // spike. Restart the guard's window, as the freeze does.
        // Only the FIRST unfreeze (the record still says frozen) restarts the
        // window; later segments keep theirs, or the guard is unarmed for 20
        // steps after every rung (a 19.9 spike at step 527 went through).
        // A pending gate freeze, consumed above, starts them over as
        // freeze_here does: the record's norms and skips are joint ones.
        const bool first_unfreeze_guard = (config.unfreeze_planner && resume_binding.planner_frozen_at >= 0) || pending_freeze;
        std::vector<double> gnorm_window = first_unfreeze_guard ? std::vector<double>{} : resume_binding.gnorm_history;
        std::vector<double> spike_steps = first_unfreeze_guard ? std::vector<double>{} : resume_binding.spike_steps;
        std::vector<double> recon_history = config.recon_reset ? std::vector<double>{} : resume_binding.recon_history;
        int last_saved = -1;
        // Declared before save_checkpoint, which writes them into the resume
        // record; seeded from it so a resumed segment can stop at once.
        std::vector<double> loss_window = config.target_loss > 0.0f ? resume_binding.loss_history : std::vector<double>{};
        // The first unfreeze starts the KL window over: the record's window is
        // the planner's pre-freeze history, and a trend fitted across that
        // gap and the new joint steps extrapolates far past the real KL (a
        // 2.38 reading at KL ~1.4 ended a refinement at once).
        const bool first_unfreeze = config.unfreeze_planner && resume_binding.planner_frozen_at >= 0;
        int unfrozen_at = first_unfreeze ? completed : resume_binding.unfrozen_at;
        double rung_lr_mult = resume_binding.rung_lr_mult;
        const bool wsd = config.lr_schedule == "wsd";
        int lr_decaying_from = wsd ? resume_binding.lr_decaying_from : -1;
        // Whether anything reads the planner's KL to base when --kl-weight is
        // 0: the stops, the rungs, the checkpoint meters. Otherwise the joint
        // step skips the frozen teacher forward (yue2-aitk-joint-step.h).
        const bool measure_kl = config.target_kl > 0.0f || config.kl_checkpoint_every > 0.0f || config.nar_drift || config.target_loss > 0.0f;
        if (!config.fixture_replay.empty()) {
            yue2_aitk_fixture::Args fa;
            fa.dir = std::filesystem::u8path(config.fixture_replay);
            fa.kl_weight = config.kl_weight; fa.ar_loss_weight = config.ar_loss_weight;
            fa.beta1 = config.beta1; fa.beta2 = config.beta2; fa.lr = config.lr; fa.weight_decay = config.weight_decay;
            if (!yue2_aitk_fixture::run(fa, backend.value, model, state, use_lm ? nullptr : adamw.get(),
                                        use_lm ? &lm->opt : nullptr, use_lm ? lm->osched : nullptr, error)) return 1;
            return 0;
        }
        // wsd: start the tail now (idempotent). The stop that asked for it acts
        // when the tail ends.
        auto start_tail = [&](const char * why) {
            if (lr_decaying_from >= 0) return;
            lr_decaying_from = completed;
            std::fprintf(stderr, "[yue2-aitk] %s at step %d: learning-rate tail of %d steps before acting on it\n", why, completed, config.lr_decay_steps);
            event("lr_decay", completed);
        };
        const auto in_tail = [&]() { return lr_decaying_from >= 0; };
        std::vector<double> kl_window = config.target_kl > 0.0f && !first_unfreeze ? resume_binding.kl_history : std::vector<double>{};
        // KL rungs (--kl-checkpoint-every): the next reading that earns a
        // checkpoint, set from the first reading; the reading itself goes into
        // meters.json as kl_reading.
        double next_kl_mark = resume_binding.kl_mark_last > 0.0 ? resume_binding.kl_mark_last + config.kl_checkpoint_every : -1.0, last_kl_reading = -1.0, kl_mark_last = resume_binding.kl_mark_last;
        bool rung_checkpoint = false;  // the checkpoint being written is a KL rung
        // After the first unfreeze the window starts empty; rather than 30
        // blind steps (the KL climbed 0.92 -> 1.64 in them and skipped four
        // rungs), read the plain mean of what is there from 5 fresh steps.
        const bool partial_readings = first_unfreeze;
        auto save_checkpoint = [&](int step) -> bool {
            if (step == last_saved) return true;
            event("checkpoint_stage", step);
            const auto final_dir = std::filesystem::u8path(config.output) / ("checkpoint-step" + std::to_string(step));
            const auto temp_dir = std::filesystem::u8path(config.output) / (".checkpoint-step" + std::to_string(step) + ".tmp");
            std::error_code save_ec; if (std::filesystem::exists(final_dir, save_ec) || std::filesystem::exists(temp_dir, save_ec) || !std::filesystem::create_directory(temp_dir, save_ec) || save_ec) return false;
            const auto adapter = temp_dir / "adapter.safetensors"; const auto resume = temp_dir / "optimizer.resume";
            if (config.nar_drift) {
                double drift = 0.0, recon = 0.0;
                if (!measure_drift(&state.nar_adapters(), false, &drift, &recon)) return false;
                double kl = -1.0;
                if (!kl_recent.empty()) { kl = 0.0; for (double v : kl_recent) kl += v; kl /= double(kl_recent.size()); }
                std::ostringstream meters;
                meters << std::setprecision(9) << "{\"stage\":\"meters\",\"step\":" << step << ",\"nar_drift\":" << drift << ",\"nar_recon\":" << recon;
                if (kl >= 0.0) meters << ",\"ar_kl_mean20\":" << kl;
                if (last_kl_reading >= 0.0) meters << ",\"kl_reading\":" << last_kl_reading;
                if (rung_checkpoint) meters << ",\"kl_rung\":true";
                meters << ",\"planner_frozen\":" << (planner_frozen_at >= 0 ? "true" : "false") << "}\n";
                std::ofstream(temp_dir / "meters.json", std::ios::binary) << meters.str();
                jsonl << meters.str(); jsonl.flush();
                std::cout << meters.str() << std::flush;
                if (planner_frozen_at >= 0) recon_history.push_back(recon);
            } else {
                // No drift meters: still record the freeze, so the ladder and
                // the adapter list can tell a frozen checkpoint's AR (GH #346).
                std::ofstream(temp_dir / "meters.json", std::ios::binary) << "{\"stage\":\"meters\",\"step\":" << step
                    << ",\"planner_frozen\":" << (planner_frozen_at >= 0 ? "true" : "false") << "}\n";
            }
            const std::string sampler_state = sampler.export_rng_state();
            if (sampler_state.empty()) return false;
            // ponytail: one fp32 copy (larger than the AR file) per best step
            // that a checkpoint lands after; a gate cadence that is a divisor
            // of --save-every leaves only the stale readings before the freeze.
            const bool best_copy = planner_frozen_at < 0 && !best_planner.empty() && gate.best_step != step;
            if (best_copy && !yue2_aitk_planner_best::publish(temp_dir / yue2_aitk_planner_best::kFile, best_file_step == gate.best_step ? best_file : std::filesystem::path{},
                                                              state, best_planner, gate.best_step)) return false;
            const std::string metadata = make_resume_meta(checkpoint_hash.hex(), dataset_hash.hex(), source_hash.hex(), config.seed, config.cuda_index, step, cursor, order, sampler_state, cursor_weight,
                config, use_lm ? lm->opt.opt_iter : 0, use_lm ? lm->opt.prodigy_d : 0.0, use_lm ? lm->opt.prodigy_r : 0.0, kl_window, loss_window, planner_frozen_at, gnorm_window, spike_steps, recon_history, kl_mark_last, unfrozen_at, rung_lr_mult, lr_decaying_from, gate, frozen_reason, planner_restored_from);
            if (metadata.empty()) return false;
            const auto ar_file = std::filesystem::u8path(joint_weight_name(dataset.trigger, "ar", step));
            if (!state.export_snapshot(adapter.u8string().c_str(), step, error, (temp_dir / ar_file).u8string().c_str(), (temp_dir / std::filesystem::u8path(joint_weight_name(dataset.trigger, "nar", step))).u8string().c_str(), dataset.trigger, config.caption_dropout, adapter_meta)) return false;
            // ponytail: the AR is still written, compared and then replaced by
            // the link; skip the write if checkpoint time ever matters.
            std::error_code ar_ec;
            if (planner_frozen_at >= 0 && std::filesystem::exists(frozen_ar, ar_ec) && !yue2_aitk_planner_best::link_same_tensors(frozen_ar, temp_dir / ar_file))
                std::fprintf(stderr, "[yue2-aitk] note: step %d keeps its own AR file (not linked to %s)\n", step, frozen_ar.u8string().c_str());
            if (use_lm) {
                yue2_aitk::HostStateSnapshot snap; snap.step = step;
                const auto named = state.named_tensors();
                snap.names.resize(named.size()); snap.elements.resize(named.size()); snap.parameters.resize(named.size());
                snap.state1_fp32.resize(named.size()); snap.state2_fp32.resize(named.size()); snap.state3_fp32.resize(named.size()); snap.state4_fp32.resize(named.size());
                snap.state1_u8.resize(named.size()); snap.state2_u8.resize(named.size()); snap.state3_u8.resize(named.size()); snap.state4_u8.resize(named.size());
                snap.absmax1.resize(named.size()); snap.absmax2.resize(named.size()); snap.absmax3.resize(named.size()); snap.absmax4.resize(named.size());
                const LmOptim & o = lm->opt;
                for (size_t i = 0; i < named.size(); ++i) {
                    const size_t n = (size_t) ggml_nelements(named[i].parameter);
                    snap.names[i] = named[i].name; snap.elements[i] = n;
                    snap.parameters[i].resize(n);
                    ggml_backend_synchronize(backend.value);
                    ggml_backend_tensor_get(named[i].parameter, snap.parameters[i].data(), 0, n * sizeof(float));
                    auto store = [&](int slot, ggml_tensor * t) -> bool {
                        if (!t) return true;
                        std::vector<float> values(n);
                        ggml_backend_tensor_get(t, values.data(), 0, values.size() * sizeof(float));
                        ggml_backend_synchronize(backend.value);
                        for (float v : values) if (!std::isfinite(v)) return false;
                        // F32 as held: 8-bit storage zeroed small second moments.
                        switch (slot) {
                            case 1: snap.state1_fp32[i] = std::move(values); break;
                            case 2: snap.state2_fp32[i] = std::move(values); break;
                            case 3: snap.state3_fp32[i] = std::move(values); break;
                            default: snap.state4_fp32[i] = std::move(values); break;
                        }
                        return true;
                    };
                    if (!store(1, o.mom_m[i]) || !store(2, o.mom_v[i]) || !store(3, o.pg_s.empty() ? nullptr : o.pg_s[i]) || !store(4, o.pg_x0.empty() ? nullptr : o.pg_x0[i])) return false;
                }
                if (!yue2_aitk::yue2_aitk_write_resume_v2(resume.u8string().c_str(), snap, metadata)) return false;
            } else {
                if (!yue2_aitk::yue2_aitk_write_resume(resume.u8string().c_str(), adamw->capture(), metadata)) return false;
            }
            std::filesystem::rename(temp_dir, final_dir, save_ec);
            if (!save_ec) {
                last_saved=step; event("checkpoint", step);
                if (best_copy) { best_file = final_dir / yue2_aitk_planner_best::kFile; best_file_step = gate.best_step; }
                if (planner_frozen_at >= 0) frozen_ar = final_dir / ar_file;
            }
            return !save_ec;
        };
        auto freeze_here = [&](const char * reason) -> bool {
            // The gate's freeze keeps its best planner; a KL freeze keeps the
            // planner that reached the target.
            if (!std::strcmp(reason, "planner_ce") && !restore_best_planner()) return false;
            best_planner = {};
            // Freeze first, so the checkpoint's resume record already says
            // frozen and resumes decoder-only.
            planner_frozen_at = completed; frozen_reason = reason;
            state.freeze_planner();
            // The decoder's gradient norm alone is ~10x below the joint one,
            // so the spike guard's baseline starts over.
            gnorm_window.clear(); spike_steps.clear();
            if (!save_checkpoint(completed)) return false;
            frozen_event(reason);
            return true;
        };
        auto freeze_at_kl = [&](double reading) -> bool {
            if (!freeze_here("kl")) return false;
            std::fprintf(stderr, "[yue2-aitk] planner reached KL %.4g at step %d: frozen; decoder-only until step %d\n", reading, completed, end_step());
            return true;
        };
        // The gate's reading: the live planner's CE on every held-out song,
        // token-weighted. The --eval-adapted draws (its seed formula, lead
        // sheet kept, no dropout) on samplers of their own, so the training
        // RNG and the optimizer are never touched; the forward keeps no tape
        // and its head gradient lands in scratch.
        const auto held_out_planner_ce = [&](double * ce, size_t * tokens) -> bool {
            const std::int64_t eval_window = PlannerGate::eval_window(config);
            const std::uint64_t eval_seed = config.eval_seed_set ? config.eval_seed : config.seed;
            std::vector<std::pair<double, size_t>> songs;
            for (const size_t i : config.holdout_items) {
                const auto & item = dataset.items[i];
                size_t window = eval_window > 0 ? (size_t) eval_window : item.song.semantic_tokens.size();
                {
                    const auto & p = item.prompt;
                    const size_t used = std::max({p.retained_prefix_ids.size() + p.abc_ids.size(), p.dropped_prefix_ids.size(),
                                                  p.retained_nocap_prefix_ids.size() + p.abc_ids.size(), p.dropped_nocap_prefix_ids.size()}) + 5;
                    const size_t fit = used < yue2_aitk::dataset_detail::kMaxFrames ? (yue2_aitk::dataset_detail::kMaxFrames - used) / 2 : 1;
                    window = std::max<size_t>(1, std::min(window, fit));
                }
                yue2_aitk::Yue2NativeSampler item_sampler(eval_seed * 1000003ull + 104729ull * (i + 1));
                auto sampled = item_sampler.sample(item.song, item.prompt, window, std::vector<float>{250.0f}, 0.0f, 0, 0, 0.0f, base_targets);
                double item_ce = 0.0; size_t item_tokens = 0;
                if (!yue2_aitk_joint::base_ar_ce(backend.value, model, sampled.batch, &item_ce, &item_tokens, error, &state.ar_adapters())) return false;
                songs.emplace_back(item_ce, item_tokens); *tokens += item_tokens;
            }
            *ce = PlannerGate::token_mean(songs);
            return true;
        };
        if (config.planner_gate_every > 0)
            std::fprintf(stderr, "[yue2-aitk] planner gate: every %d updates on %zu held-out songs; past %d epochs, %d readings not below best - %.3g freeze it, then %d decoder steps\n",
                         config.planner_gate_every, config.holdout_items.size(), config.planner_gate_min_epochs, config.planner_gate_patience,
                         (double) config.planner_gate_epsilon, config.nar_extra_steps);
        bool audio_skip_warned = false;
        while (completed < end_step()) {
            if (yue2_aitk_cancel_requested()) {
                if (completed > 0 && !save_checkpoint(completed)) { fail(error, "cancel checkpoint publication failed"); return 1; }
                event("cancelled", completed); return 130;
            }
            yue2_aitk_joint::Metrics metrics;
            yue2_aitk_joint::Input input;
            using Clock = std::chrono::steady_clock;
            const auto step_start = Clock::now();
            auto stage_start = step_start;
            std::string previous_stage;
            std::vector<std::pair<std::string,double>> stage_times;
            const yue2_aitk_graph::GemmCounts gemm_seen = yue2_aitk_graph::gemm_counts();
            const auto finish_stage = [&]() {
                const auto now = Clock::now();
                if (!previous_stage.empty()) {
                    const double ms = std::chrono::duration<double,std::milli>(now-stage_start).count();
                    // --grad-accum repeats every stage once a song: one key each.
                    auto it = std::find_if(stage_times.begin(), stage_times.end(), [&](const std::pair<std::string,double> & p) { return p.first == previous_stage; });
                    if (it == stage_times.end()) stage_times.emplace_back(previous_stage, ms); else it->second += ms;
                }
                stage_start = now;
            };
            // --grad-accum: N songs' gradients summed into one update. Every
            // micro-step draws its own song, crop, timestep and dropouts from
            // the same RNG stream, so N = 1 is the stream every run before had.
            yue2_aitk_joint::Metrics sum;
            int audio_steps = 0;
            for (int micro = 0; micro < config.grad_accum; ++micro) {
            const std::vector<float> schedule = sampler.sigmoid_schedule(1000);
            const auto & item = dataset.items[order[cursor]];
            // Decoder window: --nar-crop-frames (0 = whole song), clamped so the
            // longest prefix + lead sheet + 2 x window (+5 control tokens)
            // fits the context. 1500 on a normal song is the reference crop.
            size_t window = config.nar_crop_frames > 0 ? (size_t) config.nar_crop_frames : item.song.semantic_tokens.size();
            {
                // The pairs the sampler can draw: a retained prefix carries the
                // lead sheet, a dropped one does not (as the dataset check).
                const auto & p = item.prompt;
                const size_t used = std::max({p.retained_prefix_ids.size() + p.abc_ids.size(), p.dropped_prefix_ids.size(),
                                              p.retained_nocap_prefix_ids.size() + p.abc_ids.size(), p.dropped_nocap_prefix_ids.size()}) + 5;
                const size_t fit = used < yue2_aitk::dataset_detail::kMaxFrames ? (yue2_aitk::dataset_detail::kMaxFrames - used) / 2 : 1;
                window = std::max<size_t>(1, std::min(window, fit));
            }
            auto sampled = sampler.sample(item.song, item.prompt, window, schedule, config.abc_dropout, (size_t) config.ar_crop_frames, 999, config.caption_dropout, base_targets,
                                          config.text_dropout, config.lyric_dropout, config.uncond_dropout);
            input = yue2_aitk_joint::Input{}; input.batch = &sampled.batch; input.noisy_latents = sampled.noisy_bf16;
            input.flow_target = sampled.target_f32; input.timestep = sampled.timestep_bf16;
            std::vector<float> audio_ref;
            const bool audio_ready = [&]() {
                if (!audio.al_ready || input.timestep > config.audio_tmax) return false;
                const int64_t frames = (int64_t) sampled.batch.nar.semantic_tokens.size(), W = audio.al.win();
                if (frames < W) {
                    if (!audio_skip_warned) { audio_skip_warned = true; std::fprintf(stderr, "[yue2-audio] warning: crop has %lld frames, shorter than the %lld-frame audio window; the audio term is skipped on these steps\n", (long long) frames, (long long) W); }
                    return false;
                }
                const auto sit = audio_sources.find(item.id);
                if (sit == audio_sources.end() || !sit->second.has_gain) {
                    if (!audio_skip_warned) { audio_skip_warned = true; std::fprintf(stderr, "[yue2-audio] warning: no source audio or loudness gain for item %s; the audio term is skipped\n", item.id.c_str()); }
                    return false;
                }
                const int64_t s0 = (frames - W) / 2;
                const int64_t fstart = (int64_t) sampled.crop.start + s0;
                std::string rerr;
                const std::vector<float> * track = yue2_al_ref_track(&audio.refc, sit->second.path, sit->second.gain_db, &rerr);
                if (!track) {
                    if (!audio_skip_warned) { audio_skip_warned = true; std::fprintf(stderr, "[yue2-audio] warning: cannot decode reference audio %s (%s); the audio term is skipped\n", sit->second.path.c_str(), rerr.c_str()); }
                    return false;
                }
                if (!yue2_al_ref_slice(*track, (fstart + audio.al.margin) * audio.al.ratio, audio.al.samples(), &audio_ref)) {
                    if (!audio_skip_warned) { audio_skip_warned = true; std::fprintf(stderr, "[yue2-audio] warning: reference slice is out of range for %s (item %s); the audio term is skipped\n", sit->second.path.c_str(), item.id.c_str()); }
                    return false;
                }
                input.audio_s0 = s0; input.audio_win = W; input.audio_weight = config.audio_loss;
                input.audio_aux_grad = [&](const std::vector<float> & x0_hat, std::vector<float> * g, float * aux, std::string * e) {
                    return yue2_aitk::audio::aux_grad(audio.sched, audio.al, x0_hat, audio_ref, g, aux, e);
                };
                return true;
            }();
            input.kl_weight = config.kl_weight;
            input.ar_loss_weight = config.ar_loss_weight; input.beta1 = config.beta1; input.beta2 = config.beta2;
            input.measure_kl = measure_kl;
            input.accumulate = micro > 0; input.finalize = micro + 1 == config.grad_accum;
            input.accum_scale = 1.0f / (float) config.grad_accum;
            // AdamW: constant rate after an optional linear warmup. No cosine
            // here on purpose — the LmOptim branch below has always decayed and
            // this branch has always been flat; keeping it flat means a run
            // that never passed --warmup is byte-identical to before.
            {
                double lr = (double) config.lr;
                if (config.warmup > 0 && completed < config.warmup) lr *= (double)(completed + 1) / (double)config.warmup;
                if (config.lr_scale != 1.0f) lr *= (double) config.lr_scale;
                input.adamw_lr = (float) lr;
                input.adamw_weight_decay = config.weight_decay;
                // Armed once 20 applied norms are in the window.
                if (config.spike_factor > 0.0f && gnorm_window.size() >= 20) {
                    std::vector<double> sorted = gnorm_window; std::sort(sorted.begin(), sorted.end());
                    input.skip_above = (double) config.spike_factor * sorted[sorted.size() / 2];
                }
            }
            if(cursor_weight>0 && !item.prompt.cursor.instrumental && item.prompt.cursor.enabled) {
                const auto & binding=item.prompt.cursor;
                input.cursor_weight=cursor_weight;
                // Four prefixes, four lyric-start columns: the head length is
                // what moves j0, and the trigger-only heads are shorter.
                if (sampled.caption_retained) input.lyric_start=sampled.abc_retained?binding.j0_full:binding.j0_off;
                else input.lyric_start=sampled.abc_retained?binding.j0_full_nocap:binding.j0_off_nocap;
                input.lyric_count=binding.L;
                const auto & ranges=sampled.caption_retained
                    ? (sampled.abc_retained?binding.full_frame_ranges:binding.off_frame_ranges)
                    : (sampled.abc_retained?binding.full_nocap_frame_ranges:binding.off_nocap_frame_ranges);
                input.cursor_frames.reserve(ranges.size());
                for(const auto & range:ranges) input.cursor_frames.emplace_back(range.first,range.last);
            }
            if (use_lm) {
                // --lr-schedule (default: linear warmup, then cosine to zero).
                // Prodigy's base_lr is the schedule multiplier on its own d
                // (gamma), as in the Legacy trainers.
                // wsd: the tail that ends a run at the step cap starts
                // lr_decay_steps before it.
                if (wsd && !in_tail() && completed >= end_step() - config.lr_decay_steps) start_tail("step cap ahead");
                double lr = (config.optimizer == "prodigy") ? 1.0 : (double) config.lr;
                lr *= yue2_aitk_runtime::lr_schedule_multiplier(config, completed, lr_decaying_from);
                // wsd: the decoder re-warms after a freeze (the tail left the rate at zero).
                if (wsd && !in_tail() && planner_frozen_at >= 0 && config.warmup > 0 && completed - planner_frozen_at < config.warmup)
                    lr *= (double)(completed - planner_frozen_at + 1) / (double)config.warmup;
                if (config.lr_scale != 1.0f) lr *= (double) config.lr_scale;
                if (unfrozen_at >= 0) {
                    // Refinement pacing: warm up from the unfreeze, then the
                    // adaptive multiplier (halved whenever a rung was jumped).
                    const int since = completed - unfrozen_at;
                    if (config.refine_warmup > 0 && since < config.refine_warmup) lr *= (double)(since + 1) / (double) config.refine_warmup;
                    lr *= rung_lr_mult;
                }
                lm->opt.base_lr = (float)lr;
            }
            if (!yue2_aitk_joint::run(backend.value, model, state, use_lm ? nullptr : adamw.get(), input, &metrics, error,
                [&](const char * stage) { finish_stage(); previous_stage=stage; event(stage, completed + 1); },
                use_lm ? &lm->opt : nullptr, use_lm ? lm->osched : nullptr)) return 1;
            ggml_backend_synchronize(backend.value);
            finish_stage();
            if (++cursor == order.size()) { sampler.rng().shuffle(order); cursor=0; }
            sum.ar_ce += metrics.ar_ce; sum.ar_kl += metrics.ar_kl; sum.nar_mse += metrics.nar_mse;
            if (audio_ready) { sum.nar_audio += metrics.nar_audio; audio_steps++; }
            sum.cursor_ce += metrics.cursor_ce; sum.cursor_frames += metrics.cursor_frames;
            input.batch = nullptr;  // `sampled` ends with this micro-step
            }
            if (config.grad_accum > 1) {
                // The update's losses are the mean over its songs; the norm,
                // skip flag and step come from the finalizing micro-step.
                const double n = (double) config.grad_accum;
                metrics.ar_ce = sum.ar_ce / n; metrics.ar_kl = sum.ar_kl / n; metrics.nar_mse = sum.nar_mse / n;
                metrics.nar_audio = audio_steps ? sum.nar_audio / audio_steps : 0.0;
                metrics.cursor_ce = sum.cursor_ce / n; metrics.cursor_frames = sum.cursor_frames;
            } else {
                metrics.nar_audio = audio_steps ? sum.nar_audio / audio_steps : 0.0;
            }
            const double step_ms=std::chrono::duration<double,std::milli>(Clock::now()-step_start).count();
            ++completed;
            if (metrics.step != completed) { fail(error, "optimizer update count mismatch"); return 1; }
            gate.draws += config.grad_accum;
            std::ostringstream line;
            line << std::setprecision(17) << "{\"stage\":\"joint\",\"step\":" << metrics.step;
            // Frozen steps have no planner objective, so no AR numbers: a
            // repeated or zero KL would read as a real measurement.
            if (planner_frozen_at >= 0) line << ",\"planner_frozen\":true";
            else line << ",\"ar_ce\":" << metrics.ar_ce << ",\"ar_kl\":" << metrics.ar_kl;
            line << ",\"nar_mse\":" << metrics.nar_mse;
            if (audio_steps > 0) line << ",\"nar_audio\":" << metrics.nar_audio;
            line << ",\"gradient_norm\":" << metrics.gradient_norm;
            if (use_lm) line << ",\"lr\":" << lm->opt.base_lr;
            if (in_tail()) line << ",\"lr_tail\":true";
            if (metrics.skipped) line << ",\"spike_skipped\":true";
            if (planner_frozen_at < 0) line << ",\"cursor_ce\":" << metrics.cursor_ce << ",\"cursor_weight\":" << cursor_weight
                   << ",\"cursor_frames\":" << metrics.cursor_frames;
            line
                   << ",\"step_ms\":" << step_ms
                   << ",\"gemm\":\"" << (yue2_aitk_graph::strict_f32() ? "strict-f32" : "bf16")
                   << "\",\"gemm_bf16\":" << (yue2_aitk_graph::gemm_counts().bf16 - gemm_seen.bf16)
                   << ",\"gemm_f32\":" << (yue2_aitk_graph::gemm_counts().f32 - gemm_seen.f32)
                   << ",\"attention_forward\":\"" << (attention_precision?attention_precision(0):"unknown")
                   << "\",\"attention_backward\":\"" << (attention_precision?attention_precision(1):"unknown")
                   << "\",\"stage_ms\":{";
            for (size_t i=0;i<stage_times.size();++i) {
                if(i) line << ',';
                line << '"' << stage_times[i].first << "\":" << stage_times[i].second;
            }
            line << "}}\n";
            jsonl << line.str();
            std::cout << line.str() << std::flush;
            if (yue2_aitk_prof::on()) {
                std::ostringstream prof;
                prof << std::setprecision(6) << "{\"stage\":\"host_profile\",\"step\":" << metrics.step << ",\"ms\":{";
                bool first = true;
                for (const auto & kv : yue2_aitk_prof::totals()) { prof << (first ? "" : ",") << '"' << kv.first << "\":" << kv.second; first = false; }
                prof << "}}\n";
                std::cerr << prof.str() << std::flush;
                yue2_aitk_prof::totals().clear();
            }
            if (!jsonl.flush()) { fail(error, "training JSONL write failed"); return 1; }
            // Held-out planner gate: the reading comes before every stop that
            // writes this step's checkpoint, so each record carries it. The
            // freeze it asks for waits below the spike stop, which keeps
            // precedence; a record that stop ends on keeps the verdict pending.
            bool gate_fired = false;
            if (planner_frozen_at < 0 && PlannerGate::due(config, completed)) {
                const auto t0 = Clock::now();
                double ce = 0.0; size_t tokens = 0;
                if (!held_out_planner_ce(&ce, &tokens)) return 1;
                const double epoch = PlannerGate::epochs(gate.draws, order.size());
                const auto verdict = gate.observe(config, completed, epoch, ce);
                if (verdict == PlannerGate::Verdict::nonfinite) { fail(error, "nonfinite held-out planner CE"); return 1; }
                if (gate.best_step == completed) best_planner = state.copy_planner();
                std::ostringstream reading; reading << std::setprecision(9)
                    << "{\"stage\":\"planner_gate\",\"step\":" << completed << ",\"epoch\":" << epoch << ",\"ce\":" << ce
                    << ",\"best\":" << gate.best << ",\"best_step\":" << gate.best_step << ",\"stale\":" << gate.stale
                    << ",\"patience\":" << config.planner_gate_patience << ",\"armed\":" << (epoch >= double(config.planner_gate_min_epochs) ? "true" : "false")
                    << ",\"items\":" << config.holdout_items.size() << ",\"tokens\":" << tokens
                    << ",\"ms\":" << std::chrono::duration<double, std::milli>(Clock::now() - t0).count() << "}\n";
                jsonl << reading.str(); std::cout << reading.str() << std::flush;
                if (!jsonl.flush()) { fail(error, "training JSONL write failed"); return 1; }
                gate_fired = verdict == PlannerGate::Verdict::fire;
            }
            if (config.spike_factor > 0.0f) {
                if (metrics.skipped) {
                    spike_steps.push_back(completed);
                    std::fprintf(stderr, "[yue2-aitk] step %d: gradient norm %.3g is a spike (limit %.3g); update skipped\n", completed, metrics.gradient_norm, input.skip_above);
                } else {
                    gnorm_window.push_back(metrics.gradient_norm);
                    if (gnorm_window.size() > 50) gnorm_window.erase(gnorm_window.begin());
                }
                while (!spike_steps.empty() && spike_steps.front() <= completed - config.spike_stop_window) spike_steps.erase(spike_steps.begin());
                if (config.spike_stop > 0 && (int) spike_steps.size() >= config.spike_stop) {
                    // Skipped updates never touched the weights, so this step's
                    // weights are the last pre-spike state.
                    std::fprintf(stderr, "[yue2-aitk] %zu spikes within %d steps: stopping at step %d\n", spike_steps.size(), config.spike_stop_window, completed);
                    if (!save_checkpoint(completed)) { fail(error, "spike-stop checkpoint publication failed"); return 1; }
                    event("spike_stop", completed);
                    event("target", completed);
                    event("done", completed);
                    return 0;
                }
            }
            // wsd: the tail has run out, so act on the stop that started it.
            // A tail that ends at the step cap needs nothing: the loop ends.
            if (wsd && in_tail() && completed >= lr_decaying_from + config.lr_decay_steps && completed < end_step()) {
                lr_decaying_from = -1;
                if (planner_frozen_at < 0 && config.target_kl > 0.0f && config.nar_extra_steps > 0) {
                    if (!freeze_at_kl(last_kl_reading)) { fail(error, "planner-freeze checkpoint publication failed"); return 1; }
                } else {
                    if (!save_checkpoint(completed)) { fail(error, "target checkpoint publication failed"); return 1; }
                    event("target", completed);
                    event("done", completed);
                    return 0;
                }
            }
            if (planner_frozen_at < 0) {
                kl_recent.push_back(metrics.ar_kl);
                if (kl_recent.size() > 20) kl_recent.erase(kl_recent.begin());
            }
            // The gate's freeze. It leaves the KL stop nothing to read.
            if (gate_fired) {
                if (!freeze_here("planner_ce")) { fail(error, "planner-freeze checkpoint publication failed"); return 1; }
                std::fprintf(stderr, "[yue2-aitk] held-out planner CE has not beaten %.4f (step %d) in %d readings: planner frozen at step %d; decoder-only until step %d\n",
                             gate.best, gate.best_step, gate.stale, completed, end_step());
            }
            if (config.target_loss > 0.0f && planner_frozen_at < 0) {
                // Same composite the server reports: AR CE + weighted KL + NAR
                // MSE + weighted cursor CE. The window must be full before a
                // stop, so the earliest stop is at step target_loss_window.
                const double composite = metrics.ar_ce + (double) config.kl_weight * metrics.ar_kl + metrics.nar_mse + metrics.cursor_ce * (double) cursor_weight;
                loss_window.push_back(composite);
                while (static_cast<int>(loss_window.size()) > config.target_loss_window) loss_window.erase(loss_window.begin());
                if (static_cast<int>(loss_window.size()) == config.target_loss_window) {
                    double sum = 0.0;
                    for (double v : loss_window) sum += v;
                    if (sum / (double) config.target_loss_window <= (double) config.target_loss) {
                        if (!save_checkpoint(completed)) { fail(error, "target checkpoint publication failed"); return 1; }
                        event("target", completed);
                        event("done", completed);
                        return 0;
                    }
                }
            }
            if (config.target_kl > 0.0f && planner_frozen_at < 0) {
                // Same window as the composite stop, on the planner's KL to
                // base alone. The stop is "at or above": the adapter has moved
                // as far from the base as the recipe allows.
                kl_window.push_back(metrics.ar_kl);
                const bool trend = config.target_kl_mode == "trend";
                const int keep = trend ? kKlTrendWindow : config.target_loss_window;
                while (static_cast<int>(kl_window.size()) > keep) kl_window.erase(kl_window.begin());
                const bool partial = partial_readings && static_cast<int>(kl_window.size()) < keep && kl_window.size() >= 5;
                if (static_cast<int>(kl_window.size()) == keep || partial) {
                    double sum = 0.0;
                    for (double v : kl_window) sum += v;
                    const double reading = partial ? sum / (double) kl_window.size() : trend ? trend_at_end(kl_window) : sum / (double) keep;
                    last_kl_reading = reading;
                    if (config.kl_checkpoint_every > 0.0f) {
                        const double every = config.kl_checkpoint_every;
                        if (next_kl_mark < 0.0) next_kl_mark = (std::floor(reading / every) + 1.0) * every;
                        if (reading >= next_kl_mark && reading < (double) config.target_kl) {
                            if (config.rung_adaptive_lr && reading >= next_kl_mark + every) {
                                rung_lr_mult = std::max(0.05, rung_lr_mult * 0.5);
                                std::fprintf(stderr, "[yue2-aitk] KL %.3f jumped past rung %.2f: rate multiplier now %.3g\n", reading, next_kl_mark, rung_lr_mult);
                            }
                            kl_mark_last = next_kl_mark;  // into this checkpoint's record
                            rung_checkpoint = true;
                            const bool saved_rung = save_checkpoint(completed);
                            rung_checkpoint = false;
                            if (!saved_rung) { fail(error, "KL-rung checkpoint publication failed"); return 1; }
                            event("kl_mark", completed);
                            std::fprintf(stderr, "[yue2-aitk] KL %.3f reached at step %d: rung checkpoint\n", reading, completed);
                            while (next_kl_mark <= reading) next_kl_mark += every;
                            if (config.pause_on_kl_mark && completed < end_step()) { event("paused", completed); return 0; }
                        }
                    }
                    if (wsd && in_tail() && config.kl_overshoot_margin > 0.0f && reading >= (double) config.target_kl + (double) config.kl_overshoot_margin) {
                        // The anneal is carrying the planner past the target:
                        // act on the stop now rather than when the tail ends.
                        std::fprintf(stderr, "[yue2-aitk] KL %.3f is past the target %.3g by more than %.3g during the tail at step %d: acting now\n",
                                     reading, (double) config.target_kl, (double) config.kl_overshoot_margin, completed);
                        lr_decaying_from = -1;
                        if (config.nar_extra_steps > 0) {
                            if (!freeze_at_kl(reading)) { fail(error, "planner-freeze checkpoint publication failed"); return 1; }
                        } else {
                            if (!save_checkpoint(completed)) { fail(error, "target checkpoint publication failed"); return 1; }
                            event("target", completed);
                            event("done", completed);
                            return 0;
                        }
                    } else if (wsd && !in_tail() && reading < (double) config.target_kl && kl_window.size() >= 5) {
                        // Start the tail early enough that it ENDS at the
                        // target: a linear or cosine decay covers about half
                        // of what a flat rate would over the same steps.
                        const double slope = trend_slope(kl_window);
                        if (slope > 0.0 && reading + 0.5 * slope * (double) config.lr_decay_steps >= (double) config.target_kl) {
                            std::fprintf(stderr, "[yue2-aitk] KL %.3f rising %.4f a step: the target %.3g is about a tail away\n", reading, slope, (double) config.target_kl);
                            start_tail("KL target ahead");
                            if (!save_checkpoint(completed)) { fail(error, "KL-target checkpoint publication failed"); return 1; }
                        }
                    } else if (reading >= (double) config.target_kl && wsd) {
                        // wsd: anneal before acting (the trend gave no warning,
                        // or the margin is off). The un-annealed weights are
                        // saved too, for comparison; the record carries the
                        // tail, so a resume of it continues the tail.
                        if (!in_tail()) {
                            start_tail("KL target reached");
                            if (!save_checkpoint(completed)) { fail(error, "KL-target checkpoint publication failed"); return 1; }
                        }
                    } else if (reading >= (double) config.target_kl && config.nar_extra_steps > 0) {
                        if (!freeze_at_kl(reading)) { fail(error, "planner-freeze checkpoint publication failed"); return 1; }
                    } else if (reading >= (double) config.target_kl) {
                        if (!save_checkpoint(completed)) { fail(error, "target checkpoint publication failed"); return 1; }
                        event("target", completed);
                        event("done", completed);
                        return 0;
                    }
                }
            }
            poll_params(config, params_watch);
            if (completed % config.save_every == 0 || completed == end_step())
                if (!save_checkpoint(completed)) { fail(error, "checkpoint publication failed"); return 1; }
            // Decoder stop: the reconstruction meter has flattened over the
            // last recon_stop_window checkpoints of the frozen phase. The
            // checkpoint just written is the one kept.
            if (config.recon_target > 0.0f && planner_frozen_at >= 0 && completed % config.save_every == 0 && completed < end_step()
                && !recon_history.empty() && recon_history.back() <= (double) config.recon_target && !in_tail()) {
                std::fprintf(stderr, "[yue2-aitk] reconstruction %.4f at or under the target %.4f: decoder done, stopping at step %d\n", recon_history.back(), (double) config.recon_target, completed);
                if (wsd) start_tail("decoder done");
                else {
                    event("recon_stop", completed);
                    event("target", completed);
                    event("done", completed);
                    return 0;
                }
            }
            // The gain is read off a least-squares line through the last
            // recon_stop_window readings, not two end points: the meter
            // jitters by 0.2-0.5% a checkpoint, as much as the threshold, and
            // the two-point test stopped runs still improving 0.5-0.9% per 50
            // steps (four NAR follow-ups, 2026-09-26). A flat line still stops.
            const size_t recon_w = (size_t) std::max(3, (int) config.recon_stop_window);
            if (config.recon_stop > 0.0f && planner_frozen_at >= 0 && completed % config.save_every == 0 && completed < end_step()
                && recon_history.size() >= recon_w && !in_tail()) {
                const std::vector<double> tail(recon_history.end() - (std::ptrdiff_t) recon_w, recon_history.end());
                double mean = 0.0; for (double v : tail) mean += v; mean /= (double) recon_w;
                const double improvement = mean > 0.0 ? -trend_slope(tail) * (double) (recon_w - 1) / mean : 0.0;
                if (improvement < (double) config.recon_stop) {
                    std::fprintf(stderr, "[yue2-aitk] reconstruction trend %.2f%% over the last %d checkpoints (now %.4f): decoder done, stopping at step %d\n", 100.0 * improvement, (int) recon_w, recon_history.back(), completed);
                    if (wsd) start_tail("decoder done");
                    else {
                        event("recon_stop", completed);
                        event("target", completed);
                        event("done", completed);
                        return 0;
                    }
                }
            }
            if (config.pause_at > 0 && completed >= config.pause_at && completed < end_step()) {
                if (!save_checkpoint(completed)) { fail(error, "pause checkpoint publication failed"); return 1; }
                event("paused", completed);
                return 0;
            }
        }
        if (completed > 0 && !save_checkpoint(completed)) { fail(error, "final checkpoint publication failed"); return 1; }
        // A decoder budget that ended before --steps is an early stop, and the
        // server validates the last checkpoint off this event.
        if (planner_frozen_at >= 0 && completed < config.steps) event("target", completed);
        event("done", completed); return yue2_aitk_cancel_requested() ? 130 : 0;
    } catch (const std::exception & exception) { if (error) *error = exception.what(); return 1; }
}

int yue2_aitk_run(const Config & config, std::string * error) {
    try { return run_impl(config, error); }
    catch (const std::exception & exception) {
        if (error) *error = exception.what();
        return 1;
    }
}
} // namespace yue2_aitk_runtime

