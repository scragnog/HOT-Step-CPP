#pragma once

// Public, CUDA-independent seam for the YuE2 joint trainer. The parser and
// status contract are shared by ace-train and the CUDA runner; model loading
// and the training loop remain in yue2-aitk-runtime.cpp.

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>
#include <unordered_set>
#include <cstdlib>
#include <cmath>

namespace yue2_aitk_runtime {

struct Config {
    std::string checkpoint;
    std::string dataset;
    std::string output;
    std::string resume;
    std::int32_t steps = 0;
    std::int32_t save_every = 250;
    std::int32_t pause_at = 0; // absolute step; 0 disables preview pauses
    std::string params_file;   // JSON re-read between steps when it changes: rev, save_every, pause_at
    std::int32_t params_rev = 0; // the file revision these arguments already carry
    float cursor_weight = 0.08f;
    bool cursor_weight_explicit = false;
    std::uint64_t seed = 0;
    std::int32_t cuda_index = 0;  // the device index, whatever the backend
    std::string device_name = "CUDA0";  // ggml device name: CUDA0, Vulkan0, MTL0, CPU
    bool jsonl = true;
    std::int32_t rank = 32;
    float alpha = 32.0f;
    bool alpha_explicit = false;
    // "lora" (A/B pairs, the only value before 2026-09-22) or "lokr" (kron
    // factors, lokr-apply.h). Under lokr, --rank is unused and --alpha is the
    // LoKr alpha, defaulting to --lokr-dim (scale 1) when not given. The DiT
    // defaults (dim 512 / factor 6) are a trap at YuE2's dims: larger than a
    // rank-64 LoRA. dim 32 / factor 8 is 14 MB.
    // "dora" is LoRA plus a learned magnitude per output row (detached norm,
    // refreshed after every update); --rank and --alpha mean what they do
    // for lora.
    std::string adapter_type = "lora";
    std::int32_t lokr_dim = 32;
    std::int32_t lokr_factor = 8;
    // adamw keeps the native CUDA AdamW8bit optimizer; prodigy and muon run
    // through the shared ggml-graph LmOptim (same optimizer the Legacy
    // trainers use) with the trainer's external clip as the only clipper.
    // adamw-lm is AdamW on that LmOptim path (fp32 moments, the LmOptim
    // warmup+cosine schedule): a different implementation, not a refactor,
    // and the one the update modifiers below can act on.
    std::string optimizer = "adamw";
    // Cautious update mask (lm-optim.h): needs an LmOptim optimizer.
    bool cautious = false;
    float lr = 1e-4f;
    std::int32_t warmup = 0;
    float weight_decay = 1e-4f;
    float prodigy_d0 = 1e-6f;
    float muon_lr_scale = 1.0f;
    std::int32_t muon_ns_steps = 5;
    // 0 disables the target-loss stop; with it set, a windowed composite loss
    // at or below the target finishes the run early (steps remain the cap).
    float target_loss = 0.0f;
    std::int32_t target_loss_window = 20;
    // 0 disables the AR-KL stop; with it set, the run finishes once the
    // windowed mean of ar_kl (planner divergence from the frozen base) reaches
    // the target. Unlike ar_ce it means the same thing for every artist:
    // likeness starts near 1.25, planner damage near 1.9. Shares the window.
    float target_kl = 0.0f;
    // How the KL stop reads the noisy per-step ar_kl. "mean": the trailing
    // mean over target_loss_window, which lags the trend by half a window.
    // "trend": a least-squares line through the last kKlTrendWindow steps,
    // read at the current step, so there is no lag (2026-09-22). The UI draws
    // the same line.
    std::string target_kl_mode = "mean";
    // Planner (AR) objective: weight of the KL term that anchors the adapted
    // planner to the frozen base (AITK's ar_kl_weight), and the probability
    // that a cot=full example is trained WITHOUT its lead sheet so the same
    // adapter serves cot=off prompts (AITK's abc_dropout). Defaults match what
    // the runtime hardcoded before they were flags.
    float kl_weight = 0.2f;
    float abc_dropout = 0.5f;
    // Probability that an example trains with its style reduced to the
    // trigger alone (the legacy AR trainer's --caption-dropout; 0.5 is the
    // measured recipe, arms 137-140 of 2026-09-15). Needs a dataset prepared
    // with the trigger-only prefixes. 0 = off, byte-identical to before.
    float caption_dropout = 0.0f;
    // Score-health style norms (JSON, built by the server from the dataset's
    // lead sheets), written verbatim into both adapter headers as style_norms
    // so a render can judge plans by them with nothing but the adapter.
    // Metadata only: not part of the resume fingerprint. Empty = not written.
    std::string style_norms;
    // AdamW only: the planner's learning rate as a multiple of --lr. The
    // decoder (NAR) half always trains at --lr itself. 1.0 = one rate for
    // both halves, which is what every run before this flag did.
    float planner_lr_scale = 1.0f;
    // The decoder (NAR) half's rate as a multiple of --lr, the mirror of
    // planner_lr_scale. LoKr under Prodigy overcooks the NAR long before the
    // AR reaches its KL target (greenday ear test, 2026-09-22: AR 200 + NAR 100
    // beat any single checkpoint). 1.0 = unchanged.
    float nar_lr_scale = 1.0f;
    // With --target-kl: instead of ending the run when the planner reaches its
    // KL, freeze the planner there and train the decoder alone for this many
    // more steps (--steps stays the cap). The KL checkpoint is still written,
    // so the old stop point is always on disk. 0 = stop at the KL, as before.
    std::int32_t nar_extra_steps = 0;
    // With --resume and --nar-extra-steps: freeze the planner at the resumed
    // step (the checkpoint's planner is the one kept), then train the decoder
    // alone. This is how a planner stop decided OUTSIDE the trainer (a plan
    // sweep on the checkpoints) is applied: resume the last good checkpoint
    // with this flag.
    bool freeze_planner_now = false;
    // Decoder drift meter: at every checkpoint, how far the decoder's flow
    // prediction has moved from the base decoder's on a fixed probe set, as a
    // relative squared error. Written to train.jsonl and the checkpoint's
    // meters.json. Off = no probe cost and byte-identical runs.
    bool nar_drift = false;
    // With --resume: restore the checkpoint, take the decoder meters (drift
    // and reconstruction), write them to the checkpoint's meters.json, exit.
    // Scores checkpoints of a finished run; --output is a scratch directory.
    bool meter_only = false;
    // Base-loss evaluation (Dataset-Calibrated Training's Optimise step): no
    // adapter, no optimizer, no update. For every item, the base planner's CE
    // (with the lead sheet, as --ar-targets says) and the base decoder's flow
    // MSE on a seeded --nar-crop-frames crop at t = 250 / 500 / 750, one
    // {"stage":"eval"} line each to stdout and <output>/base-loss.jsonl, then a
    // summary. --steps and --save-every are not needed.
    bool eval_base_loss = false;
    // Held-out adapted-loss evaluation: with --resume, restore the checkpoint's
    // adapters and, for every item of --eval-dataset (a prepared dataset kept
    // apart from the training one; default: --dataset), score the base and the
    // adapted planner CE and decoder flow MSE on the same samples (the
    // --eval-base-loss recipe). No update, no dropout. Pass the run's --steps.
    bool eval_adapted = false;
    std::string eval_dataset;
    // Opt-in hold-out inside the training dataset: these items (0-based, dataset
    // order) are left out of training, and --eval-adapted without --eval-dataset
    // scores only them (pass the same list when resuming a run that used it).
    // Empty = unchanged.
    std::vector<size_t> holdout_items;
    // --eval-adapted window (frames; 0 = whole song) and seed of its per-item
    // draws. Defaults: --nar-crop-frames and --seed, as before.
    std::int32_t eval_nar_window = -1;
    std::uint64_t eval_seed = 0;
    bool eval_seed_set = false;
    // Held-out planner gate (GH #316). Every planner_gate_every updates, the
    // live planner's token-weighted CE on --holdout-items (the --eval-adapted
    // recipe, AR only: --eval-seed draws, no dropout, its own sampler). Once
    // planner_gate_min_epochs training epochs have run, planner_gate_patience
    // readings in a row that are not below best - planner_gate_epsilon freeze
    // the planner where it is (no rollback), and the decoder trains
    // --nar-extra-steps more. 0 = off.
    std::int32_t planner_gate_every = 0;
    std::int32_t planner_gate_min_epochs = 5;
    std::int32_t planner_gate_patience = 3;
    float planner_gate_epsilon = 0.001f;
    // Spike guard. A step whose pre-clip gradient norm exceeds spike_factor x
    // the median of the last 50 applied steps skips its update (0 = off; it
    // arms once 20 norms are in the window, and the window restarts when the
    // planner freezes, because the decoder's norm alone is ~10x smaller).
    // spike_stop skips within spike_stop_window steps end the run there: the
    // weights on disk are the last pre-spike state (0 = never stop).
    float spike_factor = 0.0f;
    std::int32_t spike_stop = 0;
    std::int32_t spike_stop_window = 20;
    // Decoder stop (needs --nar-drift, planner frozen): at a checkpoint, if
    // a line fitted through the last recon_stop_window reconstruction
    // readings (at least 3) gains less than recon_stop (a fraction, 0.005 =
    // half a percent) across that window, the decoder is done: stop there.
    // It cannot fire before the window has filled. 0 = off. Ear-checked 2026-09-24
    // (Steel Panther 300/425/500: subtle, diminishing returns past the knee).
    float recon_stop = 0.0f;
    std::int32_t recon_stop_window = 3;
    // Decoder stop by value (planner frozen): a checkpoint whose
    // reconstruction meter is at or under this ends the run. 0 = off. The
    // knee stop (recon_stop) still applies alongside it.
    float recon_target = 0.0f;
    // With --resume: start the reconstruction window empty instead of the
    // record's. A refinement pass resumes a run that may have ENDED on the
    // recon stop; its old readings would fire the stop again at once.
    bool recon_reset = false;
    // Planner refinement (with --resume): ignore the record's planner freeze
    // and train both halves on. The KL stop (--target-kl) is the ceiling.
    bool unfreeze_planner = false;
    // Save a checkpoint each time the KL stop reading crosses the next
    // multiple of this (0.1 = a rung every 0.1 KL), tagged kl_mark. The
    // rungs are what a listener compares to pick the planner's stop.
    float kl_checkpoint_every = 0.0f;
    // With --kl-checkpoint-every: end the segment after each rung checkpoint
    // (event "paused"), so the server can render that rung's previews and
    // resume, as it does for step-cadence preview pauses.
    bool pause_on_kl_mark = false;
    // Planner refinement pacing. --refine-warmup N: the rate ramps from zero
    // over N steps after the unfreeze (the unfreeze step rides in the resume
    // record). --rung-adaptive-lr: when a reading jumps more than one rung
    // since the last, the rate halves (floor 0.05x) and the multiplier rides
    // in the record; the run settles to about one rung per interval.
    std::int32_t refine_warmup = 0;
    bool rung_adaptive_lr = false;
    // Learning-rate schedule for the LmOptim optimizers (the native adamw
    // stays flat after warmup). Under Prodigy it is the gamma on its own d.
    //   cosine        warmup, cosine to zero at --steps (the default, unchanged)
    //   cosine-floor  the same cosine, ending at lr_floor x the rate
    //   constant      warmup, then flat
    //   linear        warmup, straight line to zero at --steps
    //   wsd           warmup, flat, then a lr_decay_steps tail that the stops
    //                 trigger: the KL stop, the reconstruction stop, or the
    //                 cap minus the tail. The run acts on the stop (freeze or
    //                 end) when the tail ends, so the weights it keeps have
    //                 been annealed. The decoder re-warms over --warmup after
    //                 a freeze.
    //   sgdr          cosine cycles of lr_cycle_steps, each lr_cycle_mult longer
    std::string lr_schedule = "cosine";
    float lr_floor = 0.1f;
    std::int32_t lr_decay_steps = 40;
    std::string lr_decay_shape = "linear";
    // wsd with --target-kl: the tail starts when the KL trend says the target
    // is about a tail away (a decaying rate covers about half of a flat
    // tail's drift), so the annealed weights land ON the target instead of
    // lr_decay_steps past it. If the reading still passes the target by more
    // than this while annealing, the stop acts at once: an un-annealed
    // adapter at the target beats an annealed one well past it. 0 = act only
    // when the tail ends, as before.
    float kl_overshoot_margin = 0.1f;
    std::int32_t lr_cycle_steps = 100;
    float lr_cycle_mult = 2.0f;
    // Multiplies the rate on every optimizer path, Prodigy's gamma included.
    // --lr alone never reached Prodigy (it adapts its own d), so a refinement
    // "at 0.3x the rate" ran at full rate under Prodigy until this existed.
    float lr_scale = 1.0f;
    // Decoder (NAR) training window in frames (25 per second). 1500 is the
    // reference recipe's 60 s crop; 0 = the whole song. Every window is also
    // clamped per song so prompt + lead sheet + 2 x window fits the 24576
    // context, so a long song trains on the longest window that fits.
    std::int32_t nar_crop_frames = 1500;
    // Planner (AR) training window: the first N song frames, 0 = the whole
    // song. The reference recipe's ar_max_tokens (yue2-aitk-batch.h build):
    // a prefix, since the causal planner would need every earlier frame in
    // the forward anyway. Applies only while the decoder window is a crop;
    // a whole-song decoder keeps the whole-song planner. A cropped planner
    // never sees MUSIC_END, so it trains no endings. Opt-in speed lever.
    std::int32_t ar_crop_frames = 0;
    // The tokenizer's companion decoder adapter (nar_lora_joint_v9.safetensors):
    // a frozen part of the decoder while training, as the engine merges it
    // under every generation. Empty = the pristine base decoder.
    std::string companion;
    // Base-matched training knobs (docs/plans/yue2/31-base-matched-training.md).
    // Every default is what the trainer did before the knob existed, so a run
    // that never passes them is byte-identical to before.
    //
    // Weight of the planner's cross-entropy against the decoder's flow loss.
    // The YuE2 report trains the base at L = 0.25 * L_AR + L_FM (eq. 7); 1.0
    // is the AITK recipe. Adam cancels a plain loss scale, so this acts through
    // the shared clip: it sets how much of the 1.0 clip norm the planner takes.
    float ar_loss_weight = 1.0f;
    // Adam betas on every optimizer path. The base used (0.9, 0.95); torch's
    // (0.9, 0.999) is what every run before this flag had.
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    // AdamW epsilon on the LmOptim AdamW rule (adamw-lm, and Muon's AdamW
    // parameters). 0 = the optimizer's own value (1e-8), so a run that never
    // passes --adam-eps is byte-identical to before.
    float adam_eps = 0.0f;
    // --fixture-replay <dir>: one pinned step against a reference fixture,
    // then exit (yue2-aitk-fixture-replay.h). Nothing is trained or saved.
    std::string fixture_replay;
    // Which AR positions the cross-entropy covers.
    //   tuned  every suffix token, MUSIC_START included, and ABC_END even when
    //          the sheet is dropped (the AITK recipe; yue2_model.py:447-456)
    //   base   the tokens the model generates at inference and their closing
    //          markers (report eq. 5): ABC + ABC_END, codec + MUSIC_END. The
    //          pipeline appends MUSIC_START itself, and the off-mode prompt
    //          carries ABC_START ABC_END MUSIC_START, so none of those are
    //          ever predicted.
    std::string ar_targets = "tuned";
    // Songs per optimizer update. Gradients of N sampled songs are summed and
    // divided by N before the clip and the update; a "step" stays one update.
    // The base trained at batch 256; 1 is what every run before this did.
    std::int32_t grad_accum = 1;
    // Condition dropout (report: "text and lyric conditioning can be dropped
    // separately or together"). Per-step probabilities of training on the
    // text-dropped, lyric-dropped, or unconditional prompt variant
    // (yue2-aitk-batch.h PromptInput). They need a dataset prepared with
    // those prefixes, exclude --caption-dropout (two recipes for the same
    // slot) and lyric timing, and sum to at most 1. All 0 = off.
    float text_dropout = 0.0f;
    float lyric_dropout = 0.0f;
    float uncond_dropout = 0.0f;
    // --audio-loss (audit row 8): weight of the audio-domain term, scored on
    // low-noise draws against the source recording decoded through the VAE
    // decoder twin. Needs --vae (the standard VAE GGUF). 0 = off, byte-identical.
    float audio_loss = 0.0f;
    float audio_tmax = 0.4f;
    std::int32_t audio_frames = 150;
    std::int32_t audio_margin = 25;
    std::string vae_path;
    // --audio-check: run the audio-loss alignment gate on one clip and exit.
    bool audio_check = false;
};

// The schedule's multiplier for the step about to run (`completed` steps
// done), before refinement pacing and --lr-scale. decaying_from is the wsd
// tail's first step, -1 while on the plateau. The cosine branch is the
// expression the trainer always used, so the default is byte-identical.
inline double lr_schedule_multiplier(const Config & c, int completed, int decaying_from) {
    if (c.warmup > 0 && completed < c.warmup) return (double)(completed + 1) / (double)c.warmup;
    const double pi = 3.14159265358979;
    const double denom = (double)(c.steps - c.warmup > 1 ? c.steps - c.warmup : 1);
    const double ratio = std::fmin(1.0, (double)(completed - c.warmup) / denom);
    const std::string & s = c.lr_schedule;
    if (s == "constant") return 1.0;
    if (s == "linear") return 1.0 - ratio;
    if (s == "cosine-floor") return (double)c.lr_floor + (1.0 - (double)c.lr_floor) * 0.5 * (1.0 + std::cos(pi * ratio));
    if (s == "wsd") {
        if (decaying_from < 0 || completed < decaying_from) return 1.0;
        const double k = std::fmin(1.0, (double)(completed - decaying_from) / (double)c.lr_decay_steps);
        return c.lr_decay_shape == "cosine" ? 0.5 * (1.0 + std::cos(pi * k)) : 1.0 - k;
    }
    if (s == "sgdr") {
        double t = (double)(completed - c.warmup), len = (double)c.lr_cycle_steps;
        while (t >= len) { t -= len; len *= (double)c.lr_cycle_mult; }
        return 0.5 * (1.0 + std::cos(pi * t / len));
    }
    return 0.5 * (1.0 + std::cos(pi * ratio));
}

// The held-out planner gate's state; every field rides in the resume record,
// so a resumed run reaches the same verdict at the same step as a continuous
// one. Readings before the epoch floor still set the best, never the count.
struct PlannerGate {
    double best = std::numeric_limits<double>::infinity();
    std::int32_t best_step = -1;
    std::int32_t stale = 0;  // readings in a row past the floor without improvement
    // Training songs drawn so far: grad-accum per update, summed as the run
    // goes, so a resume that changes --grad-accum keeps the epochs behind it.
    std::int64_t draws = 0;
    enum class Verdict { keep, fire, nonfinite };
    // Training epochs: song draws over training songs (the hold-out excluded).
    static double epochs(std::int64_t draws, size_t training_items) {
        return training_items ? double(draws) / double(training_items) : 0.0;
    }
    // The decoder window the reading's draws are cropped with; bound on resume.
    static std::int64_t eval_window(const Config & c) {
        return c.eval_nar_window >= 0 ? c.eval_nar_window : c.nar_crop_frames;
    }
    // Per-song (CE, tokens) to one CE over all held-out tokens: a long song
    // weighs what its tokens weigh. NaN when there are no tokens.
    static double token_mean(const std::vector<std::pair<double, size_t>> & songs) {
        double weighted = 0.0; size_t total = 0;
        for (const auto & s : songs) { weighted += s.first * double(s.second); total += s.second; }
        return total ? weighted / double(total) : std::numeric_limits<double>::quiet_NaN();
    }
    // A fire verdict the run could not act on (a spike stop ended that step):
    // the resumed segment freezes at once, where the continuous run would have.
    bool pending(const Config & c) const { return c.planner_gate_every > 0 && stale >= c.planner_gate_patience; }
    static bool due(const Config & c, int completed) {
        return c.planner_gate_every > 0 && completed > 0 && completed % c.planner_gate_every == 0;
    }
    Verdict observe(const Config & c, int completed, double epoch, double ce) {
        if (!std::isfinite(ce)) return Verdict::nonfinite;
        if (ce < best - double(c.planner_gate_epsilon)) { best = ce; best_step = completed; stale = 0; return Verdict::keep; }
        if (epoch < double(c.planner_gate_min_epochs)) return Verdict::keep;
        return ++stale >= c.planner_gate_patience ? Verdict::fire : Verdict::keep;
    }
};

// What the gate needs from the rest of the configuration. Checked before any
// model load; the training loop relies on every rule here.
inline bool validate_planner_gate(const Config & c, std::string * error) {
    const auto bad = [&](const char * why) { if (error) *error = why; return false; };
    if (c.planner_gate_every <= 0) return true;
    if (c.holdout_items.empty()) return bad("--planner-gate-every needs --holdout-items: the songs it scores, kept out of training");
    if (!c.eval_dataset.empty()) return bad("--planner-gate-every scores --holdout-items; --eval-dataset is for --eval-adapted");
    if (c.nar_extra_steps <= 0) return bad("--planner-gate-every needs --nar-extra-steps: the decoder's budget after the planner freezes");
    if (c.lr_schedule == "wsd") return bad("--planner-gate-every does not support --lr-schedule wsd: its tail would end the run when the planner freezes");
    if (c.eval_adapted || c.eval_base_loss || c.meter_only || !c.fixture_replay.empty())
        return bad("--planner-gate-every is for training runs, not --eval-adapted, --eval-base-loss, --meter-only or --fixture-replay");
    if (c.planner_gate_patience < 1) return bad("--planner-gate-patience must be at least 1");
    if (c.planner_gate_min_epochs < 0) return bad("--planner-gate-min-epochs must be nonnegative");
    if (!std::isfinite(c.planner_gate_epsilon) || c.planner_gate_epsilon < 0.0f) return bad("--planner-gate-epsilon must be a finite number >= 0");
    return true;
}

enum class ParseResult { ok, help, error };

inline void usage(FILE * out) {
    std::fprintf(out,
        "ace-train yue2-joint-train --checkpoint <ConvRot.safetensors> "
        "--dataset <schema1-manifest.json> --output <new-run-dir> "
        "--steps N --save-every N --seed N --device CUDA0 [--resume <record>] [--pause-at N] [--params-file <json> [--params-rev N]] "
        "[--cursor-weight 0.08 (0 disables lyric timing)] [--rank N] [--alpha F] "
        "[--adapter-type lora|lokr|dora] [--lokr-dim 32] [--lokr-factor 8] "
        "[--optimizer adamw|adamw-lm|prodigy|muon] [--cautious] [--lr F] [--warmup N] [--weight-decay F] "
        "[--prodigy-d0 F] [--muon-lr-scale F] [--muon-ns-steps N] "
        "[--target-loss F (0 disables)] [--target-kl F (0 disables)] [--target-loss-window N] [--target-kl-mode mean|trend] "
        "[--kl-weight 0.2] [--abc-dropout 0.5] [--caption-dropout 0] [--style-norms <json>] [--planner-lr-scale 1.0 (not muon)] [--nar-lr-scale 1.0 (not muon)] "
        "[--nar-extra-steps N (with --target-kl: freeze the planner at its KL, train the decoder N more steps)] "
        "[--nar-drift (log the decoder's drift from base and its reconstruction error at every checkpoint)] "
        "[--meter-only (with --resume: write the checkpoint's meters.json and exit)] "
        "[--eval-adapted (with --resume: held-out base vs adapted planner CE and decoder MSE to <output>/adapted-loss.jsonl, no training)] [--eval-dataset <dataset.json> (the held-out set for --eval-adapted)] "
        "[--holdout-items I,J,.. (leave these dataset items out of training; --eval-adapted without --eval-dataset scores only them)] "
        "[--eval-nar-window N (--eval-adapted window: default --nar-crop-frames, 0 = whole song)] [--eval-seed N (seed of the --eval-adapted draws: default --seed)] "
        "[--planner-gate-every N (score the planner on --holdout-items every N updates; a plateau freezes it, then --nar-extra-steps; 0 = off)] "
        "[--planner-gate-min-epochs 5] [--planner-gate-patience 3] [--planner-gate-epsilon 0.001] "
        "[--eval-base-loss (no training: per-item base planner CE and decoder flow MSE to <output>/base-loss.jsonl)] "
        "[--recon-stop F (planner frozen: stop when a line fitted through the last --recon-stop-window 3 reconstruction readings gains under F)] [--recon-reset (with --resume: empty window)] "
        "[--unfreeze-planner (with --resume: train the planner on past its freeze)] [--kl-checkpoint-every 0.1 (a checkpoint at each KL rung)] "
        "[--freeze-planner-now (with --resume and --nar-extra-steps: freeze the planner at the resumed step)] "
        "[--spike-factor F (skip updates above F x median gradient norm; 0 = off)] [--spike-stop N (stop after N skips)] [--spike-stop-window 20] "
        "[--lr-schedule cosine|cosine-floor|constant|linear|wsd|sgdr] [--lr-floor 0.1] [--lr-decay-steps 40] [--lr-decay-shape linear|cosine] [--kl-overshoot-margin 0.1 (wsd: act at once if the KL passes the target by this during the tail; 0 = off)] "
        "[--lr-cycle-steps 100] [--lr-cycle-mult 2] [--lr-scale 1.0 (multiplies the rate on every optimizer, Prodigy included)] "
        "[--nar-crop-frames 1500 (decoder training window; 0 = whole song, clamped to the context)] "
        "[--ar-crop-frames 0 (planner trains on the first N frames; 0 = whole song; needs --cursor-weight 0)] "
        "[--companion <nar_lora_joint_v9.safetensors> (the tokenizer's companion decoder adapter, frozen)] "
        "[--ar-loss-weight 1.0 (planner CE weight against the flow loss; the base trained at 0.25)] "
        "[--beta1 0.9] [--beta2 0.999 (Adam betas; the base trained at 0.9 / 0.95)] [--adam-eps 1e-8 (adamw-lm / muon)] "
        "[--fixture-replay <dir> (one pinned step against a reference fixture, then exit)] "
        "[--ar-targets tuned|base (base: CE only on tokens the model generates at inference)] "
        "[--grad-accum 1 (songs per optimizer update; needs --cursor-weight 0 above 1)] "
        "[--text-dropout 0] [--lyric-dropout 0] [--both-dropout 0 (condition dropout rates; need a dataset prepared with the variants, no --caption-dropout, --cursor-weight 0)] "
        "[--audio-loss F (audio-domain loss weight; 0 = off)] [--audio-tmax 0.4] [--audio-frames 150] [--audio-margin 25] "
        "[--vae <yue2-vae-standard-*.gguf> (needed by --audio-loss)] [--audio-check (alignment gate on one clip, then exit)]\n");
}

namespace detail {
// Shared by fresh-run filtering and resume validation. Dataset indices are
// stable; the split is a set, while the training order retains its shuffle.
inline bool training_order(size_t item_count, const std::vector<size_t> & holdout,
                           std::vector<size_t> * order, std::string * error) {
    std::vector<bool> held(item_count, false);
    for (size_t k : holdout) {
        if (k >= item_count || held[k]) {
            if (error) *error = "--holdout-items must contain distinct in-range indices";
            return false;
        }
        held[k] = true;
    }
    if (holdout.size() >= item_count) {
        if (error) *error = "--holdout-items leaves no training item";
        return false;
    }
    order->clear();
    for (size_t k = 0; k < item_count; ++k) if (!held[k]) order->push_back(k);
    return true;
}

inline bool validate_resume_order(size_t item_count, const std::vector<size_t> & holdout,
                                  const std::vector<size_t> & saved_holdout,
                                  const std::vector<size_t> & order, uint64_t cursor,
                                  std::string * error) {
    std::vector<size_t> expected, saved_expected;
    if (!training_order(item_count, holdout, &expected, error) ||
        !training_order(item_count, saved_holdout, &saved_expected, error)) return false;
    // Missing metadata is passed as an empty split: legacy runs saw all items.
    if (expected != saved_expected) {
        if (error) *error = "resume hold-out split mismatch; start a new run";
        return false;
    }
    auto sorted = order;
    std::sort(sorted.begin(), sorted.end());
    if (sorted != expected) {
        if (error) *error = "resume order must be the nonempty complement of the hold-out split";
        return false;
    }
    if (cursor >= order.size()) {
        if (error) *error = "resume order cursor is out of range";
        return false;
    }
    return true;
}

inline bool decimal_u64(const char * text, std::uint64_t * out) {
    if (!text || !*text || !out) return false;
    std::uint64_t value = 0;
    for (const unsigned char * p = reinterpret_cast<const unsigned char *>(text); *p; ++p) {
        if (*p < '0' || *p > '9') return false;
        const std::uint64_t digit = *p - '0';
        if (value > ((std::numeric_limits<std::uint64_t>::max)() - digit) / 10u) return false;
        value = value * 10u + digit;
    }
    *out = value;
    return true;
}

inline bool decimal_i32(const char * text, std::int32_t * out) {
    std::uint64_t value = 0;
    if (!decimal_u64(text, &value) || value > 0x7fffffffULL || !out) return false;
    *out = static_cast<std::int32_t>(value);
    return true;
}

// "CUDA0", "CUDA:0", "Vulkan1", "MTL0", "CPU" -> ggml device name + index.
inline bool device(const char * text, std::string * name, std::int32_t * index) {
    if (!text || !name || !index) return false;
    std::string value(text), prefix;
    size_t i = 0;
    while (i < value.size() && std::isalpha((unsigned char) value[i])) prefix += value[i++];
    if (prefix.empty()) return false;
    std::string upper = prefix;
    for (char & ch : upper) ch = (char) std::toupper((unsigned char) ch);
    if (upper == "CPU" && i == value.size()) { *name = "CPU"; *index = 0; return true; }
    if (upper == "CUDA") prefix = "CUDA"; else if (upper == "VULKAN") prefix = "Vulkan"; else if (upper == "MTL" || upper == "METAL") prefix = "MTL";
    else return false;
    if (i < value.size() && value[i] == ':') ++i;
    if (!decimal_i32(value.c_str() + i, index)) return false;
    *name = prefix + std::to_string(*index);
    return true;
}

inline bool value(const char * option, int argc, char ** argv, int * cursor,
                  std::string * out, std::string * error) {
    if (*cursor + 1 >= argc) {
        if (error) *error = std::string(option) + " needs a value";
        return false;
    }
    *out = argv[++*cursor];
    if (out->empty()) {
        if (error) *error = std::string(option) + " cannot be empty";
        return false;
    }
    return true;
}

// strtof with full-consumption and finiteness checks; the caller bounds the
// range because float parsing accepts any finite magnitude.
inline bool finite_float(const char * text, float * out) {
    if (!text || !*text || !out) return false;
    char * end = nullptr;
    const float value = std::strtof(text, &end);
    if (end == text || *end || !std::isfinite(value)) return false;
    *out = value;
    return true;
}
} // namespace detail

inline ParseResult parse(int argc, char ** argv, Config * config, std::string * error) {
    if (!config || argc < 1) { if (error) *error = "invalid parser arguments"; return ParseResult::error; }
    Config parsed;
    std::unordered_set<std::string> seen;
    for (int i = 1; i < argc; ++i) {
        const char * arg = argv[i];
        if (!std::strcmp(arg, "--help") || !std::strcmp(arg, "-h")) return ParseResult::help;
        if (!seen.insert(arg).second) {
            if (error) *error = std::string("duplicate option: ") + arg;
            return ParseResult::error;
        }
        if (!std::strcmp(arg, "--checkpoint")) {
            if (!detail::value(arg, argc, argv, &i, &parsed.checkpoint, error)) return ParseResult::error;
        } else if (!std::strcmp(arg, "--dataset")) {
            if (!detail::value(arg, argc, argv, &i, &parsed.dataset, error)) return ParseResult::error;
        } else if (!std::strcmp(arg, "--output")) {
            if (!detail::value(arg, argc, argv, &i, &parsed.output, error)) return ParseResult::error;
        } else if (!std::strcmp(arg, "--resume")) {
            if (!detail::value(arg, argc, argv, &i, &parsed.resume, error)) return ParseResult::error;
        } else if (!std::strcmp(arg, "--steps")) {
            std::string value_text; if (!detail::value(arg, argc, argv, &i, &value_text, error) ||
                !detail::decimal_i32(value_text.c_str(), &parsed.steps)) { if (error) *error = "--steps must be a nonnegative integer"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--save-every")) {
            std::string value_text; if (!detail::value(arg, argc, argv, &i, &value_text, error) ||
                !detail::decimal_i32(value_text.c_str(), &parsed.save_every)) { if (error) *error = "--save-every must be a nonnegative integer"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--cursor-weight")) {
            std::string text; if(!detail::value(arg,argc,argv,&i,&text,error))return ParseResult::error;
            char * end=nullptr; const float weight=std::strtof(text.c_str(),&end);
            if(end==text.c_str() || *end || !std::isfinite(weight) || weight<0 || weight>10) {
                if(error)*error="--cursor-weight must be finite and within [0,10]"; return ParseResult::error;
            }
            parsed.cursor_weight=weight; parsed.cursor_weight_explicit=true;
        } else if (!std::strcmp(arg, "--params-file")) {
            if (!detail::value(arg, argc, argv, &i, &parsed.params_file, error)) return ParseResult::error;
        } else if (!std::strcmp(arg, "--params-rev")) {
            std::string value_text; if (!detail::value(arg, argc, argv, &i, &value_text, error) ||
                !detail::decimal_i32(value_text.c_str(), &parsed.params_rev)) { if (error) *error = "--params-rev must be a nonnegative integer"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--pause-at")) {
            std::string value_text; if (!detail::value(arg, argc, argv, &i, &value_text, error) ||
                !detail::decimal_i32(value_text.c_str(), &parsed.pause_at)) { if (error) *error = "--pause-at must be a nonnegative integer"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--seed")) {
            std::string value_text; if (!detail::value(arg, argc, argv, &i, &value_text, error) ||
                !detail::decimal_u64(value_text.c_str(), &parsed.seed)) { if (error) *error = "--seed must be an unsigned decimal integer"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--device")) {
            std::string value_text; if (!detail::value(arg, argc, argv, &i, &value_text, error) ||
                !detail::device(value_text.c_str(), &parsed.device_name, &parsed.cuda_index)) { if (error) *error = "--device must be CUDA0, Vulkan0, MTL0 or CPU"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--rank")) {
            std::string value_text; if (!detail::value(arg, argc, argv, &i, &value_text, error) ||
                !detail::decimal_i32(value_text.c_str(), &parsed.rank)) { if (error) *error = "--rank must be a nonnegative integer"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--alpha")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::finite_float(text.c_str(), &parsed.alpha)) { if (error) *error = "--alpha must be a finite number"; return ParseResult::error; }
            parsed.alpha_explicit = true;
        } else if (!std::strcmp(arg, "--adapter-type")) {
            if (!detail::value(arg, argc, argv, &i, &parsed.adapter_type, error)) return ParseResult::error;
            if (parsed.adapter_type != "lora" && parsed.adapter_type != "lokr" && parsed.adapter_type != "dora") {
                if (error) *error = "--adapter-type must be lora, lokr or dora";
                return ParseResult::error;
            }
        } else if (!std::strcmp(arg, "--lokr-dim")) {
            std::string value_text; if (!detail::value(arg, argc, argv, &i, &value_text, error) ||
                !detail::decimal_i32(value_text.c_str(), &parsed.lokr_dim)) { if (error) *error = "--lokr-dim must be a nonnegative integer"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--lokr-factor")) {
            std::string value_text; if (!detail::value(arg, argc, argv, &i, &value_text, error) ||
                !detail::decimal_i32(value_text.c_str(), &parsed.lokr_factor)) { if (error) *error = "--lokr-factor must be a nonnegative integer"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--optimizer")) {
            if (!detail::value(arg, argc, argv, &i, &parsed.optimizer, error)) return ParseResult::error;
            if (parsed.optimizer != "adamw" && parsed.optimizer != "adamw-lm" && parsed.optimizer != "prodigy" && parsed.optimizer != "muon") {
                if (error) *error = "--optimizer must be adamw, adamw-lm, prodigy or muon";
                return ParseResult::error;
            }
        } else if (!std::strcmp(arg, "--cautious")) {
            parsed.cautious = true;
        } else if (!std::strcmp(arg, "--lr")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::finite_float(text.c_str(), &parsed.lr)) { if (error) *error = "--lr must be a finite number"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--warmup")) {
            std::string value_text; if (!detail::value(arg, argc, argv, &i, &value_text, error) ||
                !detail::decimal_i32(value_text.c_str(), &parsed.warmup)) { if (error) *error = "--warmup must be a nonnegative integer"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--weight-decay")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::finite_float(text.c_str(), &parsed.weight_decay)) { if (error) *error = "--weight-decay must be a finite number"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--prodigy-d0")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::finite_float(text.c_str(), &parsed.prodigy_d0)) { if (error) *error = "--prodigy-d0 must be a finite number"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--muon-lr-scale")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::finite_float(text.c_str(), &parsed.muon_lr_scale)) { if (error) *error = "--muon-lr-scale must be a finite number"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--muon-ns-steps")) {
            std::string value_text; if (!detail::value(arg, argc, argv, &i, &value_text, error) ||
                !detail::decimal_i32(value_text.c_str(), &parsed.muon_ns_steps)) { if (error) *error = "--muon-ns-steps must be a nonnegative integer"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--target-loss")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::finite_float(text.c_str(), &parsed.target_loss)) { if (error) *error = "--target-loss must be a finite number"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--target-kl")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::finite_float(text.c_str(), &parsed.target_kl)) { if (error) *error = "--target-kl must be a finite number"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--target-kl-mode")) {
            if (!detail::value(arg, argc, argv, &i, &parsed.target_kl_mode, error)) return ParseResult::error;
            if (parsed.target_kl_mode != "mean" && parsed.target_kl_mode != "trend") { if (error) *error = "--target-kl-mode must be mean or trend"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--target-loss-window")) {
            std::string value_text; if (!detail::value(arg, argc, argv, &i, &value_text, error) ||
                !detail::decimal_i32(value_text.c_str(), &parsed.target_loss_window)) { if (error) *error = "--target-loss-window must be a nonnegative integer"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--kl-weight")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::finite_float(text.c_str(), &parsed.kl_weight)) { if (error) *error = "--kl-weight must be a finite number"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--abc-dropout")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::finite_float(text.c_str(), &parsed.abc_dropout)) { if (error) *error = "--abc-dropout must be a finite number"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--caption-dropout")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::finite_float(text.c_str(), &parsed.caption_dropout)) { if (error) *error = "--caption-dropout must be a finite number"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--style-norms")) {
            if (!detail::value(arg, argc, argv, &i, &parsed.style_norms, error)) return ParseResult::error;
        } else if (!std::strcmp(arg, "--planner-lr-scale")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::finite_float(text.c_str(), &parsed.planner_lr_scale)) { if (error) *error = "--planner-lr-scale must be a finite number"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--nar-lr-scale")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::finite_float(text.c_str(), &parsed.nar_lr_scale)) { if (error) *error = "--nar-lr-scale must be a finite number"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--freeze-planner-now")) {
            parsed.freeze_planner_now = true;
        } else if (!std::strcmp(arg, "--recon-stop")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::finite_float(text.c_str(), &parsed.recon_stop) || parsed.recon_stop < 0.0f || parsed.recon_stop >= 1.0f) { if (error) *error = "--recon-stop must be a fraction in [0, 1)"; return ParseResult::error; }
            if (parsed.recon_stop > 0.0f) parsed.nar_drift = true;
        } else if (!std::strcmp(arg, "--recon-target")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::finite_float(text.c_str(), &parsed.recon_target) || parsed.recon_target < 0.0f) { if (error) *error = "--recon-target must be a finite number >= 0"; return ParseResult::error; }
            if (parsed.recon_target > 0.0f) parsed.nar_drift = true;
        } else if (!std::strcmp(arg, "--recon-reset")) {
            parsed.recon_reset = true;
        } else if (!std::strcmp(arg, "--unfreeze-planner")) {
            parsed.unfreeze_planner = true;
        } else if (!std::strcmp(arg, "--pause-on-kl-mark")) {
            parsed.pause_on_kl_mark = true;
        } else if (!std::strcmp(arg, "--rung-adaptive-lr")) {
            parsed.rung_adaptive_lr = true;
        } else if (!std::strcmp(arg, "--refine-warmup")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::decimal_i32(text.c_str(), &parsed.refine_warmup) || parsed.refine_warmup < 0) { if (error) *error = "--refine-warmup must be a nonnegative integer"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--lr-schedule")) {
            if (!detail::value(arg, argc, argv, &i, &parsed.lr_schedule, error)) return ParseResult::error;
            const std::string & s = parsed.lr_schedule;
            if (s != "cosine" && s != "cosine-floor" && s != "constant" && s != "linear" && s != "wsd" && s != "sgdr") { if (error) *error = "--lr-schedule must be cosine, cosine-floor, constant, linear, wsd or sgdr"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--lr-floor")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::finite_float(text.c_str(), &parsed.lr_floor) || parsed.lr_floor < 0.0f || parsed.lr_floor > 1.0f) { if (error) *error = "--lr-floor must be a fraction in [0, 1]"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--lr-decay-steps")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::decimal_i32(text.c_str(), &parsed.lr_decay_steps) || parsed.lr_decay_steps < 1) { if (error) *error = "--lr-decay-steps must be a positive integer"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--kl-overshoot-margin")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::finite_float(text.c_str(), &parsed.kl_overshoot_margin) || parsed.kl_overshoot_margin < 0.0f || parsed.kl_overshoot_margin > 10.0f) { if (error) *error = "--kl-overshoot-margin must be a KL amount in [0, 10]"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--lr-decay-shape")) {
            if (!detail::value(arg, argc, argv, &i, &parsed.lr_decay_shape, error)) return ParseResult::error;
            if (parsed.lr_decay_shape != "linear" && parsed.lr_decay_shape != "cosine") { if (error) *error = "--lr-decay-shape must be linear or cosine"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--lr-cycle-steps")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::decimal_i32(text.c_str(), &parsed.lr_cycle_steps) || parsed.lr_cycle_steps < 1) { if (error) *error = "--lr-cycle-steps must be a positive integer"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--lr-cycle-mult")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::finite_float(text.c_str(), &parsed.lr_cycle_mult) || parsed.lr_cycle_mult < 1.0f || parsed.lr_cycle_mult > 10.0f) { if (error) *error = "--lr-cycle-mult must be in [1, 10]"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--companion")) {
            if (!detail::value(arg, argc, argv, &i, &parsed.companion, error)) return ParseResult::error;
        } else if (!std::strcmp(arg, "--nar-crop-frames")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::decimal_i32(text.c_str(), &parsed.nar_crop_frames) || parsed.nar_crop_frames < 0) { if (error) *error = "--nar-crop-frames must be 0 (whole song) or a positive frame count"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--ar-crop-frames")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::decimal_i32(text.c_str(), &parsed.ar_crop_frames) || parsed.ar_crop_frames < 0) { if (error) *error = "--ar-crop-frames must be 0 (whole song) or a positive frame count"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--lr-scale")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::finite_float(text.c_str(), &parsed.lr_scale) || parsed.lr_scale <= 0.0f || parsed.lr_scale > 10.0f) { if (error) *error = "--lr-scale must be in (0, 10]"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--kl-checkpoint-every")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::finite_float(text.c_str(), &parsed.kl_checkpoint_every) || parsed.kl_checkpoint_every < 0.0f) { if (error) *error = "--kl-checkpoint-every must be a finite number >= 0"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--recon-stop-window")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::decimal_i32(text.c_str(), &parsed.recon_stop_window) || parsed.recon_stop_window < 1) { if (error) *error = "--recon-stop-window must be a positive integer"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--spike-factor")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::finite_float(text.c_str(), &parsed.spike_factor) || parsed.spike_factor < 0.0f) { if (error) *error = "--spike-factor must be a finite number >= 0"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--spike-stop")) {
            std::string value_text; if (!detail::value(arg, argc, argv, &i, &value_text, error) ||
                !detail::decimal_i32(value_text.c_str(), &parsed.spike_stop)) { if (error) *error = "--spike-stop must be a nonnegative integer"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--spike-stop-window")) {
            std::string value_text; if (!detail::value(arg, argc, argv, &i, &value_text, error) ||
                !detail::decimal_i32(value_text.c_str(), &parsed.spike_stop_window) || parsed.spike_stop_window < 1) { if (error) *error = "--spike-stop-window must be a positive integer"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--nar-drift")) {
            parsed.nar_drift = true;
        } else if (!std::strcmp(arg, "--eval-base-loss")) {
            parsed.eval_base_loss = true;
        } else if (!std::strcmp(arg, "--eval-adapted")) {
            parsed.eval_adapted = true;
        } else if (!std::strcmp(arg, "--eval-dataset")) {
            if (!detail::value(arg, argc, argv, &i, &parsed.eval_dataset, error)) return ParseResult::error;
        } else if (!std::strcmp(arg, "--holdout-items")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error)) return ParseResult::error;
            parsed.holdout_items.clear(); size_t pos = 0;
            while (pos <= text.size()) {
                size_t comma = text.find(',', pos); if (comma == std::string::npos) comma = text.size();
                const std::string part = text.substr(pos, comma - pos); std::uint64_t v = 0;
                if (!detail::decimal_u64(part.c_str(), &v) || std::find(parsed.holdout_items.begin(), parsed.holdout_items.end(), size_t(v)) != parsed.holdout_items.end()) {
                    if (error) *error = "--holdout-items must be distinct item indices like 0,2"; return ParseResult::error;
                }
                parsed.holdout_items.push_back(size_t(v)); pos = comma + 1;
            }
        } else if (!std::strcmp(arg, "--eval-nar-window")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::decimal_i32(text.c_str(), &parsed.eval_nar_window) || parsed.eval_nar_window < 0) { if (error) *error = "--eval-nar-window must be 0 (whole song) or a positive frame count"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--eval-seed")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::decimal_u64(text.c_str(), &parsed.eval_seed)) { if (error) *error = "--eval-seed must be an unsigned decimal integer"; return ParseResult::error; }
            parsed.eval_seed_set = true;
        } else if (!std::strcmp(arg, "--planner-gate-every")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::decimal_i32(text.c_str(), &parsed.planner_gate_every)) { if (error) *error = "--planner-gate-every must be a nonnegative integer"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--planner-gate-min-epochs")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::decimal_i32(text.c_str(), &parsed.planner_gate_min_epochs)) { if (error) *error = "--planner-gate-min-epochs must be a nonnegative integer"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--planner-gate-patience")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::decimal_i32(text.c_str(), &parsed.planner_gate_patience) || parsed.planner_gate_patience < 1) { if (error) *error = "--planner-gate-patience must be a positive integer"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--planner-gate-epsilon")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::finite_float(text.c_str(), &parsed.planner_gate_epsilon) || parsed.planner_gate_epsilon < 0.0f) { if (error) *error = "--planner-gate-epsilon must be a finite number >= 0"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--meter-only")) {
            parsed.meter_only = true; parsed.nar_drift = true;
        } else if (!std::strcmp(arg, "--nar-extra-steps")) {
            std::string value_text; if (!detail::value(arg, argc, argv, &i, &value_text, error) ||
                !detail::decimal_i32(value_text.c_str(), &parsed.nar_extra_steps)) { if (error) *error = "--nar-extra-steps must be a nonnegative integer"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--ar-loss-weight")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::finite_float(text.c_str(), &parsed.ar_loss_weight) || parsed.ar_loss_weight <= 0.0f || parsed.ar_loss_weight > 10.0f) { if (error) *error = "--ar-loss-weight must be in (0, 10]"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--beta1")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::finite_float(text.c_str(), &parsed.beta1) || parsed.beta1 < 0.0f || parsed.beta1 >= 1.0f) { if (error) *error = "--beta1 must be in [0, 1)"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--beta2")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::finite_float(text.c_str(), &parsed.beta2) || parsed.beta2 < 0.0f || parsed.beta2 >= 1.0f) { if (error) *error = "--beta2 must be in [0, 1)"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--adam-eps")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::finite_float(text.c_str(), &parsed.adam_eps) || !(parsed.adam_eps > 0.0f) || parsed.adam_eps > 1e-2f) { if (error) *error = "--adam-eps must be in (0, 0.01]"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--fixture-replay")) {
            if (!detail::value(arg, argc, argv, &i, &parsed.fixture_replay, error)) return ParseResult::error;
        } else if (!std::strcmp(arg, "--ar-targets")) {
            if (!detail::value(arg, argc, argv, &i, &parsed.ar_targets, error)) return ParseResult::error;
            if (parsed.ar_targets != "tuned" && parsed.ar_targets != "base") { if (error) *error = "--ar-targets must be tuned or base"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--grad-accum")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::decimal_i32(text.c_str(), &parsed.grad_accum) || parsed.grad_accum < 1 || parsed.grad_accum > 256) { if (error) *error = "--grad-accum must be in [1, 256]"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--text-dropout")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::finite_float(text.c_str(), &parsed.text_dropout) || parsed.text_dropout < 0.0f || parsed.text_dropout > 1.0f) { if (error) *error = "--text-dropout must be in [0, 1]"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--lyric-dropout")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::finite_float(text.c_str(), &parsed.lyric_dropout) || parsed.lyric_dropout < 0.0f || parsed.lyric_dropout > 1.0f) { if (error) *error = "--lyric-dropout must be in [0, 1]"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--both-dropout")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::finite_float(text.c_str(), &parsed.uncond_dropout) || parsed.uncond_dropout < 0.0f || parsed.uncond_dropout > 1.0f) { if (error) *error = "--both-dropout must be in [0, 1]"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--audio-loss")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::finite_float(text.c_str(), &parsed.audio_loss) || parsed.audio_loss < 0.0f) { if (error) *error = "--audio-loss must be a finite number >= 0"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--audio-tmax")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::finite_float(text.c_str(), &parsed.audio_tmax) || parsed.audio_tmax < 0.0f || parsed.audio_tmax > 1.0f) { if (error) *error = "--audio-tmax must be in [0, 1]"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--audio-frames")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::decimal_i32(text.c_str(), &parsed.audio_frames) || parsed.audio_frames < 1 || parsed.audio_frames > 1500) { if (error) *error = "--audio-frames must be in [1, 1500]"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--audio-margin")) {
            std::string text; if (!detail::value(arg, argc, argv, &i, &text, error) ||
                !detail::decimal_i32(text.c_str(), &parsed.audio_margin) || parsed.audio_margin < 1 || parsed.audio_margin > 512) { if (error) *error = "--audio-margin must be in [1, 512] (at least 1: the VAE decoder is one sample short of ratio*frames)"; return ParseResult::error; }
        } else if (!std::strcmp(arg, "--vae")) {
            if (!detail::value(arg, argc, argv, &i, &parsed.vae_path, error)) return ParseResult::error;
        } else if (!std::strcmp(arg, "--audio-check")) {
            parsed.audio_check = true;
        } else {
            if (error) *error = std::string("unknown option: ") + arg;
            return ParseResult::error;
        }
    }
    if (parsed.eval_base_loss) { if (parsed.steps <= 0) parsed.steps = 1; if (parsed.save_every <= 0 || parsed.save_every > parsed.steps) parsed.save_every = parsed.steps; }
    if (parsed.audio_check) { if (parsed.steps <= 0) parsed.steps = 1; if (parsed.save_every <= 0 || parsed.save_every > parsed.steps) parsed.save_every = parsed.steps; }
    if (parsed.checkpoint.empty() || parsed.dataset.empty() || parsed.output.empty() ||
        parsed.steps <= 0 || parsed.save_every <= 0 || parsed.pause_at > parsed.steps) {
        if (error) *error = "--checkpoint, --dataset, --output, --steps > 0, and --save-every > 0 are required";
        return ParseResult::error;
    }
    if ((parsed.audio_loss > 0.0f || parsed.audio_check) && parsed.vae_path.empty()) {
        if (error) *error = "--audio-loss/--audio-check needs --vae <yue2-vae-standard-*.gguf>";
        return ParseResult::error;
    }
    if (parsed.audio_loss > 0.0f && (parsed.eval_base_loss || parsed.eval_adapted || parsed.meter_only || !parsed.fixture_replay.empty())) {
        if (error) *error = "--audio-loss is a training term and cannot be combined with eval, meter-only or fixture replay";
        return ParseResult::error;
    }
    *config = std::move(parsed);
    return ParseResult::ok;
}

// SIGINT is observed only at step boundaries; it never interrupts a CUDA
// graph or checkpoint write.
void yue2_aitk_install_sigint_handler();
bool yue2_aitk_cancel_requested();
void yue2_aitk_clear_cancel();

// Returns 0 on completion, 130 at a safe cancellation boundary, and 1 on a
// runtime/data/model error. The implementation emits JSONL before CUDA
// allocation and, in strict-f32 mode, sets NVIDIA_TF32_OVERRIDE=0 before
// touching CUDA (bf16 mode lets the remaining F32 GEMMs use TF32).
int yue2_aitk_run(const Config & config, std::string * error);

} // namespace yue2_aitk_runtime
