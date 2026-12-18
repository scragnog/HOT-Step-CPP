// stream.ts — the SSE event union the job stream emits, and the structured
// metric payload inside it. Consumers must ignore unknown `metric` values.
import type { SampleLabelStatus, TrainingSample } from './datasets';
import type { TrainingJobStatus, TrainingJobSummary, TrainingPreview } from './shared';

// ── SSE stream ───────────────────────────────────────────────────────────

/** Structured training numbers (L21). Additive member of TrainingStreamEvent —
 *  consumers MUST ignore unknown `metric` values rather than throwing. */
export interface TrainingMetricEvent {
  type: 'metric';
  /** `eval` is held-out loss — the only series that can distinguish learning
   *  from memorising, and therefore the one worth watching. */
  /** `target` announces a target-loss run's stopping line once, at the top of
   *  the run, carrying `loss` (the target) and `totalSteps` (the cap the run
   *  still ends at if the target never arrives). */
  metric: 'vram' | 'data' | 'step' | 'epoch' | 'milestone' | 'eval' | 'target';
  ts: number;
  // epoch / step
  epoch?: number;
  epochs?: number;
  step?: number;
  totalSteps?: number;
  loss?: number;
  lr?: number;
  /** YuE2 joint: raw planner and cursor cross-entropy, absent on frozen steps. */
  arCe?: number;
  cursorCe?: number;
  arKl?: number;
  /** YuE2 joint: the decoder's flow loss for this step; the only loss once
   *  the planner is frozen. */
  narMse?: number;
  /** YuE2 joint: true once the planner is frozen (decoder-only steps). */
  plannerFrozen?: boolean;
  /** YuE2 joint: `loss` is the decoder's alone (planner frozen), so it is not
   *  comparable with the composite an earlier step reports. */
  decoderOnly?: boolean;
  /** YuE2 joint, at a checkpoint: reconstruction meter and drift from base. */
  narRecon?: number;
  narDrift?: number;
  gradNorm?: number;
  clipScale?: number;
  /** Wall time of THIS step, not elapsed. The direct spill signal. */
  stepMs?: number;
  /** YuE2 joint: cumulative training time for the run (sum of step_ms across
   *  preview segments and resumes; excludes loads, checkpoints, previews). */
  trainMs?: number;
  /** eval: how many fixed held-out crops the number averages. */
  crops?: number;
  /** YuE2 joint, on `eval`: one planner-gate reading (held-out CE). */
  plannerGate?: {
    ce: number;
    best: number;
    bestStep: number;
    stale: number;
    patience: number;
    armed: boolean;
    epoch: number;
    items: number;
  };
  etaMs?: number;
  ms?: number;
  best?: boolean;
  /** Resumed runs: epochs of the earlier run. This run's `epoch` counts from 1 again. */
  priorEpochs?: number;
  // vram
  freeMb?: number;
  totalMb?: number;
  /** VRAM in USE. The ACE path reports free/total; MM3 reports used directly,
   *  because "how close to the ceiling is this run" is the number that decides
   *  whether a step takes 4 s or spills to host memory and takes ten times
   *  that. */
  usedMb?: number;
  estMb?: number;
  vramMb?: number;
  maxLen?: number;
  // data
  samples?: number;
  skippedLong?: number;
  stepsPerEpoch?: number;
  loraParams?: number;
  // milestone
  path?: string;
  // train-dit additions (§2.6). Optional fields on the EXISTING interface —
  // deliberately not a new union member, so every consumer keeps working.
  crop?: number; // latent frames in the active crop window
  layers?: number; // trained decoder-layer count (top-K)
  t?: number; // last micro-step timestep (telemetry)
  ma5?: number; // 5-epoch moving average (the target-loss quantity)
  rawLoss?: number; // unweighted MSE, for telemetry
  // train-lm low-VRAM additions (4B plan §2.2). All optional, additive.
  mode?: string; // 'naive' | 'lowvram'
  baseMb?: number; // resident base weights
  ckptMb?: number; // per-layer checkpoint buffers
  segPeakMb?: number; // transient peak of one segment graph
  // train-lm speed levers (2026-07-28 plan §2.2/§2.4). All optional, additive.
  // §2.4's verbatim three:
  weights?: string;
  batch?: number;
  padPct?: number;
  // …plus the rest of §2.2's JSONL fields, which the server relay forwards by
  // name and therefore need a home on this interface.
  batchSource?: string; // vram: 'user' | 'auto'
  batches?: number; // data: micro-batches per epoch
  padTokens?: number; // data: padding tokens added by batching
  // NB `samples` (declared above under `data`) is reused by `step` as the
  // per-optimizer-step sample count (micro * B_cur); no new field needed.
  // Attention backend additions (2026-09-02 lm-flash-attn plan, Stream B).
  // `attn` is the requested mode; `attnPrec` is the RESOLVED precision the
  // flash kernels actually ran at ('tf32' vs 'f32') — op_params zero-init is
  // GGML_PREC_DEFAULT, so the requested mode alone cannot say which. Both
  // optional and additive on the `vram` event.
  attn?: string;
  attnPrec?: string;
}

export type TrainingStreamEvent =
  | { type: 'job'; job: TrainingJobSummary } // first event on connect + on any status change
  | {
      type: 'progress';
      done: number;
      total: number;
      failed: number;
      phase: string;
      currentSampleId: string | null;
      engineQueueDepth: number;
    }
  | {
      type: 'sample';
      sampleId: string;
      status: SampleLabelStatus;
      sample?: TrainingSample;
      error?: string; // `sample` present on success
    }
  | { type: 'log'; level: 'info' | 'warn' | 'error'; message: string; ts: number }
  | { type: 'preview'; run: string; preview: TrainingPreview }
  | TrainingMetricEvent
  | { type: 'status'; status: TrainingJobStatus; error?: string }; // terminal; server closes after this
