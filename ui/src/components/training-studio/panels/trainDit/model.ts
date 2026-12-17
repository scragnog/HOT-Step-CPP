import type { AdapterMethod } from '../../lib/adapterMethod';
import type { DitAdapterType, TrainDitStage } from '@/services/trainingApi';
import {
  ACE_DIT_QUALITY_PRESETS,
  ACE_DIT_LOKR_TARGET_LOSS,
  ACE_DIT_LOKR_EPOCHS,
  ACE_DIT_FORM_DEFAULTS,
  ACE_DIT_LOKR_FORM_DEFAULTS,
} from '../../../../../../server/src/contracts/trainingRecipes';

export type DitQuality = 'fast' | 'balanced' | 'thorough';

/** How the crop box is being *displayed*. Form-local only — the wire field stays
 *  `crop`, in raw latent frames, exactly as the engine and the API expect. */
export type CropMode = 'auto' | 'seconds' | 'frames';

/** Latent frame rate of the preprocess cache (preprocess_meta.json latent_fps). */
export const LATENT_FPS = 25;

/** The DiT patch size is 2, so an odd crop is a frame the trainer cannot use. */
export const secondsToFrames = (seconds: number): number => {
  const f = Math.round(seconds * LATENT_FPS);
  return f - (f % 2);
};

/** Everything the panel needs to POST, with every default already resolved. */
export interface TrainDitFormState {
  adapterName: string;
  quality: DitQuality;
  targetLoss: number;
  epochs: number;
  adapterType: DitAdapterType;
  rank: number;
  alpha: number;
  /** LyCORIS LoKR factors (K2). Only meaningful when adapterType==='lokr' —
   *  always present so a type toggle never has to invent them. */
  lokrDim: number;
  lokrAlpha: number;
  lokrFactor: number;
  lokrDecomposeBoth: boolean;
  targetMlp: boolean;
  /** Parameterization (2026-09-04): DoRA / HiRA / LoHa are mutually exclusive
   *  reshapings of the LoRA update; rsLoRA and LoRA+ stack with any of them.
   *  All inert under 'lokr'. None ear-validated yet — measured gates only. */
  dora: boolean;
  rslora: boolean;
  hira: boolean;
  loha: boolean;
  pissa: boolean; // init only; plain LoRA
  hra: boolean; // orthogonal (reflections); excludes the others
  loraPlusRatio: number; // 1 = off
  layers: number; // 0 = auto (top-K depth)
  crop: number; // 0 = auto-fit
  cropMin: number;
  cropMax: number;
  learningRate: number;
  gradAccum: number;
  gradClip: number;
  warmupRatio: number;
  weightDecay: number;
  lossWeighting: 'none' | 'flow_snr';
  snrGamma: number;
  tBias: number;
  channelBalance: boolean;
  timestepMu: number;
  timestepSigma: number;
  tMin: number;
  tMax: number;
  cfgRatio: number;
  genreRatio: number;
  seed: number;
  order: 'shuffle' | 'fixed';
  milestoneStep: number;
  milestoneKeep: number;
  vramReserveMb: number;
  /** Frozen-weight mirror precision — storage and compute are separate choices
   *  (see trainingApi.ts). 'bf16-f32' is bf16 storage with f32 arithmetic. */
  mirror: 'f32' | 'bf16' | 'bf16-f32';
  /** MUL_MAT activation-gradient formulation (HOT-ggml mm-backward).
   *  'mm' is the fast tensor-core backward and the server default. */
  bwd: 'outprod' | 'mm';
  /** Attention backend (2026-09-01, docs/plans/2026-09-01-flash-attn-backward.md).
   *  'exact' is today's byte-identical dit_attn_f32 graph, the default. 'flash'
   *  routes through the fused ggml_flash_attn_train/_back kernels, which is
   *  what makes full-song training crops affordable — experimental, and slower
   *  per step. */
  attnBackend: 'exact' | 'flash';
  cropJitter: boolean;
  optimizer: 'adamw' | 'muon' | 'prodigy';
  muonLrScale: number;
  muonNsSteps: number;
  /** Crops per micro-batch, from that many DIFFERENT songs (design §2.2). */
  batch: number;
  /** Gradient-checkpointing segments: 0 = off, 1 = auto, 2-32 = fixed. */
  ckptSegments: number;
  stages: TrainDitStage[];
  overwrite: boolean;
  stopEngine: boolean;
  /** Resume: continue from the newest non-calibrated run of this adapter name.
   *  Default ON (Rob, 2026-08-13). */
  resumeFromLatest: boolean;
  /** Post-training latent-Frechet calibration. Default OFF (Rob, 2026-08-13);
   *  it was ON from 2026-08-11. */
  calibrate: boolean;
  /** Let calibration repoint this artist's album preset(s). Default ON. */
  calibrateRepoint: boolean;
}

/** §2.6 defaults, with the DiT retune applied: 400 epochs, r128/a256, 30 %
 *  genre conditioning and the MLP projections trained. Kept in lockstep with
 *  the train-dit route's own numOpt fallbacks (server/src/routes/training.ts)
 *  and DitTrainArgs (engine/src/train/dit-train-run.h). */
export const TRAIN_DIT_DEFAULTS: TrainDitFormState = ACE_DIT_FORM_DEFAULTS as TrainDitFormState;

/** K1/K2 (lokr-dit-training plan §0): LoKR is the UI's DEFAULT adapter type —
 *  Rob's validated preference (Uber-LoKR-4). Same base as TRAIN_DIT_DEFAULTS,
 *  patched with the preset's four adapter fields plus the loss-shape knobs the
 *  preset agrees with (lr/loss-weighting/target-loss/weight-decay), plus
 *  gradAccum, which the preset's lr is inseparable from. Everything else
 *  (epochs, targetMlp, cfgRatio, channelBalance, seed, milestoneStep…) stays at
 *  the shared default.
 *
 *  crop stays 0 (auto-fit) like the shared default. It shipped as a fixed 60 s
 *  window to match Side-Step's chunk_duration, but the auto-fit reduces CROP
 *  before it reduces DEPTH: pinning the window is what forces the depth ladder
 *  down instead, so a 32 GB card would train a partial-depth adapter to keep the
 *  60 s. Auto keeps all 32 layers and takes the longest window that genuinely
 *  fits. DIT_LOKR_CROP_FRAMES below is still where the Seconds/Frames control
 *  lands when the user leaves auto. */
export const DIT_LOKR_CROP_FRAMES = 1500; // 60 s at 25 latent fps

export const TRAIN_DIT_LOKR_DEFAULTS: TrainDitFormState =
  ACE_DIT_LOKR_FORM_DEFAULTS as TrainDitFormState;

/** Which unit to show `crop` in. State, not a pure derivation: once the box holds
 *  a number, seconds and frames are the same value and only the user's last
 *  choice distinguishes them. This is the seed for that state. */
/** What the adapter-type row offers. LoKR is its own adapter type; the other
 *  five are the LoRA type with one parameterization flag set, so the wire
 *  format is unchanged (adapterType 'lora' + dora/hira/loha/hra) and every
 *  existing preset, route and loader keeps working. Rob, 2026-09-05: "they
 *  should all be available" — as first-class choices, not checkboxes under
 *  Advanced. */
export type DitMethod = AdapterMethod;
/** i18n suffixes under trainingStudio.train.dit.* for each method's button
 *  label and hover text. */
/** The row's order: LoKR first (the default), then the LoRA family. */
export const DIT_METHODS = [
  'lokr',
  'lora',
  'dora',
  'hira',
  'loha',
  'hra',
] as const satisfies readonly DitMethod[];

export const METHOD_KEYS: Record<DitMethod, { label: string; info: string }> = {
  lokr: { label: 'adapterTypeLokr', info: 'adapterTypeInfo' },
  lora: { label: 'adapterTypeLora', info: 'adapterTypeInfo' },
  dora: { label: 'dora', info: 'doraInfo' },
  hira: { label: 'hira', info: 'hiraInfo' },
  loha: { label: 'loha', info: 'lohaInfo' },
  hra: { label: 'hra', info: 'hraInfo' },
};

export const deriveCropMode = (state: TrainDitFormState): CropMode => {
  if (state.crop === 0) return 'auto';
  // The LoKR window is authored in seconds, so show it in seconds.
  if (state.adapterType === 'lokr' && state.crop === DIT_LOKR_CROP_FRAMES) return 'seconds';
  return 'frames';
};

/** §5.2 quality dial. Each preset patches the SAME key set so flipping back and
 *  forth is reversible — the plan names targetLoss only under Thorough, which on
 *  its own would leave 0.3 stuck after switching away from it. */
// Balanced IS the default state, so its values have to BE the new defaults —
// leaving them behind would mean the dial silently undid the retune the moment
// anyone clicked the button that was already highlighted. Fast and Thorough are
// re-spaced around it to keep the dial monotone. milestoneStep stays 0 across
// all three (2026-07-30): the best adapter is kept regardless, so snapshots are
// an explicit choice, not something a quality click turns back on.
// Target-loss ladder re-spaced 2026-08-13 around the new 0.1 default (was
// 0.3/0.2/0.15): Balanced must equal TRAIN_DIT_DEFAULTS.targetLoss, and
// Thorough has to stay below it to keep the dial monotone.
export const DIT_QUALITY_PRESETS: Record<DitQuality, Partial<TrainDitFormState>> = ACE_DIT_QUALITY_PRESETS;

/** LoKR's targets were 0.6/0.6/0.5 — its validated auto-stop under the old
 *  "unreached target ships the LAST adapter" rule. With the best adapter now
 *  always kept, LoKR tracks the same ambitious targets as LoRA. Balanced MUST
 *  equal TRAIN_DIT_LOKR_DEFAULTS.targetLoss so the already-highlighted button
 *  is a no-op. */
export const DIT_LOKR_TARGET_LOSS: Record<DitQuality, number> = ACE_DIT_LOKR_TARGET_LOSS;

/** Same reasoning for the epoch counts: the presets above are LoRA's 100/400/800,
 *  and LoKR's validated horizon is 250 (2026-07-30 A/B — see the epochs comment
 *  in TRAIN_DIT_LOKR_DEFAULTS). Balanced MUST be 250 here for the same reason it
 *  is 400 there: it is the default state, so clicking the already-highlighted
 *  button has to be a no-op rather than a silent undo of the retune. Fast and
 *  Thorough keep the dial monotone around it. */
export const DIT_LOKR_EPOCHS: Record<DitQuality, number> = ACE_DIT_LOKR_EPOCHS;

export const ALL_STAGES: TrainDitStage[] = ['train', 'export'];
export const QUALITIES: DitQuality[] = ['fast', 'balanced', 'thorough'];

