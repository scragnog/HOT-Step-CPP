import { ACE_LM_FORM_DEFAULTS } from '../../../../../../server/src/contracts/trainingRecipes';
import type { AdapterMethod } from '../../lib/adapterMethod';
import type { LmSize, TrainLmStage, TrainingCapabilities } from '@/services/trainingApi';

export interface TrainLmFormState {
  lmSize: LmSize;
  lmModel: string; // '' = let the server pick the BF16 base for lmSize
  adapterName: string;
  targetLoss: number;
  epochs: number;
  adapterType: 'lora' | 'lokr';
  optimizer: 'adamw' | 'muon' | 'prodigy';
  muonLrScale: number;
  rank: number;
  alpha: number;
  lokrDim: number;
  lokrAlpha: number;
  lokrFactor: number;
  learningRate: number;
  gradAccum: number;
  gradClip: number;
  warmupRatio: number;
  weightDecay: number;
  maxLen: number; // 0 = auto-fit from free VRAM
  seed: number;
  order: 'shuffle' | 'fixed';
  lossOnCot: boolean;
  milestoneStep: number;
  milestoneKeep: number;
  stages: TrainLmStage[];
  overwrite: boolean;
  stopEngine: boolean;
  /** Resume: continue from the newest non-calibrated run of this adapter name
   *  (server resolves the 'latest' sentinel; engine adopts identity).
   *  Default ON (Rob, 2026-08-12). */
  resumeFromLatest: boolean;
  /** Post-training calibration: eval old-vs-new x scales, pick under guards,
   *  bake the winner, write the score sidecar. Default OFF (Rob, 2026-08-12);
   *  it was ON from 2026-08-10. */
  calibrate: boolean;
  /** Let calibration repoint this artist's album preset(s). Default ON. */
  calibrateRepoint: boolean;
  /** Projection GEMM dtype (speed lever A). 'f32-window' is the default; note
   *  that on the LM 'bf16' is also the only route to the mul_mat backward, so
   *  this is a precision/speed trade, not a free dial. */
  weights: 'f32-window' | 'bf16';
  /** Micro-batch size (speed lever B). 1 is the shipped path. */
  batch: number | 'auto';
  /** MUL_MAT activation-gradient formulation (HOT-ggml mm-backward).
   *  'mm' is the fast tensor-core backward and the server default. */
  bwd: 'outprod' | 'mm';
  /** Fraction of style steps trained with the caption dropped, forcing the
   *  planner to lean on the artist's own code statistics instead of
   *  memorising caption -> codes (2026-09-02, ported from the MM3 LM
   *  trainer). 0 = off. */
  captionDropout: number;
  /** Parameterization + soft prompt (2026-09-04). LoRA type only. The artist
   *  token and prefix train WITH the LoRA and ship in the same file.
   *
   *  dora/hira/loha/pissa/hra (2026-09-05) port train-dit's method row onto
   *  the LM trainer — same DitMethod shape (see TrainDitForm.tsx), same
   *  mutual exclusivity, same LoRA-only restriction. ace-train's train-lm
   *  parser does not accept the five underlying flags yet (the DiT trainer
   *  does); a run that sets one is refused with exit 2 on an engine build
   *  that predates the port, same "loud refusal beats a silent no-op" choice
   *  every other new-flag rollout in this codebase makes. */
  rslora: boolean;
  dora: boolean;
  hira: boolean;
  loha: boolean;
  pissa: boolean;
  hotPizza: boolean;
  hra: boolean;
  loraPlusRatio: number;
  artistTokenOn: boolean; // default on (Rob, 2026-09-04: arm 05 by ear)
  artistToken: string; // '' = the adapter's name
  artistTokenK: number;
  artistTokenLr: number;
  prefixN: number;
  /** Prior preservation (2026-09-02): every Nth step regularises against an
   *  UNRELATED corpus's own base-model predictions instead of the artist's
   *  codes. 0 = off. The corpus is picked automatically server-side. */
  regEvery: number;
  regTopk: number;
  regSongs: number;
  /** Prior teacher (docs/plans/lm-attr-probe/OVERNIGHT.md "Live teacher
   *  spec"). 'cached' is today's byte-identical top-K prior (~18% coverage of
   *  the base's code-vocabulary mass); 'live' scores every reg step against
   *  the frozen base's full live distribution instead — 100% coverage, no
   *  cache, no K. Meaningless when regEvery is 0. */
  regTeacher: 'cached' | 'live';
  /** Attention backend (2026-09-02, docs/plans/2026-09-02-lm-flash-attn.md
   *  Stream B) — the DiT's attnBackend ported to train-lm. 'exact' is
   *  today's byte-identical graph; 'flash' routes through the fused
   *  ggml_flash_attn_train/_back kernels the DiT trainer already uses.
   *  DEFAULT OFF (Rob, 2026-09-02) — unlike the DiT's on-by-default, this is
   *  new and unvalidated by ear on the LM. 'flash-f32' is API-only; this
   *  form never produces it. */
  attnBackend: 'exact' | 'flash';
  /** Per-layer attention head block size — 0 = engine picks. No control in
   *  this form exposes a nonzero value today (the field exists so the flash
   *  checkbox can disable itself if a value ever arrives from stored
   *  per-stage defaults): flash has no S² term for head-blocking to cut, and
   *  the server 400s the pair. */
  attnHeadBlock: number;
}

export const TRAIN_LM_DEFAULTS: TrainLmFormState = ACE_LM_FORM_DEFAULTS as TrainLmFormState;

export const ALL_STAGES: TrainLmStage[] = ['extract', 'train', 'export'];
/** What each pipeline stage does, for the stage toggles' hover cards. */
export const STAGE_INFO: Record<TrainLmStage, string> = {
  extract:
    'Extracts 5 Hz codes and captions from the dataset before training starts. Skip it only when a previous run already cached them and nothing changed underneath.',
  train:
    'Runs the actual training loop that produces the adapter. Turning this off with extract or export on lets you re-run just the surrounding step.',
  export:
    'Bakes the trained checkpoint into the adapter file the app loads at generation time. Skip it to train without producing a usable adapter yet.',
};
export const LM_SIZES: LmSize[] = ['0.6B', '1.7B', '4B'];
// Lever B (micro-batching) was closed by its own build gate and never written:
// ace-train refuses `--batch >1` at exit 2 and the server 400s before the job is
// queued. Offering 2/4/8/auto would be a dropdown whose every non-default value
// is a guaranteed failure — and, because the runner stops ace-server before it
// spawns ace-train, a failure that bounces the user's engine on the way. The
// control stays visible and disabled so the decision is documented where the
// question gets asked, rather than silently vanishing.
export const BATCH_CHOICES: Array<number | 'auto'> = [1];

/** What the adapter-type row offers (2026-09-05), same shape as train-dit's
 *  DitMethod (TrainDitForm.tsx): LoKr is its own type; DoRA/HiRA/LoHa/HRA are
 *  the LoRA type with one parameterization flag set, so PiSSA/rsLoRA/LoRA+
 *  sit underneath as checkboxes rather than as buttons of their own. */
export type LmMethod = AdapterMethod;
/** i18n suffixes under trainingStudio.train.lm.* for each method's button
 *  label and hover text. dora/hira/loha/hra get their OWN Info keys — not the
 *  DiT's — because the DiT hover text carries DiT-specific measured facts
 *  (crop/depth findings) that say nothing about the LM. */
/** The row's order: LoKR first, then the LoRA family. */
export const LM_METHODS = [
  'lokr',
  'lora',
  'dora',
  'hira',
  'loha',
  'hra',
] as const satisfies readonly LmMethod[];

export const METHOD_KEYS: Record<LmMethod, { label: string; info: string }> = {
  lokr: { label: 'adapterLokr', info: 'adapterTypeHint' },
  lora: { label: 'adapterLora', info: 'adapterTypeHint' },
  dora: { label: 'dora', info: 'doraInfo' },
  hira: { label: 'hira', info: 'hiraInfo' },
  loha: { label: 'loha', info: 'lohaInfo' },
  hra: { label: 'hra', info: 'hraInfo' },
};

export interface Props {
  capabilities: TrainingCapabilities | null;
  value: TrainLmFormState;
  onChange: (patch: Partial<TrainLmFormState>) => void;
  /** Locks every control (a job is running, or a start is in flight). */
  disabled?: boolean;
  starting?: boolean;
  onStart: () => void;
  /** Place the controls inside a folding stage while keeping its validated action visible. */
  renderLayout?: (controls: React.ReactNode, action: React.ReactNode) => React.ReactNode;
  /** The one `vram` metric event of the live/last run (4B plan §1.3). null
   *  before the engine has reported, in which case the static per-size hint
   *  stands on its own. */
  vram?: {
    mode: string;
    maxLen: number;
    estMb: number;
    freeMb: number;
    baseMb: number;
    ckptMb: number;
    segPeakMb: number;
  } | null;
}
