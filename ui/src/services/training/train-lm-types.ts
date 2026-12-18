// train-lm-types.ts — planner-LM extraction/training/export options, epochs,
// status and capability shapes.

// ── LM training ──────────────────────────────────────────────────────────
export type LmSize = '0.6B' | '1.7B' | '4B';
export type TrainLmStage = 'extract' | 'train' | 'export';

export interface TrainLmOptions {
  /** Base LM size. 4B trains through the engine's low-VRAM path (per-layer
   *  gradient checkpointing + chunked CE); 0.6B/1.7B stay on the naive path. */
  lmSize?: LmSize; // default '0.6B'
  /** Explicit LM GGUF name from capabilities.trainLm.lmModels. Omit to let the
   *  server pick the BF16 model matching lmSize. */
  lmModel?: string;
  /** Which preprocess variant to train from. Omit = the newest variant. */
  variantKey?: string;
  /** Adapter directory stem; final dir is `<adapterName>-<lmSize>`.
   *  Omit = the dataset slug. */
  adapterName?: string;
  targetLoss?: number; // default 0.1;  0 disables auto-stop
  epochs?: number; // default 16 (hard cap)
  rank?: number; // default 16
  alpha?: number; // default 32
  /** Adapter parameterization (2026-07-30). 'lora' is the shipped path and the
   *  default. 'lokr' writes lokr_weights.safetensors in the SAME LyCORIS layout
   *  the DiT trainer writes, gated by the LK1/LK2 rungs. */
  adapterType?: 'lora' | 'lokr'; // default 'lora'
  /** Optimizer (2026-07-30). 'adamw' is the default and the shipped path.
   *  'muon' puts every 2-D parameter whose short side is >= 16 on
   *  orthogonalized-momentum updates — FOR A LoRA THE SHORT SIDE IS THE RANK,
   *  so at rank 16 every matrix qualifies and at rank 8 none would. On the DiT
   *  Muon measured 1.41x fewer epochs to target; on the LM it is unproven. */
  optimizer?: 'adamw' | 'muon' | 'prodigy'; // default 'prodigy' for both LM and DiT (Rob, 2026-09-03)
  muonLrScale?: number; // default 20 (the DiT's measured value)
  muonNsSteps?: number; // default 5
  lokrDim?: number; // default 512  (adapterType==='lokr' only)
  lokrAlpha?: number; // default 512; 0 = dim
  lokrFactor?: number; // default 6
  lokrDecomposeBoth?: boolean; // default true
  learningRate?: number; // default 0.0001
  gradAccum?: number; // default 4
  gradClip?: number; // default 1.0;  0 disables
  warmupRatio?: number; // default 0.05
  weightDecay?: number; // default 0.01
  maxLen?: number; // default 0 = auto-fit from free VRAM
  seed?: number; // default 42
  lossOnCot?: boolean; // default true
  order?: 'shuffle' | 'fixed'; // default 'shuffle'
  milestoneStep?: number; // default 0.1;  0 disables
  milestoneKeep?: number; // default 6
  stages?: TrainLmStage[]; // default ['extract','train','export']
  overwrite?: boolean; // default false — re-extract every song
  stopEngine?: boolean; // default TRUE — stop ace-server for the job
  /** Resume: continue training from this exported adapter run dir
   *  (--init-adapter). Identity hyperparams are adopted from its
   *  lm_train_log.json by the engine; contradictions are refused.
   *  'latest' = newest non-calibrated run of this adapter name, or a scratch
   *  run when there is none. OMITTING THE FIELD MEANS 'latest' (2026-08-12);
   *  send '' to force training from scratch. */
  initAdapter?: string; // default 'latest' = resume if there is one
  /** Run the post-training calibration job (eval candidates x scales, pick
   *  under guards, bake the winner, write hot_step_eval.json).
   *  Default FALSE (2026-08-12) — only an explicit `true` runs it. */
  calibrate?: boolean;
  /** Let calibration repoint this artist's album preset(s) at the served
   *  adapter. Default TRUE. Meaningless when calibrate is false. */
  calibrateRepoint?: boolean;
  /** Per-layer gradient checkpointing + chunked CE. 'auto' (default) turns it on
   *  for 4B, and for smaller bases only when the naive path would have to skip
   *  full-song samples. */
  lowVram?: 'auto' | 'on' | 'off'; // default 'auto'
  attnHeadBlock?: number; // default 0 = engine picks
  chunk?: number; // default 0 = engine default (128)
  // ── LM speed levers (2026-07-28 plan §2.4). Verbatim contract text. ──────
  /** Projection GEMM dtype. 'f32-window' is the shipped per-segment F32 weight
   *  cast (still the CLI's own default, ace-train.cpp). 'bf16' runs the
   *  projections in BF16 and rewrites the backward activation-gradient nodes;
   *  ~1.65-1.78x on the projection mix, but it changes the trained weights
   *  (BF16 gradient rounding) and requires the CUDA backend + a BF16-native
   *  base + low-VRAM (the engine forces low-VRAM mode itself). Neither of the
   *  other two is a hard fatal any more (2026-07-29): a non-CUDA backend or a
   *  non-BF16-native base each warn and fall back to 'f32-window'
   *  (lm-train-run.h) — the same graceful-fallback treatment as the DiT
   *  mirror. The SERVER default is 'bf16' (training.ts train-lm handler). */
  weights?: 'f32-window' | 'bf16'; // default 'bf16'
  /** Micro-batch size 1..8, or 'auto' (largest of {1,2,4} that fits without
   *  dropping a song). >1 forces low-VRAM mode. */
  batch?: number | 'auto'; // default 1
  /** MUL_MAT activation-gradient formulation (HOT-ggml mm-backward).
   *  'outprod' is upstream ggml's out_prod(W, transpose(grad)), which ggml-cuda
   *  implements F32-only. 'mm' emits mul_mat(cont(transpose(W)), grad) — the
   *  same shape and the same maths, but dtype-agnostic, so a BF16 weight uses
   *  BF16 tensor cores (~1.7-1.8x per layer per step on an RTX 5090). Unlike
   *  `weights` it does NOT change which quantity is computed.
   *
   *  THE LM SERVER DEFAULT IS 'outprod', unlike train-dit's 'mm': `weights:
   *  'bf16'` already reaches the same mul_mat backward by rewriting ggml's
   *  out_prod nodes in place (lm-bf16.h), and that rewrite aborts when --bwd mm
   *  leaves it nothing to rewrite. The pair is refused with a 400. */
  bwd?: 'outprod' | 'mm'; // default 'outprod' (train-dit defaults to 'mm')
  // ── Caption dropout + prior preservation (2026-09-02) ────────────────────
  /** Fraction of style steps trained with the caption dropped. 0 = off. */
  captionDropout?: number; // default 0.3 (2026-09-03; was 0), 0..1
  // ── Parameterization + soft prompt (2026-09-04). LoRA type only. ────────
  rslora?: boolean; // alpha/sqrt(r) scaling
  loraPlusRatio?: number; // B at ratio x A's LR; 1 = off
  artistToken?: string; // absent = on, named after the adapter; '' = off
  artistTokenK?: number; // default 32
  artistTokenLr?: number; // default 5e-3
  prefixN?: number; // K/V prefix columns per layer; 0 = off
  /** Prior-preservation cadence: every Nth step regularises against an
   *  unrelated corpus instead of the artist's codes. 0 = off; >=2 when on. */
  regEvery?: number; // default 3 (2026-09-03; was 0 = off)
  regTopk?: number; // default 64
  regSongs?: number; // default 24
  /** 'auto' picks up to 6 other 600s-cap artists server-side; an explicit
   *  array must be absolute lm_codes.jsonl paths. */
  regCorpora?: 'auto' | string[]; // default 'auto'
  /** Prior teacher (docs/plans/lm-attr-probe/OVERNIGHT.md "Live teacher spec").
   *  'cached' is today's byte-identical top-K prior (~18% coverage of the
   *  base's code-vocabulary mass). 'live' scores every reg step against the
   *  frozen base's FULL live next-token distribution instead — 100% coverage,
   *  no cache, no K. Meaningless when regEvery is 0. */
  regTeacher?: 'cached' | 'live'; // default 'cached'
  /** Attention backend (2026-09-02, docs/plans/2026-09-02-lm-flash-attn.md
   *  Stream B) — the DiT's attnBackend ported to train-lm. 'exact' is the
   *  byte-identical graph; 'flash' routes through the fused
   *  ggml_flash_attn_train/_back kernels. Experimental and unvalidated by ear
   *  on the LM — the Training Studio checkbox ships OFF, unlike the DiT's
   *  on-by-default. Mutually exclusive with attnHeadBlock > 0 (400). */
  attnBackend?: 'exact' | 'flash' | 'flash-f32'; // default 'exact'
}

export interface TrainLmEpoch {
  epoch: number;
  loss: number;
  lr: number;
  gradNorm: number;
  ms: number;
}

export interface TrainLmStatus {
  /** '' when the dataset has no preprocessed variant at all. */
  variantKey: string;
  tensorsDir: string; // absolute, '' if none
  /** lm_codes.jsonl */
  codesPath: string; // absolute, '' if none
  codesExists: boolean;
  codesCount: number; // rows in lm_codes.jsonl
  codesStale: number; // rows whose tensor file changed since extract
  codesMissing: number; // cached tensors with no codes row
  adapterName: string; // stem, without the -<size> suffix
  adapterDir: string; // absolute; the newest trained run, else the artist dir
  adapterExists: boolean; // adapter_model.safetensors present
  adapterBytes: number;
  lmSize: string; // from lm_train_log.json, '' if unknown
  trainedAt: string; // ISO, '' if unknown
  finalLoss: number; // -1 if unknown
  bestLoss: number; // -1 if unknown
  epochsRun: number; // 0 if unknown
  targetLoss: number; // -1 if unknown
  stoppedOnTarget: boolean;
  epochs: TrainLmEpoch[]; // [] if unknown
  milestones: Array<{ loss: number; epoch: number; path: string }>;
}

export interface TrainLmCapabilities {
  available: boolean; // ace-train binary found
  lmModels: string[]; // from the cached /props snapshot (models.lm)
  /** Sizes this build can train: ['0.6B','1.7B','4B']. */
  sizes: LmSize[];
  /** size -> preferred BF16 model name; '' when none is installed. */
  defaultLmBySize: Record<string, string>;
  adaptersRoot: string; // <adapters>/lm
}
