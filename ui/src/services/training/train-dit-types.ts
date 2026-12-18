// train-dit-types.ts — DiT adapter training options/status and the combined
// capability payload the studio reads once per boot.
import type { TrainLmCapabilities } from './train-lm-types';

// ── DiT training ─────────────────────────────────────────────────────────
export type DitAdapterType = 'lora' | 'lokr';
export type TrainDitStage = 'train' | 'export';

/** ACE-Step DiT checkpoint previews (server aceDitPreview.ts). */
export interface AceDitPreviewOptions {
  enabled: boolean;
  everySteps: number;
  takes: number;
  seconds: number;
  seed: number;
  parallel: boolean;
  baseline: boolean;
  previewSampleId?: string;
  caption?: string;
  lyrics?: string;
  lyricsSource?: 'dataset';
}

export interface AceDitPreviewRecord {
  id: string;
  step: number;
  kind: 'base' | 'step' | 'final';
  seed: number;
  seedKind: 'fixed' | 'random';
  status: 'rendering' | 'done' | 'failed' | 'skipped';
  seconds: number;
  alternateTrack?: string;
  savedEpoch?: number;
  error?: string;
  renderMs?: number;
  createdAt: number;
  audioUrl: string | null;
}

export interface AceDitPreviewList {
  run: string | null;
  prompt: {
    caption: string;
    lyrics: string;
    track: string | null;
    lyricsFrom: string;
    seconds: number;
    seed: number;
  } | null;
  checkpoints: number[];
  previews: AceDitPreviewRecord[];
  live: { jobId: string; previewEvery: number; parallel: boolean } | null;
}

export interface TrainDitOptions {
  /** Checkpoint previews; absent = none. */
  preview?: AceDitPreviewOptions;
  /** Which preprocess variant to train from. Omit = the newest variant. */
  variantKey?: string;
  /** Adapter directory name under <adapters>/. Omit = the dataset slug. */
  adapterName?: string;
  /** Engine CLI default stays 'lora' for back-compat; the UI form defaults
   *  to 'lokr' (K1). */
  adapterType?: DitAdapterType; // default 'lora'
  rank?: number; // default 128 (adapterType==='lora' only)
  alpha?: number; // default 256 (adapterType==='lora' only)
  /** LyCORIS LoKR factors, per Rob's Uber-LoKR-4 preset (K2). Ignored unless
   *  adapterType==='lokr'. */
  lokrDim?: number; // default 512, range [4,4096]
  lokrAlpha?: number; // default 512, range (0,8192]; 0 -> dim
  lokrFactor?: number; // default 6, -1 or [2,64]
  lokrDecomposeBoth?: boolean; // default true (parity knob; inert at dim 512)
  targetMlp?: boolean; // default true
  // ── Parameterization (2026-09-04). LoRA type only; dora/hira/loha exclusive.
  dora?: boolean;
  rslora?: boolean;
  hira?: boolean;
  loha?: boolean;
  pissa?: boolean;
  hotPizza?: boolean; // PiSSA with the rank mask on the principal component (implies pissa)                 // principal-direction init; plain LoRA only
  hra?: boolean; // Householder reflections; rank must be even
  loraPlusRatio?: number; // 1 = off
  layers?: number; // default 0 = auto (top-K depth)
  crop?: number; // default 0 = auto-fit
  cropMin?: number; // default 375
  cropMax?: number; // default 1250
  targetLoss?: number; // default 0.1;  0 disables auto-stop
  epochs?: number; // default 400 (hard cap)
  learningRate?: number; // default 0.0005 (lora) / 0.01 (lokr, K2)
  gradAccum?: number; // default 4 (lora) / 20 (lokr — Side-Step's effective batch 20, which the lokr lr assumes)
  gradClip?: number; // default 1.0;  0 disables
  warmupRatio?: number; // default 0.05
  weightDecay?: number; // default 0.01 (lora) / 0.001 (lokr, K2)
  lossWeighting?: 'none' | 'flow_snr'; // default 'flow_snr' (lora) / 'none' (lokr, K2)
  snrGamma?: number; // default 5.0
  tBias?: number; // default 0.5
  channelBalance?: boolean; // default true
  timestepMu?: number; // default -0.4
  timestepSigma?: number; // default 1.0
  tMin?: number; // default 0
  tMax?: number; // default 1
  cfgRatio?: number; // default 0.15
  genreRatio?: number; // default 30 (percent)
  seed?: number; // default 42
  order?: 'shuffle' | 'fixed'; // default 'shuffle'
  milestoneStep?: number; // default 0.1;  0 disables
  milestoneKeep?: number; // default 6
  vramReserveMb?: number; // default 2048
  /** Resume: continue training from this exported adapter run dir
   *  (--init-adapter). Identity hyperparams are adopted from its
   *  dit_train_log.json by the engine; contradictions are refused.
   *  'latest' = newest non-calibrated run of this adapter name, or a scratch
   *  run when there is none. OMITTING THE FIELD MEANS 'latest' (2026-08-13);
   *  send '' to force training from scratch. */
  initAdapter?: string; // default 'latest' = resume if there is one
  /** Run the post-training DiT calibration job (latent-Frechet eval of
   *  old-vs-new x scales, strict-win pick, bake, sidecar).
   *  Default FALSE (2026-08-13) — only an explicit `true` runs it. */
  calibrate?: boolean;
  /** Let calibration repoint this artist's album preset(s). Default TRUE. */
  calibrateRepoint?: boolean;
  /** Frozen-weight mirror precision. Three values covering two independent
   *  decisions — what a frozen trainable-layer weight is STORED as, and what
   *  its matmul is COMPUTED in:
   *    'f32'      store f32, compute f32. The original path. ~8 GB more
   *               resident on a 32-layer XL base, and under --attn flash that
   *               is crop: measured on mika_lifeincartoonmotion, auto-fit 610
   *               against 1632 for bf16.
   *    'bf16'     store bf16, compute bf16 (2026-07-29). Halves the mirror, but
   *               rounds ACTIVATIONS and GRADIENTS to bf16 at every
   *               trainable-layer GEMM — which Rob hears as coarse, "bitty"
   *               renders (2026-09-02).
   *    'bf16-f32' store bf16, compute f32 (2026-09-02). Same mirror bytes as
   *               'bf16'; the graph casts each weight to F32 at its mul_mat
   *               site, so the arithmetic is the f32 mirror's — measured
   *               bit-identical loss and gnorm over three epochs — for ~180 MB
   *               of transient arena and ~5 % of bf16's crop (1556 vs 1632).
   *  The bf16 half needs the CUDA backend either way; on CPU/Vulkan the engine
   *  warns and falls back to 'f32' itself (dit-train-run.h). */
  mirror?: 'f32' | 'bf16' | 'bf16-f32'; // server default 'bf16'; the UI sends 'bf16-f32'
  /** MUL_MAT activation-gradient formulation (HOT-ggml mm-backward).
   *  'outprod' is upstream ggml's out_prod(W, transpose(grad)), which ggml-cuda
   *  implements F32-only. 'mm' emits mul_mat(cont(transpose(W)), grad) — the
   *  same shape and the same maths, but dtype-agnostic, so a BF16 mirror uses
   *  BF16 tensor cores (~1.7-1.8x per layer per step on an RTX 5090). SERVER
   *  default is 'mm'. */
  bwd?: 'outprod' | 'mm'; // default 'mm'
  /** Optimizer for the trainable parameters (2026-07-30). 'adamw' is the
   *  shipped path and the default; 'muon' puts every 2-D parameter whose SHORT
   *  side is >= muonMinDim on orthogonalized-momentum (Newton-Schulz) updates
   *  and leaves the rest on AdamW — orthogonalizing a LoKR w1 of [4,5] is
   *  vacuous, so the hybrid is the design, not a compromise. Muon also carries
   *  ONE momentum buffer where AdamW carries two (~870 MB less at LoKR
   *  dim512). NOTE: dit-vram.h still charges for both, so the auto-fit is
   *  conservative rather than wrong. */
  optimizer?: 'adamw' | 'muon' | 'prodigy'; // default 'prodigy' for both LM and DiT (Rob, 2026-09-03)
  /** Multiplies the shared LR schedule, for MUON PARAMETERS ONLY. Muon's update
   *  is normalized by construction, so its LR does not mean AdamW's: measured
   *  parity with AdamW around 20 on a LoKR dim512 run (5 undershoots, 50
   *  overshoots). Inert unless optimizer === 'muon'. */
  muonLrScale?: number; // default 1.0
  muonMomentum?: number; // default 0.95
  muonNsSteps?: number; // default 5, Newton-Schulz iterations
  /** Short-side floor for Muon eligibility; below it a parameter falls to
   *  AdamW. 16 keeps LoKR w1 ([4,5] at factor 6) on AdamW. */
  muonMinDim?: number; // default 16
  /** Crops per micro-batch, from that many DIFFERENT songs (design §2.2 /
   *  C5). Effective samples/optimizer-step is batch x gradAccum.
   *  Default 1 = OFF (2026-07-29, measured): batching is ~2.5x SLOWER at full
   *  depth on a 32 GB card and ~2.4x faster on shallow/partial-depth runs, so
   *  raising it is a deliberate choice for the latter. */
  batch?: number; // default 1, range [1,16]
  /** Gradient-checkpointing segments (design §2.2 / C3). 0 = off (today's
   *  monolithic graph); 1 = auto (engine picks segment count from free
   *  VRAM); 2-32 = that many segments, fixed. */
  ckptSegments?: number; // default 1 (auto); 0 = off; 2-32 fixed
  stages?: TrainDitStage[]; // default ['train','export']
  overwrite?: boolean; // default false
  stopEngine?: boolean; // default TRUE
  /** Attention backend (2026-09-01, docs/plans/2026-09-01-flash-attn-backward.md).
   *  Default 'exact' keeps today's byte-identical dit_attn_f32 graph. 'flash'
   *  routes through the fused ggml_flash_attn_train/_back kernels instead —
   *  experimental, and it is what makes full-song (much longer) training crops
   *  affordable, at some per-step speed cost. */
  // 'flash-f32' is the API-only strict-f32 variant of 'flash' (the fused ops
  // pinned to the scalar kernels instead of the TF32 tensor-core ones). The
  // Training Studio checkbox is two-state and never produces it.
  attnBackend?: 'exact' | 'flash' | 'flash-f32'; // default 'exact'
  /** --crop-jitter (2026-09-03, experimental): per-draw crop length uniform over
   *  [cropMin, crop], so a long crop cap still trains quiet intros/breakdowns. */
  cropJitter?: boolean; // default false
}

/** Structurally identical to TrainLmEpoch so LossSparkline is reused unedited. */
export interface TrainDitEpoch {
  epoch: number;
  loss: number;
  lr: number;
  gradNorm: number;
  ms: number;
}

export interface TrainDitStatus {
  variantKey: string; // '' when the dataset has no preprocessed variant
  tensorsDir: string; // absolute, '' if none
  ditModel: string; // the variant's base, from preprocess_meta.json
  sampleCount: number; // usable cached songs in the variant
  channelStats: boolean; // channel_stats.json present
  adapterName: string;
  adapterDir: string; // absolute; the newest trained run, else the artist dir
  adapterExists: boolean; // adapter_model.safetensors OR lokr_weights.safetensors present
  adapterBytes: number;
  /** From dit_train_log.json's config.adapter_type; '' when the log is
   *  missing/unreadable (adapter trained elsewhere, or not trained yet). */
  adapterType: string;
  trainedAt: string; // ISO, '' if unknown
  finalLoss: number; // -1 if unknown
  bestLoss: number; // -1 if unknown
  epochsRun: number; // 0 if unknown
  targetLoss: number; // -1 if unknown
  stoppedOnTarget: boolean;
  crop: number; // 0 if unknown
  layers: number; // 0 if unknown
  partialDepth: boolean;
  epochs: TrainDitEpoch[]; // [] if unknown
  milestones: Array<{ loss: number; epoch: number; path: string }>;
}

interface TrainDitCapabilities {
  available: boolean; // ace-train binary found
  adapterTypes: DitAdapterType[]; // ['lora','lokr']
  adaptersRoot: string; // <adapters>
  /** Advisory floor for the UI banner, MB — NOT a gate. Was 16384 while the
   *  engine hard-refused any card under 16 GB (D9); that refusal was retired
   *  2026-09-02 in favour of a per-run floor the engine solves once the base is
   *  loaded, which moves with the mirror precision, `--attn`, `--ckpt`, depth
   *  and adapter size. Nothing in the UI may refuse a run on this number. */
  minVramMb: number;
}

// ── Capabilities ─────────────────────────────────────────────────────────
export interface TrainingCapabilities {
  engine: {
    up: boolean;
    ready: boolean; // from /api/health engine.ready
    understandSupported: boolean; // lm && dit && vae registries all non-empty
    missingModels: string[]; // e.g. ['lm'] — which registries are empty
    queueDepth: number; // ace-server GET /jobs length
    lmModels: string[]; // LM registry names, for the understand model picker
    defaultLmModel: string; // server's pick (biggest LM, fast quant) when none is sent
  };
  essentia: { available: boolean; binPath: string };
  genius: { configured: boolean };
  /**
   * Local audio captioning via MOSS-Music-8B. Not a credential check — it is
   * "binary built + weights on disk", and `missing` names which one is absent
   * so the panel can say "download the GGUF" rather than "rebuild the engine".
   */
  moss: { available: boolean; missing: string };
  /** Music Flamingo: second local audio model (captions + local lyric transcription). */
  flamingo?: { available: boolean; missing: string };
  llm: {
    configured: boolean;
    defaultProvider: string;
    providers: Array<{
      id: string;
      name: string;
      available: boolean;
      models: string[];
      defaultModel: string;
      local: boolean;
    }>;
  };
  preprocess: {
    available: boolean; // ace-train binary found on disk
    binPath: string; // '' when not found
    ditModels: string[]; // from the cached /props snapshot
    vaeModels: string[];
    textEncoders: string[];
    defaultDit: string; // first /bf16/i match, else ''
    defaultVae: string;
    defaultTextEnc: string;
    modelsCachedAt: number; // epoch ms of the snapshot; 0 = never probed
    engineSuspended: boolean; // true while a preprocess job owns the GPU
  };
  trainLm: TrainLmCapabilities;
  trainDit: TrainDitCapabilities;
}
