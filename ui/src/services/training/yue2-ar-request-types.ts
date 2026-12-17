// yue2-ar-request-types.ts — the AR half's stage requests: tokenize, align,
// sheet, stems and AR training.
import type { Yue2TokenizerId } from '../../../../server/src/contracts/preferences';
import type { TrainingJobKind } from './shared';
import type {
  Yue2ArAttn,
  Yue2ArLrScheduler,
  Yue2ArTarget,
  Yue2StyleTemplate,
} from './yue2-ar-types';
import type { Yue2AdapterMeta } from './yue2-run-types';
import type { Yue2OptimOptions } from './yue2-types';

/** POST /api/training/datasets/:id/yue2-tokenize */
export interface Yue2TokenizeRequest {
  /** Must match what preprocess used: codes and latents are only frame-aligned
   *  because both come from identically decoded samples. */
  decode?: 'auto' | 'ffmpeg';
  only?: string;
  limit?: number;
  /** Re-encode sources whose codes are already cached. Without it an already
   *  complete source is skipped, which is what makes a resumed run cheap. */
  force?: boolean;
  /** Which tokenizer makes the codes; the stored choice when absent. */
  tokenizer?: Yue2TokenizerId;
}

/** POST /api/training/datasets/:id/yue2-stems
 *
 *  Cache stage 2a: separate every source's vocals so the aligner has something
 *  to read. Its own stage rather than a step inside align because separation
 *  costs minutes a track and alignment costs seconds — a failed alignment
 *  should cost one retry, not a whole corpus of separations. */
export interface Yue2StemsRequest {
  /** SuperSep quality level, 0-3. 0 is the default and the fastest. */
  level?: number;
  /** Re-separate sources whose stem is already on disk. Without it an existing
   *  stem is kept, which is what makes a resumed run cheap. */
  force?: boolean;
}

export interface Yue2StemsResponse {
  jobId: string;
  kind: TrainingJobKind;
  stemsDir: string;
  /** Audio files found in the dataset's source folder. */
  sources: number;
  /** Stems already on disk, which a run without `force` will skip. */
  alreadyHave: number;
}

/** POST /api/training/datasets/:id/yue2-align */
export interface Yue2AlignRequest {
  /** Defaults to the dataset's own stems folder. An explicit path must exist:
   *  the engine's answer to a wrong one is to skip every source and exit 0. */
  stemsDir?: string;
  /** Also the re-run mechanism, since this stage has no `force`: name the
   *  source whose lyrics you edited. */
  only?: string;
  limit?: number;
  cpu?: boolean;
}

/** POST /api/training/datasets/:id/yue2-sheet — the seventh cache stage,
 *  "Lead sheets". Independent of tokenize/align: SheetSage2 reads a source's
 *  own audio, not its codes or cursor spans. */
export interface Yue2SheetRequest {
  only?: string;
  /** Re-transcribe sources that already carry abc/abc_error. Without it an
   *  already-done source is skipped, which is what makes a resumed run cheap
   *  — a single transcription can run minutes. */
  force?: boolean;
  fast?: boolean;
}

/** POST /api/training/datasets/:id/yue2-ar-train. No preset field: the NAR
 *  ladder belongs to the other model half and none of its numbers mean
 *  anything here. */
export interface Yue2ArTrainRequest extends Partial<Yue2OptimOptions> {
  lmType?: string;
  trigger?: string;
  allowNoTrigger?: boolean;
  styleTemplate?: Yue2StyleTemplate;
  /** Fallbacks for a source with no sidecar. */
  style?: string;
  lyrics?: string;
  sidecars?: boolean;
  target?: Yue2ArTarget;
  rank?: number;
  alpha?: number;
  lr?: number;
  lrScheduler?: Yue2ArLrScheduler;
  schedSteps?: number;
  warmup?: number;
  steps?: number;
  /** Required past `overtrainSteps`, where upstream says the model stops
   *  learning the style and starts memorising the songs. */
  allowOvertrain?: boolean;
  gradAccum?: number;
  maxGradNorm?: number;
  weightDecay?: number;
  artistFrac?: number;
  adamBeta1?: number;
  adamBeta2?: number;
  captionDropout?: number;
  attn?: Yue2ArAttn;
  maxLen?: number;
  chunk?: number;
  cursorWeight?: number;
  abcDropout?: number;
  seed?: number;
  ckptFrom?: number;
  saveEvery?: number;
  evalEvery?: number;
  logEvery?: number;
  /** Train artist-only, without the regulariser pack. The refusal it overrides
   *  is the one worth reading: the pack is the counterweight to a real defect
   *  in our semantic encoder, and it is what holds looping off. */
  allowNoMinted?: boolean;
}

interface Yue2ArAdapterMeta extends Yue2AdapterMeta {
  styleTemplate?: string;
  /** Written only when the run trained with dropout, and it is what says the
   *  adapter can be addressed by its trigger phrase alone. */
  captionDropout?: number;
  /** Mean frames per SONG, not per crop — the AR analogue of the NAR header's
   *  `clipFrames`, which is always undefined here. */
  songFrames?: number;
}

interface Yue2ArRunCheckpoint {
  step: number;
  name: string;
  path: string;
  bytes: number;
  final: boolean;
  loss?: number;
  meta?: Yue2ArAdapterMeta;
}

export interface Yue2ArRunSummary {
  runName: string;
  dir: string;
  datasetId?: string;
  datasetName?: string;
  startedAt?: number;
  updatedAt: number;
  launches: number;
  configuredSteps: number;
  lastStep: number;
  lastLoss?: number;
  outcome: 'completed' | 'halted' | 'failed' | 'unknown';
  failure?: string;
  checkpoints: Yue2ArRunCheckpoint[];
  best?: { step: number; loss: number };
  trigger?: string;
  rank?: number;
  alpha?: number;
  target?: string;
  /** Read off the newest checkpoint: an adapter copied out of its run still
   *  says how its prompt was built. */
  styleTemplate?: string;
  captionDropout?: number;
  /** Present only while `yue2_ar_ckpt.bin` is still on disk, which means the
   *  run stopped BEFORE its clean finish. `behindBy` is the gap the state
   *  cannot close — it is rewritten only at each checkpoint. */
  resume?: {
    step: number;
    savedAt: number;
    statePath: string;
    behindBy: number;
    exactWithinBuildOnly: true;
  };
  optionsSource: 'manifest' | 'checkpoint' | 'none';
  sizeBytes: number;
  running?: boolean;
}
