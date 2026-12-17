// yue2-ar-types.ts — YuE2 AR (composer) status, defaults, run records and the
// codec/tokenize/sheet helper payloads.
import type { Yue2TokenizerId } from '../../../../server/src/contracts/preferences';
import type { Yue2BaseInfo, Yue2CacheSummary, Yue2OptimOptions } from './yue2-types';

// ─── YuE2 AR LoRA training (the composer half) ────────────────────────────
//
// THREE CACHE STAGES, ONE MANIFEST. The NAR types above cover stage 1 only,
// because the NAR half needs nothing else. The AR half needs `yue2-tokenize`
// (codes) and `yue2-align` (cursor spans) as well, and all three stages write
// into the SAME yue2_preprocess.json — so there is one manifest path throughout
// and how far a cache has got is read off its fields, not tracked anywhere
// else. A cache built before these stages existed is a stage-1 cache.
//
// As with the NAR half, every default and every threshold below arrives from
// the server; nothing here carries its own copy of the recipe.

export type Yue2ArTarget = 'attn' | 'attn_mlp';
/** How the artist style string is built from trigger + caption. GENERATION MUST
 *  COMPOSE THE SAME STRING, which is why it is stamped into the adapter. */
export type Yue2StyleTemplate = 'upstream' | 'bare';
export type Yue2ArAttn = 'exact' | 'flash' | 'flash-f32';
export type Yue2ArLrScheduler = 'cosine' | 'constant';

/** What the manifest says about the tokenize stage. */
interface Yue2CodecIdsStatus {
  present: boolean;
  /** Basename of the tokenizer that produced them — the one thing that
   *  identifies a partially re-tokenized cache. */
  tokenizer: string;
  createdAt: string;
  sources: number;
  /** The AR trainer reads SOURCES; a source without codes is not trainable,
   *  however many of its clips have slices. */
  sourcesWithCodes: number;
  clips: number;
  clipsWithCodes: number;
}

/** What the manifest says about the align stage. No `present` flag to mirror:
 *  the aligner stamps a path per source, so the count is the state. */
interface Yue2CursorWordsStatus {
  model: string;
  createdAt: string;
  sources: number;
  sourcesWithCursor: number;
}

interface Yue2TokenizeDefaults {
  decode: 'auto' | 'ffmpeg';
  only: string;
  limit: number;
  force: boolean;
}

/** What the manifest says about the lead-sheet stage. A source with
 *  `abc_error` is real coverage (a soft failure the reference itself produces
 *  on ~4% of real tracks), not a gap — so it is its own count, not folded
 *  into `sourcesWithAbc`. */
interface Yue2AbcStatus {
  present: boolean;
  /** This TOOL's identity ("ace-train yue2-sheet <version>"), distinct from
   *  each source's own model+precision+backend tag. */
  producer: string;
  createdAt: string;
  sources: number;
  sourcesWithAbc: number;
  sourcesWithError: number;
  /** Sources where engine/src/yue2/sheetsage-repair.h's repair pass actually
   *  changed something en route to the final abc/abc_error, whichever it
   *  ended up being. */
  sourcesWithRepair: number;
}

interface Yue2SheetDefaults {
  only: string;
  force: boolean;
  /** `--fast`: skip the exact-load precision fix. Off is the recommended
   *  setting for this offline cache stage. */
  fast: boolean;
}

/** GET /datasets/:id/yue2-sheet — one row of the Lead-sheet preview picker.
 *  `sampleId` is the same id `sampleAudioUrl` expects: this source's original
 *  audio is the existing sample-audio route, not a second endpoint. */
export interface Yue2SheetSourceStatus {
  name: string;
  /** Carries a rendered lead sheet — the picker enables these. */
  ok: boolean;
  /** Non-empty `abc_error` — a soft failure; listed with the text, disabled. */
  error: string;
  /** Non-empty `abc_repaired` — the picker marks these with an amber note,
   *  whether the source ended up `ok` or still `error`. */
  repaired: string;
  sampleId: string;
}

/** GET /datasets/:id/yue2-sheet/:name — one source's full lead-sheet row. */
export interface Yue2SheetSourceDetail {
  name: string;
  abc: string;
  abc_error: string;
  /** engine/src/yue2/sheetsage-repair.h's own short description of what it
   *  dropped en route to `abc`/`abc_error` above; "" when no repair fired. */
  abc_repaired: string;
  abc_windows: number;
  abc_producer: string;
  sampleId: string;
}

interface Yue2AlignDefaults {
  only: string;
  limit: number;
  /** Pin the backend to CPU. The engine sets GGML_BACKEND before any context
   *  exists, so this cannot change mid-run. */
  cpu: boolean;
}

/** The settled AR recipe, proven by ear, shipped rather than duplicated
 *  client-side. NOT the NAR recipe — none of those numbers apply here. */
interface Yue2ArDefaults extends Yue2OptimOptions {
  lmType: string;
  rank: number;
  alpha: number;
  target: Yue2ArTarget;
  styleTemplate: Yue2StyleTemplate;
  lr: number;
  lrScheduler: Yue2ArLrScheduler;
  /** The cosine HORIZON, deliberately longer than the run: a 400-step run is
   *  the head of a 3000-step curve, not a complete decay. Moving `steps`
   *  without moving this changes where on the curve the run stops. */
  schedSteps: number;
  warmup: number;
  steps: number;
  gradAccum: number;
  maxGradNorm: number;
  weightDecay: number;
  adamBeta1: number;
  adamBeta2: number;
  /** One draw per micro-step: artist song or minted regulariser song. */
  artistFrac: number;
  captionDropout: number;
  /** Needs `cursor_words`, i.e. the align stage. 0 turns the term off. */
  cursorWeight: number;
  /** Chance a source WITH a manifest `abc` (the lead-sheet stage) trains
   *  cot=off instead of cot=full this draw (cot=full w.p. 1 - abcDropout). A
   *  source with `abc_error` or neither field always trains cot=off, never
   *  entering this draw. */
  abcDropout: number;
  seed: number;
  /** Whole songs, no crops. Also what the per-layer [H,S] buffers are sized
   *  by, which makes it the VRAM lever. */
  maxLen: number;
  attn: Yue2ArAttn;
  chunk: number;
  saveEvery: number;
  ckptFrom: number;
  evalEvery: number;
  logEvery: number;
  /** Which rung to preselect. A default, not a verdict: upstream's instruction
   *  is to pick the checkpoint by ear. */
  ckptPickStep: number;
  sidecars: boolean;
}

/** GET /api/training/datasets/:id/yue2-ar */
export interface Yue2ArStatus {
  manifestPath: string;
  latentsDir: string;
  stages: {
    preprocess: {
      done: boolean;
      cache: Yue2CacheSummary | null;
      missing: string[];
      /** What the cache was built with: 'ace', 'txt', 'default' or 'none'. */
      captionMode: string;
      /** False when the cache carries no captions and no lyrics, which is the
       *  right build for a NAR-only run and useless for the AR half — the AR
       *  prefix IS the caption, and the aligner reads the manifest's lyrics. */
      captionModeOk: boolean;
      /** True for a cache cut without the YuE2 caption mode while .yue2.txt
       *  planner captions exist beside the audio: it trains on the ACE
       *  captions. The chains re-cut it. */
      captionsStale?: boolean;
    };
    tokenize: {
      /** The engine's own flag says the stage RAN; `sourcesWithCodes` says how
       *  much of the corpus it covers. A partial run is legal, so neither is
       *  folded into the other. */
      done: boolean;
      status: Yue2CodecIdsStatus | null;
      missing: string[];
      tokenizerFile: string;
      /** The chosen tokenizer and every choice with whether it is installed
       *  (absent from a server older than the choice). */
      tokenizer?: Yue2TokenizerId;
      tokenizers?: Array<{
        id: Yue2TokenizerId;
        label: string;
        installed: boolean;
        registryId: string;
      }>;
      defaults: Yue2TokenizeDefaults;
    };
    align: {
      done: boolean;
      status: Yue2CursorWordsStatus | null;
      missing: string[];
      alignerFile: string;
      /** Separation happens elsewhere, so the stems are an INPUT this stage
       *  does not produce — and the engine skips by name, so with no stems it
       *  aligns nothing and still reports success. */
      stemsDir: string;
      stemsReady: number;
      /** How many sources the latent cache names, i.e. how many stems a
       *  complete separation would leave. The aligner skips a source whose stem
       *  is missing without saying so, so the card needs the shortfall and not
       *  just a boolean. */
      stemsNeeded: number;
      defaults: Yue2AlignDefaults;
    };
    sheet: {
      /** Requires EVERY source to carry abc OR abc_error, not just "some do"
       *  — a source with neither is untouched and silently trains cot=off
       *  forever, the same state as before this stage existed. */
      done: boolean;
      status: Yue2AbcStatus | null;
      missing: string[];
      sheetModelFile: string;
      defaults: Yue2SheetDefaults;
    };
    train: { missing: string[] };
  };
  /** Absent is a legitimate state that needs `allowNoMinted`, not an error —
   *  but it is a bad trade, so the file names are here to be named. */
  minted: { present: boolean; manifestPath: string; dir: string; files: string[] };
  bases: Yue2BaseInfo[];
  defaults: Yue2ArDefaults;
  /** Above this the server refuses without `allowOvertrain`. */
  overtrainSteps: number;
  adapterRoot: string;
  ffmpeg: boolean;
  trigger: string;
  license: string;
}
