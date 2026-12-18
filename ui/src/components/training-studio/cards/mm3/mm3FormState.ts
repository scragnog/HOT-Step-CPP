// mm3FormState.ts — the MM3 train card's form shape, the mapping from the
// server's status payload onto it, and the preset rules that sit on top.
//
// Split out of `Mm3TrainCard.tsx`, where the `base` builder was 160 lines of
// literals in the middle of the component. NOTHING below is a copy of a
// default: every value arrives in the `mm3` status payload from
// services/training/mm3Train.ts, which is the single place the validated recipe
// lives, so a server-side change reaches the form without an edit here. The
// `??` fallbacks only cover an older server that omits a field.
//
// Free of React and of the store on purpose: the card renders it, and a test
// can call it.

import type { Mm3Status } from '@/services/training/mm3-types';

export interface FormState {
  steps: number;
  stopMode: 'steps' | 'loss';
  targetLoss: number;
  targetLossMetric: 'train' | 'eval';
  targetLossEpochs: number;
  saveEvery: number;
  keepResumeState: boolean;
  updateLinkedPresets: boolean;
  longTracks: 'exclude' | 'crop';
  rank: number;
  alpha: number;
  lr: number;
  maxFrames: number;
  cropMode: 'random' | 'beginning' | 'structured';
  cropStartFrac: number;
  cropEndFrac: number;
  cropStartTiles: number;
  depthLossWeight: number;
  depthLossFrames: number;
  optimizer: 'muon' | 'adamw' | 'prodigy';
  muonLrScale: number;
  adapterType: 'lora' | 'lokr';
  lokrFactor: number;
  // ── Flag-contract parity fields (2026-09-05) ───────────────────────────
  attnBackend: 'exact' | 'flash';
  trainPrecision: 'full' | 'fast' | 'fastest';
  rslora: boolean;
  dora: boolean;
  hira: boolean;
  loha: boolean;
  pissa: boolean;
  hotPizza: boolean;
  hra: boolean;
  loraPlusRatio: number;
  /** Soft prompt (a token + a TRAINABLE prefix, both new to MM3). Distinct
   *  from prefixFrames below, which is the FROZEN real-audio history prefix —
   *  a different engine mechanism (train/mm3-lm-kvprefix.h vs lm-prefix.h). */
  artistTokenOn: boolean;
  artistToken: string;
  artistTokenK: number;
  artistTokenLr: number;
  prefixN: number;
  /** '' = auto-pick (server-side ladder — see mm3Preview.ts). */
  previewSongId: string;
  /** Checkpoint steps picked to render. null, or a pick that names a step the
   *  current steps and cadence no longer have, = the last two rungs. */
  previewRungs: number[] | null;
  gradAccum: number;
  seed: number;
  warmup: number;
  lyricsDropout: number;
  lrEndFrac: number;
  trigger: string;
  triggerPrepend: boolean;
  basePrecision: string;
  holdout: number;
  evalEvery: number;
  cropAnchor: 'song' | 'zero';
  prefixFrames: number;
  previewEverySteps: number;
  previewEveryMinutes: number;
  previewSeconds: number;
  previewSeed: number;
  previewCaption: string;
  previewLyrics: string;
  previewControl: boolean;
  previewBaseline: boolean;
  previewScaleMlp: number;
  regDatasetId: string;
  regEvery: number;
  regTopK: number;
}

/** Per-dataset form edits, so a reload keeps them (as YuE2's card does). */
export const FORM_KEY = 'hs-mm3-form:';
/** Named presets, MM3's own list; YuE2's live under their own key. */
export const PRESETS_KEY = 'hs-mm3-presets';
/** Per-run or per-dataset values a preset must not carry. */
export const PRESET_EXCLUDED: ReadonlySet<string> = new Set([
  'previewSongId',
  'previewRungs',
  'trigger',
  'regDatasetId',
]);
export const settingsOf = (f: FormState): Record<string, unknown> =>
  Object.fromEntries(Object.entries(f).filter(([k]) => !PRESET_EXCLUDED.has(k)));
export const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

/**
 * What the form shows with no edits: the server's current defaults, except
 * where a recommendation overrides one. Resolved fresh on every render, so
 * resetting a field means deleting it from `edits` rather than writing a value
 * down — a later server-side default change still reaches anyone who never
 * touched that field.
 */
export function mm3FormBase(status: Mm3Status, trigger: string | undefined): FormState {
  return {
    steps: status.defaults.steps ?? 800,
    stopMode: status.defaults.stopMode ?? 'steps',
    targetLoss: status.defaults.targetLoss ?? 1.0,
    targetLossMetric: status.defaults.targetLossMetric ?? 'train',
    targetLossEpochs: status.defaults.targetLossEpochs ?? 5,
    saveEvery: status.defaults.saveEvery ?? 100,
    keepResumeState: status.defaults.keepResumeState ?? false,
    updateLinkedPresets: status.defaults.updateLinkedPresets ?? true,
    longTracks: status.defaults.longTracks === 'crop' ? 'crop' : 'exclude',
    // Rank follows the recommendation for the same reason as the base: at the
    // default 256 nothing fits below ~24 GB, so a 16 GB card would open on a
    // red 'will not fit' form with the fix two fields away and unstated.
    rank: status.recommended?.rank ?? status.defaults.rank ?? 256,
    // Alpha keeps the recipe's alpha/rank ratio when the recommender lowers the
    // rank. A fixed alpha 128 over a recommended rank 16 trained every update
    // 8x too hard: the "tube" adapters of HOTSTEP-1033.
    alpha: Math.round(
      ((status.defaults.alpha ?? 256) * (status.recommended?.rank ?? status.defaults.rank ?? 256)) /
        (status.defaults.rank ?? 256),
    ),
    lr: status.defaults.lr ?? 8e-5,
    maxFrames: status.defaults.maxFrames ?? 1500,
    cropMode: (status.defaults.cropMode as 'random' | 'beginning' | 'structured') ?? 'structured',
    cropStartFrac: status.defaults.cropStartFrac ?? 0.55,
    cropEndFrac: status.defaults.cropEndFrac ?? 0.15,
    cropStartTiles: status.defaults.cropStartTiles ?? 3,
    depthLossWeight: status.defaults.depthLossWeight ?? 1.0,
    depthLossFrames: status.defaults.depthLossFrames ?? 128,
    optimizer: status.defaults.optimizer ?? 'prodigy',
    muonLrScale: status.defaults.muonLrScale ?? 64,
    adapterType: status.defaults.adapterType ?? 'lora',
    lokrFactor: status.defaults.lokrFactor ?? 6,
    // Flag-contract parity (2026-09-05). All off/exact/1 by default — none of
    // these has an MM3-specific measurement yet (see the hover text), and
    // --attn/--dora/--hira/--loha/--pissa/--hra/--prefix-n are landing in the
    // mm3-lm-train engine parser concurrently with this UI, not before it.
    attnBackend: status.defaults.attnBackend ?? 'exact',
    trainPrecision: status.defaults.trainPrecision ?? 'fastest',
    rslora: status.defaults.rslora ?? false,
    dora: status.defaults.dora ?? false,
    hira: status.defaults.hira ?? false,
    loha: status.defaults.loha ?? false,
    pissa: status.defaults.pissa ?? false,
    hotPizza: status.defaults.hotPizza ?? false,
    hra: status.defaults.hra ?? false,
    loraPlusRatio: status.defaults.loraPlusRatio ?? 1,
    artistTokenOn: !!status.defaults.artistToken,
    artistToken: status.defaults.artistToken ?? '',
    artistTokenK: status.defaults.artistTokenK ?? 32,
    artistTokenLr: status.defaults.artistTokenLr ?? 0.005,
    prefixN: status.defaults.prefixN ?? 0,
    previewSongId: '',
    previewRungs: null,
    gradAccum: status.defaults.gradAccum ?? 1,
    seed: status.defaults.seed ?? 42,
    warmup: status.defaults.warmup ?? 25,
    lyricsDropout: status.defaults.lyricsDropout ?? 0,
    lrEndFrac: status.defaults.lrEndFrac ?? 0.005,
    trigger: trigger ?? '',
    triggerPrepend: status.defaults.triggerPrepend !== false,
    // The configured default WINS over the VRAM recommender's pick. The
    // recommender walks bases by fidelity and falls through to a smaller one
    // whenever the best does not fit its budget, which silently downgraded
    // f16 to q8_0. It still sets `rank` and still raises overBudget, so the
    // user is warned rather than quietly given a different base.
    basePrecision: status.defaults.basePrecision || status.recommended?.base || 'f16',
    holdout: status.defaults.holdout ?? 0.15,
    evalEvery: status.defaults.evalEvery ?? 50,
    cropAnchor: (status.defaults.cropAnchor as 'song' | 'zero') ?? 'song',
    // OFF by default, because nothing trained with a prefix has been heard yet.
    prefixFrames: status.defaults.prefixFrames ?? 0,
    // Previews default OFF. They are the fastest way to learn whether a run is
    // worth finishing, but each one costs about a minute, so opting in is the
    // user's call rather than a surprise on the clock.
    // Cadence follows checkpoints (Rob, 2026-08-25): a preview per checkpoint,
    // no minutes clock. `||` on purpose — a server default of 0 ("off") falls
    // back to the checkpoint cadence rather than disabling previews.
    previewEverySteps: status.defaults.previewEverySteps || (status.defaults.saveEvery ?? 50),
    previewEveryMinutes: 0,
    previewSeconds: 40,
    previewSeed: 424242,
    previewCaption: '',
    previewLyrics: '',
    // Off by default (Rob, 2026-08-25): with a preview at every checkpoint the
    // control and baseline renders would double the pause cost for takes that
    // rarely get listened to. Both remain a checkbox away.
    previewControl: false,
    previewBaseline: false,
    previewScaleMlp: 1.0,
    // Prior preservation is off until a corpus is chosen: it needs a second
    // dataset the user has to nominate, and defaulting it on would silently
    // train a different objective than the form otherwise describes.
    regDatasetId: '',
    regEvery: status.defaults.regularisation?.every ?? 3,
    regTopK: status.defaults.regularisation?.topK ?? 64,
  };
}
