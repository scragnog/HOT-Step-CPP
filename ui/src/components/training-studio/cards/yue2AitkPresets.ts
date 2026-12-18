import {
  YUE2_JOINT_BASE_MATCHED_DEFAULTS,
  YUE2_JOINT_BASE_MATCHED_VALUES,
  YUE2_JOINT_LADDER_PREVIEW,
  YUE2_JOINT_LEGACY_VALUES,
  YUE2_JOINT_PRESETS,
  YUE2_JOINT_TUNED_KEYS,
} from '../../../../../server/src/contracts/trainingRecipes';
import type { Yue2JointPreviewOptions, Yue2JointTrainRequest } from '@/services/trainingApi';

/** A named snapshot of the training settings. Per-run and per-machine values
 *  (dataset/checkpoint/output paths, resume record) are deliberately not part
 *  of a preset: a preset answers "how do I train", never "against which run". */
export const PRESET_EXCLUDED_KEYS: ReadonlySet<keyof Yue2JointTrainRequest> = new Set([
  'trainingMethod',
  'autoPrepare',
  'preparation',
  'checkpoint',
  'dataset',
  'output',
  'resume',
  'alignmentEnabled',
  'gpuUuid',
]);

export function snapshotPresetSettings(
  form: Yue2JointTrainRequest,
  lyricTiming: boolean,
): Partial<Yue2JointTrainRequest> {
  const settings: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(form)) {
    if (PRESET_EXCLUDED_KEYS.has(key as keyof Yue2JointTrainRequest) || value === undefined)
      continue;
    if (key === 'preview' && form.preview) {
      const { previewSampleId: _track, ...preview } = form.preview;
      settings[key] = preview;
    } else settings[key] = value;
  }
  settings.lyricTiming = lyricTiming;
  return settings as Partial<Yue2JointTrainRequest>;
}

// 2026-09-27: every checkpoint of a run is a rung of its ladder, rendered in
// parallel with training (everySteps 0 = no pauses): 300 s draft takes
// (12 decoder steps), the same settings the Refine tab's ladders used.
// 2026-09-30: two takes, one on the fixed seed and one on a fresh random seed.
export const LADDER_PREVIEW: Yue2JointPreviewOptions =
  YUE2_JOINT_LADDER_PREVIEW as Yue2JointPreviewOptions;
export function defaultPreview(_everySteps: number): Yue2JointPreviewOptions {
  return { ...LADDER_PREVIEW };
}
// Tuned-recipe knobs the server forces under base-matched; cleared from
// stored forms so a saved value from before 2026-09-27 cannot linger.
export const TUNED_KEYS = YUE2_JOINT_TUNED_KEYS;
// Presets (2026-09-27 ear test on a full album). All three are the
// base-matched recipe (the server applies its fixed parts); they differ in
// updates, songs per update, decoder crop and checkpoint spacing; all three
// train a dim-128 LoKr (2026-09-29, Rob, after an overnight batch at these
// settings). All three train the decoder on 60 s crops: a blind test scored
// crops level with whole songs at about 40% less time, and Rob hears no gain
// from whole songs. Fast 100 x 4, Balanced 200 x 4, Thorough 300 x 8; each
// saves ten rungs. minutes = the measured 17 s a cropped 4-song update on a
// 5090 (x2 for 8 songs) x updates, for the relative-time label.
// Legacy (2026-09-29, Rob): the tuned recipe the card shipped before
// base-matched (v1.3.4's defaults), for anyone who wants its speed back.
// One deliberate gap: lyric timing stays off (it needs stems + alignment
// first).
// It stops at the planner's KL target, so steps is a cap; minutes assumes
// the ~250 updates of 1 song a Prodigy run took to KL 1.2. Target 1.0
// since 2026-10-06: past ~1 the planner lost the lead sheet's tempo late in a take.
const LEGACY_VALUES: Partial<Yue2JointTrainRequest> =
  YUE2_JOINT_LEGACY_VALUES as Partial<Yue2JointTrainRequest>;
// Leaving Legacy: the tuned-only knobs go (the server forces them anyway)
// and the optimizer returns to the base-matched presets' pick.
const BASE_MATCHED_VALUES: Partial<Yue2JointTrainRequest> =
  YUE2_JOINT_BASE_MATCHED_VALUES as Partial<Yue2JointTrainRequest>;
export const PRESETS = YUE2_JOINT_PRESETS;
// Older drafts and named presets did not record edits to the checkpoint field.
export const usesDefaultInterval = (form: Partial<Yue2JointTrainRequest>) =>
  form.saveEveryIsDefault ??
  (form.saveEvery === undefined || PRESETS.some((p) => p.saveEvery === form.saveEvery));
export const presetValues = (p: (typeof PRESETS)[number]): Partial<Yue2JointTrainRequest> => ({
  ...(p.key === 'legacy' ? LEGACY_VALUES : { ...BASE_MATCHED_VALUES, stopMode: 'steps' as const }),
  steps: p.steps,
  gradAccum: p.gradAccum,
  narCropFrames: p.narCropFrames,
  saveEvery: p.saveEvery,
  saveEveryIsDefault: true,
  lokrDim: p.lokrDim,
});
export const activePreset = (f: Yue2JointTrainRequest) =>
  f.method === 'fixed-recipe'
    ? undefined
    : PRESETS.find(
        (p) =>
          (f.method === 'tuned') === (p.key === 'legacy') &&
          (p.key !== 'legacy' || f.targetKl === LEGACY_VALUES.targetKl) &&
          f.steps === p.steps &&
          (f.gradAccum ?? 4) === p.gradAccum &&
          (f.narCropFrames ?? 0) === p.narCropFrames &&
          f.saveEvery === p.saveEvery &&
          (f.adapterType !== 'lokr' || f.lokrDim === p.lokrDim),
      )?.key;
/** Presets show their cost relative to Balanced rather than wall-clock times
 *  that only hold for one GPU and one dataset. */
export const presetTime = (p: { minutes: number }) =>
  `${Number((p.minutes / PRESETS[2].minutes).toFixed(1))}×`;
/** The table the server fills a blank base-matched request from, shown as each
 *  blank field's placeholder: the card and the run read one copy. */
export const BASE_MATCHED_DEFAULTS = YUE2_JOINT_BASE_MATCHED_DEFAULTS;
