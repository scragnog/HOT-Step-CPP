import type { Yue2AitkPrepareRequest, Yue2JointTrainRequest } from '@/services/trainingApi';
import { readStored, writeStored } from '@/components/training-studio/lib/trainingPresetStore';
import { readStringOrNull } from '@/utils/storage/storageJson';
import { DEFAULT_FORM } from './yue2AitkModel';
import {
  LADDER_PREVIEW,
  PRESET_EXCLUDED_KEYS,
  PRESETS,
  TUNED_KEYS,
  presetValues,
  usesDefaultInterval,
} from './yue2AitkPresets';

const flagSet = (key: string) => readStringOrNull(key) != null;

export const FORM_KEY = 'hs-yue2-aitk-form:';
export const PREP_KEY = 'hs-yue2-aitk-prepare:';
export const JOB_KEY = 'hs-yue2-aitk-job:';

// These dataset-scoped keys are local editing drafts; the accepted operation
// carries its own captured form and source revisions.
/** How many metric points a job's chart cache keeps. */
export const METRIC_CAP = 2000;

export type PrepareForm = Yue2AitkPrepareRequest;

/** A form saved before a field existed is missing that key, so loading merges
 *  the stored values over the defaults: the user's saved values win, new
 *  fields fill in with their defaults. The persistence effect writes the
 *  merged form back, so this self-heals on the first load after an upgrade. */
export function readStoredForm(datasetId: string): Yue2JointTrainRequest {
  const stored = readStored<Partial<Yue2JointTrainRequest>>(`${FORM_KEY}${datasetId}`, {});
  // CUDA0 was the stored default before Vulkan training (2026-09-28); on a
  // Vulkan build it would name a device that does not exist.
  if (stored.device === 'CUDA0') stored.device = '';
  const migration = `${FORM_KEY}${datasetId}:defaults-64`;
  if (!flagSet(migration)) {
    // Move values that match the former defaults; retain deliberate custom values.
    if (stored.steps === 3000) stored.steps = 400;
    if (stored.saveEvery === 250) stored.saveEvery = 50;
    if (stored.rank === 32) stored.rank = 64;
    if (stored.alpha === 32) stored.alpha = 64;
    writeStored(migration, 1);
  }
  // Recipe A (2026-09-20): values still sitting on the old defaults move to
  // the new ones; anything the user changed on purpose stays.
  const recipeA = `${FORM_KEY}${datasetId}:defaults-recipe-a`;
  if (!flagSet(recipeA)) {
    if (stored.rank === 64) stored.rank = 32;
    if (stored.alpha === 64) stored.alpha = 32;
    if (stored.steps === 400) stored.steps = 500;
    if (stored.optimizer === 'prodigy') stored.optimizer = 'adamw';
    if (stored.stopMode === undefined || stored.stopMode === 'steps') {
      stored.stopMode = 'kl';
      stored.targetKl = 1.4;
    }
    if (stored.lr === undefined) stored.lr = 1e-4;
    if (stored.plannerLrScale === undefined) stored.plannerLrScale = 0.6;
    if (stored.preview?.enabled) stored.preview = { ...stored.preview, enabled: false };
    writeStored(recipeA, 1);
  }
  // NAR budget (2026-09-21): forms still sitting on Recipe A's values move to
  // the new defaults; anything the user set deliberately stays put.
  const narBudget = `${FORM_KEY}${datasetId}:defaults-nar-budget`;
  if (!flagSet(narBudget)) {
    if (stored.rank === 32) stored.rank = 64;
    if (stored.alpha === 32) stored.alpha = 64;
    if (stored.steps === 500) stored.steps = 750;
    if (stored.lr === 1e-4) stored.lr = 2e-4;
    if (stored.plannerLrScale === 0.6) stored.plannerLrScale = 0.3;
    writeStored(narBudget, 1);
  }
  // Prodigy default (2026-09-21): Recipe A had moved everyone to adamw, so a
  // stored adamw is the old default, not a choice, and moves with it.
  const prodigy = `${FORM_KEY}${datasetId}:defaults-prodigy`;
  if (!flagSet(prodigy)) {
    if (stored.optimizer === 'adamw') stored.optimizer = 'prodigy';
    writeStored(prodigy, 1);
  }
  // LoKr default (2026-09-22): a form that never chose an adapter type was on
  // the LoRA default, so it moves; its alpha moves only if it was still the
  // LoRA default 64. A form that picked LoRA or LoKr deliberately stays.
  const lokrDefault = `${FORM_KEY}${datasetId}:defaults-lokr-64-4-256`;
  if (!flagSet(lokrDefault)) {
    if (stored.adapterType === undefined) {
      stored.adapterType = 'lokr';
      stored.lokrDim = 64;
      stored.lokrFactor = 4;
      if (stored.alpha === undefined || stored.alpha === 64) stored.alpha = 256;
    }
    writeStored(lokrDefault, 1);
  }
  // LoKr stop recipe (2026-09-22): a LoKr form still on LoRA's KL 1.4 moves to
  // the LoKr pair; a deliberately edited target stays.
  const lokrStop = `${FORM_KEY}${datasetId}:defaults-lokr-stop`;
  if (!flagSet(lokrStop)) {
    if (stored.adapterType === 'lokr') {
      if (stored.targetKl === undefined || stored.targetKl === 1.4) stored.targetKl = 1.0;
      if (stored.narLrScale === undefined) stored.narLrScale = 1;
    }
    writeStored(lokrStop, 1);
  }
  // LoKr recipe 2 (2026-09-22): planner 0.3 -> 0.6, decoder 0.5 -> 1.0, for
  // LoKr forms still on the first recipe's values.
  const lokrRecipe2 = `${FORM_KEY}${datasetId}:defaults-lokr-recipe-2`;
  if (!flagSet(lokrRecipe2)) {
    if (stored.adapterType === 'lokr') {
      if (stored.plannerLrScale === undefined || stored.plannerLrScale === 0.3) stored.plannerLrScale = 0.6;
      if (stored.narLrScale === undefined || stored.narLrScale === 0.5) stored.narLrScale = 1;
    }
    writeStored(lokrRecipe2, 1);
  }
  // LoKr recipe 3 (2026-09-22): target KL 0.9 -> 1.0.
  const lokrRecipe3 = `${FORM_KEY}${datasetId}:defaults-lokr-recipe-3`;
  if (!flagSet(lokrRecipe3)) {
    if (stored.adapterType === 'lokr' && stored.targetKl === 0.9) stored.targetKl = 1.0;
    writeStored(lokrRecipe3, 1);
  }
  // Preview 90 s (2026-09-22): a form still on the old 40 s default moves.
  const preview90 = `${FORM_KEY}${datasetId}:defaults-preview-90`;
  if (!flagSet(preview90)) {
    if (stored.preview && stored.preview.seconds === 40)
      stored.preview = { ...stored.preview, seconds: 90, previewMaxFrames: 2250 };
    writeStored(preview90, 1);
  }
  // 2026-09-23 defaults: save every 25, cautious on, LoKr KL 1.1. Values still
  // on the previous defaults move; deliberate ones stay.
  const d0923 = `${FORM_KEY}${datasetId}:defaults-2026-09-23`;
  if (!flagSet(d0923)) {
    if (stored.saveEvery === 50) stored.saveEvery = 25;
    if (
      stored.optimizer !== 'adamw' &&
      (stored.cautious === undefined || stored.cautious === false)
    )
      stored.cautious = true;
    writeStored(d0923, 1);
  }
  // Planner freeze + caption dropout (2026-09-23): fields a form never set
  // take the new defaults; deliberate values stay.
  const freeze = `${FORM_KEY}${datasetId}:defaults-planner-freeze`;
  if (!flagSet(freeze)) {
    if (stored.narExtraSteps === undefined) stored.narExtraSteps = DEFAULT_FORM.narExtraSteps;
    if (stored.captionDropout === undefined) stored.captionDropout = DEFAULT_FORM.captionDropout;
    writeStored(freeze, 1);
  }
  // Presets (2026-09-24): stored forms move to Balanced once.
  // 2026-09-24: presets end at the KL; the decoder trains on during refinement.
  const klEnd = `${FORM_KEY}${datasetId}:defaults-kl-end`;
  if (!flagSet(klEnd)) {
    if (stored.stopMode === 'kl' && stored.narExtraSteps === stored.steps) stored.narExtraSteps = 0;
    writeStored(klEnd, 1);
  }
  const presets = `${FORM_KEY}${datasetId}:defaults-presets`;
  if (!flagSet(presets)) {
    Object.assign(stored, presetValues(PRESETS[2]));
    writeStored(presets, 1);
  }
  const autoRefine = `${FORM_KEY}${datasetId}:defaults-auto-refine`;
  if (!flagSet(autoRefine)) {
    if (stored.autoRefine === undefined) stored.autoRefine = DEFAULT_FORM.autoRefine;
    writeStored(autoRefine, 1);
  }
  const recon = `${FORM_KEY}${datasetId}:defaults-recon-stop`;
  if (!flagSet(recon)) {
    if (stored.reconStop === undefined) {
      stored.reconStop = DEFAULT_FORM.reconStop;
      stored.reconStopWindow = DEFAULT_FORM.reconStopWindow;
    }
    // The old two-point knee shipped with 3; the fitted knee needs 10 points.
    if (stored.reconStopWindow === 3) stored.reconStopWindow = DEFAULT_FORM.reconStopWindow;
    writeStored(recon, 1);
  }
  const spike = `${FORM_KEY}${datasetId}:defaults-spike-guard`;
  if (!flagSet(spike)) {
    if (stored.spikeFactor === undefined) {
      stored.spikeFactor = DEFAULT_FORM.spikeFactor;
      stored.spikeStop = DEFAULT_FORM.spikeStop;
      stored.spikeStopWindow = DEFAULT_FORM.spikeStopWindow;
    }
    writeStored(spike, 1);
  }
  // 2026-09-25 defaults: wsd schedule, AR KL target 1.0. A form that never
  // touched the schedule, or is still sitting on the old KL 1.2, moves;
  // anything set deliberately stays.
  const d0925 = `${FORM_KEY}${datasetId}:defaults-2026-09-25`;
  if (!flagSet(d0925)) {
    if (stored.lrSchedule === undefined) stored.lrSchedule = 'wsd';
    if (stored.targetKl === 1.2) stored.targetKl = 1.0;
    writeStored(d0925, 1);
  }
  // 2026-09-25 (Rob): checkpoint previews are the Refine tab's job; a primary
  // run renders none by default. Turned off once; tick it again to keep it.
  const previewOff = `${FORM_KEY}${datasetId}:defaults-2026-09-25-preview-off`;
  if (!flagSet(previewOff)) {
    if (stored.preview?.enabled) stored.preview = { ...stored.preview, enabled: false };
    writeStored(previewOff, 1);
  }
  // 2026-09-27 (Rob): the base-matched recipe replaces the tuned one. Every
  // stored form moves to it once, on the Balanced preset; the tuned-only
  // knobs are cleared (the server forces them anyway).
  const baseMatched = `${FORM_KEY}${datasetId}:defaults-base-matched-2026-09-27`;
  if (!flagSet(baseMatched)) {
    for (const key of TUNED_KEYS) delete (stored as Record<string, unknown>)[key];
    stored.method = 'base-matched';
    stored.stopMode = 'steps';
    stored.optimizer = 'adamw-lm';
    stored.cautious = false;
    stored.autoRefine = false;
    stored.cursorWeight = 0;
    Object.assign(stored, presetValues(PRESETS[2]));
    writeStored(baseMatched, 1);
  }
  // 2026-09-27 (Rob): the run's own ladder is previewed and scored on this
  // page, so previews are on and the engine stays up. Turned on once.
  const ladderPreviews = `${FORM_KEY}${datasetId}:defaults-ladder-previews-2026-09-27`;
  if (!flagSet(ladderPreviews)) {
    stored.preview = {
      ...LADDER_PREVIEW,
      ...(stored.preview?.caption ? { caption: stored.preview.caption } : {}),
      ...(stored.preview?.lyrics ? { lyrics: stored.preview.lyrics } : {}),
    };
    stored.stopEngine = false;
    writeStored(ladderPreviews, 1);
  }
  // 2026-09-28 reset: the chain above runs on every new dataset's empty form
  // too, and Recipe A (lr undefined -> 1e-4) plus NAR budget (1e-4 -> 2e-4)
  // left a tuned-era 2e-4 that the base-matched step never cleared, so runs
  // trained at twice the recipe's rate. Every stored form goes back to the
  // recipe defaults once; only the per-run paths survive.
  const resetAll = `${FORM_KEY}${datasetId}:defaults-reset-2026-09-28`;
  if (!flagSet(resetAll)) {
    for (const key of Object.keys(stored) as (keyof Yue2JointTrainRequest)[]) {
      if (!PRESET_EXCLUDED_KEYS.has(key)) delete stored[key];
    }
    writeStored(`${FORM_KEY}${datasetId}`, stored);
    writeStored(resetAll, 1);
  }
  // 2026-10-15: one take per rung by default (was two since 2026-09-30); the
  // count is now a field in the previews section.
  const oneTake = `${FORM_KEY}${datasetId}:defaults-ladder-one-take-2026-10-15`;
  if (!flagSet(oneTake)) {
    stored.preview = { ...LADDER_PREVIEW, ...stored.preview, takes: 1 };
    writeStored(`${FORM_KEY}${datasetId}`, stored);
    writeStored(oneTake, 1);
  }
  // Legacy is the one preset that runs the tuned recipe; anything else is base-matched.
  return {
    ...DEFAULT_FORM,
    ...stored,
    saveEveryIsDefault: usesDefaultInterval(stored),
    preview: { ...LADDER_PREVIEW, ...stored.preview },
    method:
      stored.method === 'tuned' || stored.method === 'fixed-recipe'
        ? stored.method
        : 'base-matched',
  };
}
