// flashRecipe.ts — the Flash LM train form as pure logic: its starting point
// (HOT-Approved), presets, "changed from defaults", validation and the
// request. No React, so trainingStudio's form rules are unit-tested.

import {
  FLASH_HOT_APPROVED, FLASH_LOKR_LIMIT, FLASH_RECIPE_DEFAULTS, FLASH_PRESET_IDS, FLASH_PRESET_PASSES, FLASH_PARALLEL_PREVIEW_MIN_VRAM_MB, flashHoldoutFor, flashPassesForSteps, flashSaveEveryFor, flashStepsForPasses,
  type FlashPassPreset, type FlashPresetId, type FlashPreviewOptions, type FlashRecipe, type FlashStatusResponse, type FlashTrainRequest,
} from '../../../../../server/src/contracts/flashTraining';

export type FlashNumericKey = Exclude<keyof FlashRecipe, 'targets' | 'rerank' | 'depth' | 'adapterType' | 'planScore' | 'stopOn' | 'scoreStop' | 'ditScoreStop' | 'ditSteps' | 'ditSaveEvery'>;

/** Every numeric flag `flash-lm-train` has. The server stays authoritative; these bounds only stop typos. */
export const FLASH_FIELDS: ReadonlyArray<{ key: FlashNumericKey; label: string; info: string; min: number; max: number; step: number }> = [
  { key: 'steps', label: 'Steps', min: 1, max: 100_000, step: 1,
    info: 'Optimizer steps. Each step trains a window of music or score tokens. Music passes count only the music steps. More steps take longer and can memorise the songs.' },
  { key: 'saveEvery', label: 'Save every', min: 1, max: 100_000, step: 1,
    info: 'Save an adapter (a rung) and a resume state every this many steps. Every rung gets a preview take when previews are on. Each resume state is about 375 MB at rank 32.' },
  { key: 'rank', label: 'Rank', min: 1, max: 256, step: 1,
    info: 'Adapter capacity. The recipe that passed uses rank 32. Higher ranks use more memory and file size.' },
  { key: 'lokrDim', label: 'LoKr dim', min: 1, max: FLASH_LOKR_LIMIT, step: 1,
    info: 'The size of the Kronecker-factored delta. A higher dim gives the adapter more capacity and can increase file size and memory use. Applies to both trainers.' },
  { key: 'lokrFactor', label: 'LoKr factor', min: -1, max: FLASH_LOKR_LIMIT, step: 1,
    info: 'Caps the smaller factor when splitting each weight. The default is 8. Use -1 for the most balanced split. Applies to both trainers.' },
  { key: 'alpha', label: 'Alpha', min: 0.001, max: 1024, step: 0.001,
    info: "Adapter scale is alpha divided by rank. The recipe that passed pairs alpha 32 with rank 32, a scale of 1." },
  { key: 'learningRate', label: 'Learning rate', min: 1e-8, max: 0.1, step: 0.000001,
    info: 'AdamW learning rate. Larger values learn faster and can make training unstable.' },
  { key: 'weightDecay', label: 'Weight decay', min: 0, max: 1, step: 0.0001,
    info: 'AdamW weight decay. 0 is off, as in the recipe that passed.' },
  { key: 'warmup', label: 'Warm-up', min: 0, max: 10_000, step: 1,
    info: 'Steps over which the learning rate rises linearly from zero.' },
  { key: 'window', label: 'Window', min: 64, max: 4096, step: 1,
    info: 'Tokens trained per step (25 tokens are one second of music). The rest of the song before the window is read forward-only as context.' },
  { key: 'seed', label: 'Training seed', min: 0, max: 0x7fffffff, step: 1,
    info: 'Seed for which songs and offsets each step draws, and the adapter start. Keep it fixed when comparing recipes.' },
  { key: 'holdout', label: 'Hold-out songs', min: 0, max: 100, step: 1,
    info: 'Songs kept out of training to read a held-out loss at every save, so you can see when the LM stops improving on music it has not memorised. The default holds out 1 on an album of 5 or more songs; 0 trains on every song. Each held-out song is one fewer to learn from, and on two real albums the held-out loss ranked rungs the opposite way to the ear, so listen as well.' },
  { key: 'historyDropout', label: 'History dropout', min: 0, max: 1 - Number.EPSILON / 2, step: 0.05,
    info: 'Hides part of the earlier music during training so the adapter memorises less and keeps more words. Set 0 to turn it off, or use a value below 1.' },
  { key: 'abcDropout', label: 'ABC dropout', min: 0, max: 1, step: 0.05,
    info: "Chance a song with an ABC score trains without it on a music step. A song with no score always trains without one. The default 0.5 trains with the score on half of those music steps. Only a dataset prepared with ABC sidecars has scores." },
  { key: 'scoreEvery', label: 'Score step every', min: 0, max: 1000, step: 1,
    info: "Every this many steps, train a song's ABC score instead of its music, so a score the model writes itself follows the album. The default is 5. Set it to 0 to turn score steps off." },
];

export type FlashEdits = Partial<FlashRecipe> & { passPreset?: FlashPassPreset };

/** Where the browser keeps a dataset's Train form. Prepare reads the re-ranking switch from it. */
export const flashFormKey = (datasetId: string): string => `hs-flash-form-v2:${datasetId}`;

type FormStatus = Pick<FlashStatusResponse, 'defaults' | 'prepared'> & Partial<Pick<FlashStatusResponse, 'usableTracks'>>;
const HOT_KEYS = Object.keys(FLASH_HOT_APPROVED) as Array<keyof typeof FLASH_HOT_APPROVED>;
/** What the pass presets were heard with, and every form started from before HOT-Approved was the starting point. */
const PASS_BASE = { rank: FLASH_RECIPE_DEFAULTS.rank, alpha: FLASH_RECIPE_DEFAULTS.alpha,
  stopOn: FLASH_RECIPE_DEFAULTS.stopOn, historyDropout: FLASH_RECIPE_DEFAULTS.historyDropout };

/** The form with nothing edited: HOT-Approved. LoKr keeps alpha at its dim, a scale of 1, as HOT-Approved's is for LoRA. */
export function flashDefaults(status: FormStatus, adapterType?: FlashRecipe['adapterType']): FlashRecipe {
  return { ...status.defaults, ...FLASH_HOT_APPROVED, ...(adapterType === 'lokr' ? { alpha: status.defaults.alpha } : {}),
    holdout: flashHoldoutFor(status.prepared?.songs ?? status.usableTracks) };
}

/** Defaults, then the edits. The save interval follows a step count edited below it. */
export function flashRecipeOf(status: FormStatus, edits: FlashEdits): FlashRecipe {
  const { passPreset, ...fields } = edits;
  const prepared = status.prepared;
  const window = fields.window ?? status.defaults.window;
  const scoreEvery = prepared?.hasAbc ? fields.scoreEvery ?? status.defaults.scoreEvery : 0;
  const derived = passPreset && prepared?.tokens ? flashPresetEdits(passPreset, {}, prepared.tokens, window, scoreEvery) : {};
  const merged = { ...flashDefaults(status, edits.adapterType), ...derived, ...fields };
  return edits.saveEvery === undefined && merged.steps < merged.saveEvery ? { ...merged, saveEvery: merged.steps } : merged;
}

/** The edits after a click on a preset. HOT-Approved drops the edits to its own settings. A pass preset sets the budget and,
 *  where the form has no choice of its own, the rank, alpha and stop rule it was heard with. */
export function flashPresetEdits(id: FlashPresetId, edits: FlashEdits, tokens: number, window: number, scoreEvery = 0): FlashEdits {
  if (id === 'hot-approved') {
    const next = { ...edits };
    for (const key of [...HOT_KEYS, 'planScore', 'passPreset'] as const) delete next[key];
    return next;
  }
  const { passPreset: _passPreset, steps: _steps, saveEvery: _saveEvery, ...rest } = edits;
  if (tokens <= 0) return { ...PASS_BASE, ...rest, passPreset: id };
  const steps = flashStepsForPasses(tokens, window, FLASH_PRESET_PASSES[id], scoreEvery);
  return { ...PASS_BASE, ...rest, steps, saveEvery: flashSaveEveryFor(steps) };
}

/** What a saved preset holds: HOT-Approved's settings as they stand, so it means the same if the starting point moves again,
 *  and the edits. */
export function flashPresetSnapshot(recipe: FlashRecipe, edits: FlashEdits): FlashEdits {
  const snapshot: FlashEdits = { ...Object.fromEntries(HOT_KEYS.map(key => [key, recipe[key]])), ...edits };
  if (edits.passPreset) {
    delete snapshot.steps;
    if (edits.saveEvery === undefined) delete snapshot.saveEvery;
  }
  return snapshot;
}

/** A saved preset as form edits. One from before HOT-Approved was the starting point left out whatever matched Balanced,
 *  so that is filled in; a newer one names those settings itself. */
export function flashPresetLoad(status: FormStatus, settings: FlashEdits): FlashEdits {
  const { window, scoreEvery } = { ...status.defaults, ...settings };
  const steps = settings.steps ?? flashPresetEdits('balanced', {}, status.prepared?.tokens ?? 0, window, status.prepared?.hasAbc ? scoreEvery : 0).steps
    ?? status.defaults.steps;
  return settings.passPreset ? { ...PASS_BASE, ...settings } : { ...PASS_BASE, steps, saveEvery: flashSaveEveryFor(steps), ...settings };
}

// The original preset button wrote exactly these five edits over Balanced.
const OLD_HOT = { steps: 2000, saveEvery: 200, rank: 64, alpha: 64, adapterType: 'lora' } as const;

/** A browser form based on Balanced. Only an untouched form or the original preset follows today's HOT-Approved. */
export function flashOldEdits(status: FormStatus, old: FlashEdits): FlashEdits {
  const keys = Object.keys(old);
  const wasHot = keys.length === Object.keys(OLD_HOT).length
    && Object.entries(OLD_HOT).every(([key, value]) => old[key as keyof FlashEdits] === value);
  return wasHot || !keys.length ? {} : flashPresetLoad(status, old);
}

/** The next browser form stored edits relative to the 2,000-step HOT-Approved recipe. */
export function flashPreviousEdits(old: FlashEdits): FlashEdits {
  if (!Object.keys(old).length) return {};
  return { historyDropout: 0, ...(!old.passPreset && { steps: OLD_HOT.steps }), ...old };
}

/** Every HOT-Approved setting the recipe holds; Plan & score and the DiT are the form's to add. */
export const flashHotRecipe = (recipe: FlashRecipe): boolean => HOT_KEYS.every(key => recipe[key] === FLASH_HOT_APPROVED[key]);

/** `hot`: the whole form is on HOT-Approved. A pass preset matches on its step count. */
export function flashActivePreset(recipe: FlashRecipe, tokens: number, scoreEvery = 0, hot = false): FlashPresetId | null {
  if (hot) return 'hot-approved';
  if (tokens <= 0) return null;
  for (const id of FLASH_PRESET_IDS) {
    if (id !== 'hot-approved' && flashStepsForPasses(tokens, recipe.window, FLASH_PRESET_PASSES[id], scoreEvery) === recipe.steps) return id;
  }
  return null;
}

/** Flash LM projection shapes from flash-lm-train-stack.h. Loop visits share weights. */
const FLASH_LM_MLP = [[2048, 6144], [2048, 6144], [6144, 2048]];
const FLASH_LM_DELTA = [[2048, 8192], [2048, 32], [2048, 2048], ...FLASH_LM_MLP];
const FLASH_LM_ATTN = [[2048, 4096], [2048, 512], [2048, 512], [2048, 2048], ...FLASH_LM_MLP];

/** The smaller factor selected by the trainer's LyCORIS rule in lokr-common.h. */
function smallerLokrFactor(size: number, factor: number): number {
  if (factor > 0 && size % factor === 0) return Math.min(factor, size / factor);
  let divisor = Math.floor(Math.min(Math.sqrt(size), factor < 0 ? size : factor));
  while (size % divisor !== 0) divisor--;
  return divisor;
}

/** F32 payload of one saved LM adapter, excluding the safetensors header. */
export function flashAdapterBytes(recipe: Pick<FlashRecipe, 'rank' | 'adapterType' | 'lokrDim' | 'lokrFactor'>): number | null {
  const { rank, adapterType, lokrDim = FLASH_RECIPE_DEFAULTS.lokrDim, lokrFactor = FLASH_RECIPE_DEFAULTS.lokrFactor } = recipe;
  if (adapterType === 'lokr' ? !validLokr(lokrDim, lokrFactor) : !Number.isInteger(rank) || rank < 1 || rank > 256) return null;
  const siteParams = ([input, output]: number[]) => {
    if (adapterType !== 'lokr') return rank * (input + output) + (adapterType === 'dora' ? output : 0);
    const inM = smallerLokrFactor(input, lokrFactor), inN = input / inM;
    const outL = smallerLokrFactor(output, lokrFactor), outK = output / outL;
    const w2 = lokrDim < Math.max(inN, outK) / 2 ? lokrDim * (inN + outK) : inN * outK;
    return inM * outL + w2 + 1; // Per-site scale scalar.
  };
  const delta = FLASH_LM_DELTA.map(siteParams).reduce((sum, count) => sum + count, 0);
  const attention = FLASH_LM_ATTN.map(siteParams).reduce((sum, count) => sum + count, 0);
  return 4 * (18 * delta + 6 * attention + 1); // File-wide scale scalar.
}

function validLokr(dim: number, factor: number): boolean {
  return Number.isInteger(dim) && dim >= 1 && dim <= FLASH_LOKR_LIMIT
    && Number.isInteger(factor) && factor >= -1 && factor !== 0 && factor <= FLASH_LOKR_LIMIT;
}

/** New forms start with Plan & score on. A stored run defaults to off if its recipe predates the setting. */
export const flashPlanScoreDefault = (stored: boolean): boolean => !stored;

/** Settings whose value differs from the defaults, in form order. */
export function flashChanged(recipe: FlashRecipe, defaults: FlashRecipe): Array<[keyof FlashRecipe, unknown]> {
  const keys: Array<keyof FlashRecipe> = ['adapterType', ...FLASH_FIELDS.filter(f => adapterFieldApplies(recipe, f.key)).map(f => f.key), 'depth', 'targets'];
  const changed: Array<[keyof FlashRecipe, unknown]> = keys
    .filter(key => recipe[key] !== undefined && recipe[key] !== defaults[key]).map(key => [key, recipe[key]]);
  if (recipe.rerank === false) changed.push(['rerank', false]);
  for (const key of ['ditSteps', 'ditSaveEvery'] as const) if (recipe[key] !== undefined) changed.push([key, recipe[key]]);
  if (recipe.stopOn && recipe.stopOn !== (defaults.stopOn ?? FLASH_RECIPE_DEFAULTS.stopOn)) changed.push(['stopOn', recipe.stopOn]);
  if (recipe.stopOn === 'target' && recipe.scoreStop === false) changed.push(['scoreStop', false]);
  else if (recipe.stopOn === 'target' && recipe.ditScoreStop === false) changed.push(['ditScoreStop', false]);
  if (recipe.planScore && recipe.planScore.enabled !== (defaults.planScore?.enabled ?? false)) changed.push(['planScore', recipe.planScore.enabled]);
  return changed;
}

function adapterFieldApplies(recipe: FlashRecipe, key: FlashNumericKey): boolean {
  if (key === 'rank') return recipe.adapterType !== 'lokr';
  if (key === 'lokrDim' || key === 'lokrFactor') return recipe.adapterType === 'lokr';
  return true;
}

export function flashRecipeError(recipe: FlashRecipe, preview: FlashPreviewOptions): string | null {
  if (recipe.adapterType === 'dora' && recipe.alpha <= 0) return 'DoRA needs alpha above 0';
  if (recipe.adapterType === 'lokr' && recipe.lokrFactor === 0) return 'LoKr factor';
  for (const f of FLASH_FIELDS) {
    if (!adapterFieldApplies(recipe, f.key)) continue;
    const v = recipe[f.key] ?? FLASH_RECIPE_DEFAULTS[f.key];
    if (typeof v !== 'number' || !Number.isFinite(v) || v < f.min || v > f.max || (f.step === 1 && !Number.isInteger(v))) return `${f.label}`;
  }
  if (recipe.scoreEvery === 1) return 'Score step every';
  if (![1, 2, 3].includes(recipe.depth)) return 'Depth';
  if (recipe.saveEvery > recipe.steps) return 'Save every';
  const ditSteps = recipe.ditSteps ?? recipe.steps;
  if (!Number.isInteger(ditSteps) || ditSteps < 1 || ditSteps > recipe.steps) return 'DiT steps';
  if (recipe.ditSaveEvery !== undefined && (!Number.isInteger(recipe.ditSaveEvery) || recipe.ditSaveEvery < 1 || recipe.ditSaveEvery > ditSteps)) return 'DiT save every';
  if (!Number.isFinite(preview.adapterScale) || preview.adapterScale < 0 || preview.adapterScale > 2) return 'Adapter strength';
  if (!Number.isInteger(preview.seed) || preview.seed < 0) return 'Preview seed';
  return null;
}

/** What a run would do about previews now: beside training, pausing it at each rung, or none. */
export function flashPreviewMode(status: Pick<FlashStatusResponse, 'parallel'>, preview: Pick<FlashPreviewOptions, 'enabled' | 'parallel'>): 'parallel' | 'pause' | 'off' {
  if (!preview.enabled) return 'off';
  return preview.parallel && status.parallel.supported ? 'parallel' : 'pause';
}

export const flashParallelNeedGb = FLASH_PARALLEL_PREVIEW_MIN_VRAM_MB / 1024;

export function flashTrainRequest(input: { recipe: FlashRecipe; preview: FlashPreviewOptions; gpuUuid?: string; resumeRun?: string }): FlashTrainRequest {
  // A resumed run keeps its saved recipe; only the step budget, the DiT's stops and previews can move (the trainer refuses other changes).
  if (input.resumeRun) return { resumeRun: input.resumeRun, recipe: { steps: input.recipe.steps, saveEvery: input.recipe.saveEvery, ...(input.recipe.ditScoreStop !== undefined ? { ditScoreStop: input.recipe.ditScoreStop } : {}), ...(input.recipe.ditSteps !== undefined ? { ditSteps: input.recipe.ditSteps } : {}), ...(input.recipe.ditSaveEvery !== undefined ? { ditSaveEvery: input.recipe.ditSaveEvery } : {}) }, preview: input.preview, ...(input.gpuUuid ? { gpuUuid: input.gpuUuid } : {}) };
  return { recipe: input.recipe, preview: input.preview, ...(input.gpuUuid ? { gpuUuid: input.gpuUuid } : {}) };
}

export { flashPassesForSteps };
