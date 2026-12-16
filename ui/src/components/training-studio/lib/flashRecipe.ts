// flashRecipe.ts — the Flash LM train form as pure logic: defaults derived from
// the prepared album, presets, "changed from defaults", validation and the
// request. No React, so trainingStudio's form rules are unit-tested.

import {
  FLASH_HOT_APPROVED, FLASH_PRESET_IDS, FLASH_PRESET_PASSES, FLASH_PARALLEL_PREVIEW_MIN_VRAM_MB, flashPassesForSteps, flashSaveEveryFor, flashStepsForPasses,
  type FlashPresetId, type FlashPreviewOptions, type FlashRecipe, type FlashStatusResponse, type FlashTrainRequest,
} from '../../../../../server/src/contracts/flashTraining';

export type FlashNumericKey = Exclude<keyof FlashRecipe, 'targets' | 'depth'>;

/** Every numeric flag `flash-lm-train` has. The server stays authoritative; these bounds only stop typos. */
export const FLASH_FIELDS: ReadonlyArray<{ key: FlashNumericKey; label: string; info: string; min: number; max: number; step: number }> = [
  { key: 'steps', label: 'Steps', min: 1, max: 100_000, step: 1,
    info: 'Optimizer steps. Each step trains a window of music or score tokens. Music passes count only the music steps. More steps take longer and can memorise the songs.' },
  { key: 'saveEvery', label: 'Save every', min: 1, max: 100_000, step: 1,
    info: 'Save an adapter (a rung) and a resume state every this many steps. Every rung gets a preview take when previews are on. Each resume state is about 375 MB at rank 32.' },
  { key: 'rank', label: 'Rank', min: 1, max: 256, step: 1,
    info: 'Adapter capacity. The recipe that passed uses rank 32. Higher ranks use more memory and file size.' },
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
    info: 'Songs kept out of training to read a held-out loss. 0 trains on every song. On two real albums the held-out loss ranked rungs the opposite way to the ear, and each held-out song is one fewer to learn from.' },
  { key: 'abcDropout', label: 'ABC dropout', min: 0, max: 1, step: 0.05,
    info: "Chance a song with an ABC score trains without it on a music step. A song with no score always trains without one. The default 0.5 trains with the score on half of those music steps. Only a dataset prepared with ABC sidecars has scores." },
  { key: 'scoreEvery', label: 'Score step every', min: 0, max: 1000, step: 1,
    info: "Every this many steps, train a song's ABC score instead of its music, so a score the model writes itself follows the album. The default is 5. Set it to 0 to turn score steps off." },
];

export type FlashEdits = Partial<FlashRecipe>;

/** The form with nothing edited: the T2 recipe, with steps and save-every sized to the prepared album (Balanced: 10 passes). */
export function flashDefaults(status: Pick<FlashStatusResponse, 'defaults' | 'prepared'>, window = status.defaults.window, scoreEvery = status.defaults.scoreEvery): FlashRecipe {
  const tokens = status.prepared?.tokens ?? 0;
  const steps = tokens > 0
    ? flashStepsForPasses(tokens, window, FLASH_PRESET_PASSES.balanced, status.prepared?.hasAbc ? scoreEvery : 0)
    : status.defaults.steps;
  return { ...status.defaults, steps, saveEvery: flashSaveEveryFor(steps) };
}

/** Defaults, then the edits. A step count edited without a save interval keeps the interval a quarter of it. */
export function flashRecipeOf(status: Pick<FlashStatusResponse, 'defaults' | 'prepared'>, edits: FlashEdits): FlashRecipe {
  const base = flashDefaults(status, edits.window, edits.scoreEvery);
  const merged = { ...base, ...edits };
  return edits.steps !== undefined && edits.saveEvery === undefined ? { ...merged, saveEvery: flashSaveEveryFor(merged.steps) } : merged;
}

/** Pass presets change the budget. HOT-Approved also sets the adapter rank and scale. */
export function flashPresetEdits(id: FlashPresetId, tokens: number, window: number, scoreEvery = 0): FlashEdits {
  if (id === 'hot-approved') return FLASH_HOT_APPROVED;
  const steps = tokens > 0 ? flashStepsForPasses(tokens, window, FLASH_PRESET_PASSES[id], scoreEvery) : 0;
  return steps ? { steps, saveEvery: flashSaveEveryFor(steps) } : {};
}

/** Match all four HOT-Approved fields, or the step count for a pass preset. */
export function flashActivePreset(recipe: FlashRecipe, tokens: number, scoreEvery = 0): FlashPresetId | null {
  const { steps, saveEvery, rank, alpha } = FLASH_HOT_APPROVED;
  if (recipe.steps === steps && recipe.saveEvery === saveEvery && recipe.rank === rank && recipe.alpha === alpha) return 'hot-approved';
  if (tokens <= 0) return null;
  for (const id of FLASH_PRESET_IDS) {
    if (id !== 'hot-approved' && flashStepsForPasses(tokens, recipe.window, FLASH_PRESET_PASSES[id], scoreEvery) === recipe.steps) return id;
  }
  return null;
}

/** F32 tensor payload, excluding the small safetensors header. The Flash LM trainer
 *  saves one LoRA pair per projection in flash-lm-train-stack.h, plus a scale scalar.
 *  Extra loop visits reuse the same weights. */
export function flashAdapterBytes(rank: number): number {
  const hidden = 2048;
  const ffn = 6144;
  const mlp = 3 * (hidden + ffn);
  const delta = (hidden + 8192) + (hidden + 32) + (hidden + hidden); // QKV gate, beta/alpha, output
  const attention = (hidden + 4096) + 2 * (hidden + 512) + (hidden + hidden); // Q gate, K/V, output
  return 4 * (rank * (18 * (delta + mlp) + 6 * (attention + mlp)) + 1);
}

/** Settings whose value differs from the defaults, in form order. */
export function flashChanged(recipe: FlashRecipe, defaults: FlashRecipe): Array<[keyof FlashRecipe, unknown]> {
  const keys: Array<keyof FlashRecipe> = [...FLASH_FIELDS.map(f => f.key), 'depth', 'targets'];
  return keys.filter(key => recipe[key] !== defaults[key]).map(key => [key, recipe[key]]);
}

export function flashRecipeError(recipe: FlashRecipe, preview: FlashPreviewOptions): string | null {
  for (const f of FLASH_FIELDS) {
    const v = recipe[f.key];
    if (v === undefined || !Number.isFinite(v) || v < f.min || v > f.max || (f.step === 1 && !Number.isInteger(v))) return `${f.label}`;
  }
  if (recipe.scoreEvery === 1) return 'Score step every';
  if (![1, 2, 3].includes(recipe.depth)) return 'Depth';
  if (recipe.saveEvery > recipe.steps) return 'Save every';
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
  // A resumed run keeps its saved recipe; only the step budget and previews can move (the trainer refuses other changes).
  if (input.resumeRun) return { resumeRun: input.resumeRun, recipe: { steps: input.recipe.steps, saveEvery: input.recipe.saveEvery }, preview: input.preview, ...(input.gpuUuid ? { gpuUuid: input.gpuUuid } : {}) };
  return { recipe: input.recipe, preview: input.preview, ...(input.gpuUuid ? { gpuUuid: input.gpuUuid } : {}) };
}

export { flashPassesForSteps };
