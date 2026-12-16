import assert from 'node:assert/strict';
import { test } from 'node:test';
import { FLASH_PREVIEW_DEFAULTS, FLASH_RECIPE_DEFAULTS, type FlashStatusResponse } from '../../../../../server/src/contracts/flashTraining';
import {
  flashActivePreset, flashAdapterBytes, flashChanged, flashDefaults, flashPassesForSteps, flashPresetEdits, flashPreviewMode, flashRecipeError, flashRecipeOf, flashTrainRequest,
} from './flashRecipe';

const prepared = { songs: 13, tokens: 50_897, hasTopK: true, hasAbc: false, preparedAt: 'T', stale: false };
const status = (p: typeof prepared | null = prepared, supported = true): Pick<FlashStatusResponse, 'defaults' | 'prepared' | 'parallel'> =>
  ({ defaults: FLASH_RECIPE_DEFAULTS, prepared: p, parallel: { minVramMb: 20480, vramMb: 32768, supported } });

test('with an album prepared, steps default to ten passes and save a quarter of them', () => {
  const d = flashDefaults(status());
  assert.equal(d.steps, 994);
  assert.equal(d.saveEvery, 250);
  assert.equal(d.rank, 32);
  assert.equal(d.holdout, 0);
  assert.equal(d.targets, 'hard');
});

test('nothing prepared keeps the contract steps; the step budget is clamped to 300..3000', () => {
  assert.equal(flashDefaults(status(null)).steps, 1000);
  assert.equal(flashPresetEdits('fast', 1000, 512).steps, 300);
  assert.equal(flashPresetEdits('thorough', 10_000_000, 512).steps, 3000);
  assert.deepEqual(flashPresetEdits('balanced', 0, 512), {});
});

test('Fast, Balanced and Thorough are 5, 10 and 15 passes, and the form recognises them', () => {
  const steps = (id: 'fast' | 'balanced' | 'thorough') => flashPresetEdits(id, 50_897, 512).steps;
  assert.deepEqual([steps('fast'), steps('balanced'), steps('thorough')], [497, 994, 1491]);
  const r = flashRecipeOf(status(), flashPresetEdits('thorough', 50_897, 512));
  assert.equal(flashActivePreset(r, 50_897), 'thorough');
  assert.equal(flashActivePreset(flashRecipeOf(status(), { steps: 1000 }), 50_897), null);
});

test('a scored album budgets score steps and shows the music passes', () => {
  const scored = status({ ...prepared, hasAbc: true });
  const recipe = flashRecipeOf(scored, {});
  assert.equal(recipe.steps, 1242);
  assert.equal(recipe.saveEvery, 300);
  assert.equal(flashActivePreset(recipe, prepared.tokens, recipe.scoreEvery), 'balanced');
  assert.equal(flashPassesForSteps(prepared.tokens, recipe.window, recipe.steps, recipe.scoreEvery),
    flashPassesForSteps(prepared.tokens, recipe.window, 994));
  assert.equal(flashPresetEdits('thorough', prepared.tokens, recipe.window, recipe.scoreEvery).steps, 1863);
  assert.equal(flashRecipeOf(scored, { scoreEvery: 0 }).steps, 994);
  assert.equal(flashRecipeOf(scored, { scoreEvery: 2 }).steps, 1988);
  assert.equal(flashRecipeOf(scored, { steps: 1000 }).steps, 1000);
});

test('editing steps alone moves the save interval with it; an edited interval stays', () => {
  assert.equal(flashRecipeOf(status(), { steps: 2000 }).saveEvery, 500);
  assert.equal(flashRecipeOf(status(), { steps: 2000, saveEvery: 100 }).saveEvery, 100);
});

test('changed-from-defaults lists only what moved, in form order', () => {
  const defaults = flashDefaults(status());
  assert.deepEqual(flashChanged(defaults, defaults), []);
  const r = flashRecipeOf(status(), { rank: 64, targets: 'soft', depth: 3 });
  assert.deepEqual(flashChanged(r, defaults), [['rank', 64], ['depth', 3], ['targets', 'soft']]);
});

test('validation names the first bad field', () => {
  const ok = flashDefaults(status());
  assert.equal(flashRecipeError(ok, FLASH_PREVIEW_DEFAULTS), null);
  assert.equal(flashRecipeError({ ...ok, rank: 0 }, FLASH_PREVIEW_DEFAULTS), 'Rank');
  assert.equal(flashRecipeError({ ...ok, steps: 100, saveEvery: 250 }, FLASH_PREVIEW_DEFAULTS), 'Save every');
  assert.equal(flashRecipeError(ok, { ...FLASH_PREVIEW_DEFAULTS, adapterScale: 3 }), 'Adapter strength');
  assert.equal(flashRecipeError({ ...ok, learningRate: NaN }, FLASH_PREVIEW_DEFAULTS), 'Learning rate');
});

test('adapter type reaches the request and HOT-Approved selects LoRA', () => {
  const recipe = flashRecipeOf(status(), { adapterType: 'lokr', lokrDim: 64, lokrFactor: 8 });
  const preview = FLASH_PREVIEW_DEFAULTS;
  assert.equal(flashTrainRequest({ recipe, preview }).recipe.adapterType, 'lokr');
  assert.equal(flashAdapterBytes(recipe), 31_334_236);
  assert.equal(flashAdapterBytes({ rank: 64, adapterType: 'dora' }), 252_520_708);
  assert.equal(flashAdapterBytes({ rank: 64 }), 250_232_836);
  assert.equal(flashAdapterBytes({ ...recipe, lokrFactor: 0 }), null);
  assert.equal(flashRecipeError({ ...recipe, adapterType: 'dora', alpha: 0 }, preview), 'DoRA needs alpha above 0');
  assert.equal(flashRecipeError({ ...recipe, lokrFactor: 0 }, preview), 'LoKr factor');
  const hot = flashRecipeOf(status(), { ...recipe, ...flashPresetEdits('hot-approved', prepared.tokens, recipe.window) });
  assert.equal(hot.adapterType, 'lora');
  assert.equal(flashActivePreset(hot, prepared.tokens), 'hot-approved');
  assert.equal(flashActivePreset({ ...hot, adapterType: 'dora' }, prepared.tokens), null);
});

test('previews run beside training only when asked and the card has room', () => {
  assert.equal(flashPreviewMode(status(), FLASH_PREVIEW_DEFAULTS), 'parallel');
  assert.equal(flashPreviewMode(status(prepared, false), FLASH_PREVIEW_DEFAULTS), 'pause');
  assert.equal(flashPreviewMode(status(), { ...FLASH_PREVIEW_DEFAULTS, parallel: false }), 'pause');
  assert.equal(flashPreviewMode(status(), { ...FLASH_PREVIEW_DEFAULTS, enabled: false }), 'off');
});

test('a resume sends the run and only the step budget; a new run sends the whole recipe', () => {
  const recipe = flashDefaults(status());
  const resume = flashTrainRequest({ recipe, preview: FLASH_PREVIEW_DEFAULTS, resumeRun: 'r1' });
  assert.deepEqual(resume.recipe, { steps: recipe.steps, saveEvery: recipe.saveEvery });
  assert.equal(resume.resumeRun, 'r1');
  const fresh = flashTrainRequest({ recipe, preview: FLASH_PREVIEW_DEFAULTS, gpuUuid: 'GPU-1' });
  assert.deepEqual(fresh.recipe, recipe);
  assert.equal(fresh.gpuUuid, 'GPU-1');
  assert.equal('resumeRun' in fresh, false);
});
