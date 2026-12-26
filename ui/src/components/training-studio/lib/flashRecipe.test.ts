import assert from 'node:assert/strict';
import { test } from 'node:test';
import { FLASH_PREVIEW_DEFAULTS, FLASH_RECIPE_DEFAULTS, type FlashStatusResponse } from '../../../../../server/src/contracts/flashTraining';
import {
  flashActivePreset, flashAdapterBytes, flashChanged, flashDefaults, flashHotRecipe, flashOldEdits, flashPassesForSteps, flashPlanScoreDefault, flashPresetEdits, flashPresetLoad, flashPresetSnapshot,
  flashPreviewMode, flashPreviousEdits, flashRecipeError, flashRecipeOf, flashTrainRequest, type FlashEdits,
} from './flashRecipe';

const prepared = { songs: 13, tokens: 50_897, hasTopK: true, hasAbc: false, preparedAt: 'T', stale: false };
const status = (p: typeof prepared | null = prepared, supported = true): Pick<FlashStatusResponse, 'defaults' | 'prepared' | 'parallel'> =>
  ({ defaults: FLASH_RECIPE_DEFAULTS, prepared: p, parallel: { minVramMb: 20480, vramMb: 32768, supported } });

/** A pass preset on an untouched form, and that form as it opened before HOT-Approved was the starting point. */
const pass = (id: 'fast' | 'balanced' | 'thorough', edits: FlashEdits = {}, tokens = prepared.tokens, scoreEvery = 0) => flashPresetEdits(id, edits, tokens, 512, scoreEvery);
const wasDefault = { ...FLASH_RECIPE_DEFAULTS, steps: 994, saveEvery: 250, scoreStop: true, ditScoreStop: true };

test('a new form is HOT-Approved, prepared or not, and a click on the preset goes back to it', () => {
  for (const s of [status(), status(null)]) {
    const d = flashDefaults(s);
    assert.deepEqual([d.steps, d.saveEvery, d.lokrDim, d.lokrFactor, d.alpha, d.adapterType, d.stopOn, d.scoreStop, d.ditScoreStop, d.historyDropout], [1400, 200, 128, 4, 128, 'lokr', 'target', true, true, 0.5]);
    assert.equal(flashHotRecipe(d), true);
  }
  const moved: FlashEdits = { steps: 500, saveEvery: 100, lokrDim: 8, lokrFactor: 2, alpha: 4, adapterType: 'dora', historyDropout: 0, stopOn: 'budget', scoreStop: false, ditScoreStop: false, planScore: { enabled: false } };
  for (const [key, value] of Object.entries(moved)) if (key !== 'planScore') assert.equal(flashHotRecipe(flashRecipeOf(status(), { [key]: value })), false, key);
  const clicked = flashPresetEdits('hot-approved', { ...moved, rank: 8, learningRate: 1e-4 }, prepared.tokens, 512);
  assert.deepEqual(clicked, { learningRate: 1e-4 }, 'only its own settings move');
  assert.equal(flashHotRecipe(flashRecipeOf(status(), clicked)), true);
});

test('the hold-out follows the album, and LoKr keeps its alpha at its dim', () => {
  assert.equal(flashDefaults(status()).holdout, 1, 'a 13-song album holds one out');
  assert.equal(flashDefaults(status({ ...prepared, songs: 4 })).holdout, 0, 'a small album holds none out');
  assert.equal(flashRecipeOf(status(), { adapterType: 'lokr' }).alpha, 128);
  assert.ok(flashHotRecipe({ ...flashDefaults(status()), rank: 64 }), 'rank is inactive for LoKr');
  for (const adapterType of ['lora', 'dora'] as const) {
    const recipe = flashRecipeOf(status(), { adapterType });
    assert.deepEqual([recipe.rank, recipe.alpha], [64, 64]);
  }
});

test('Fast, Balanced and Thorough are 5, 10 and 15 passes of the recipe they always were, and the form recognises them', () => {
  assert.deepEqual([pass('fast').steps, pass('balanced').steps, pass('thorough').steps], [497, 994, 1491]);
  for (const id of ['fast', 'balanced', 'thorough'] as const) {
    assert.equal(flashRecipeOf(status(), pass(id)).historyDropout, 0);
    assert.equal(flashRecipeOf(status(null), pass(id, {}, 0)).historyDropout, 0);
  }
  assert.deepEqual(flashRecipeOf(status(), pass('balanced')), wasDefault);
  const r = flashRecipeOf(status(), pass('thorough'));
  assert.equal(flashActivePreset(r, 50_897), 'thorough');
  assert.equal(flashActivePreset(flashRecipeOf(status(), { steps: 1000 }), 50_897), null);
  assert.equal(flashRecipeOf(status(), pass('fast', { rank: 16, stopOn: 'target' })).rank, 16, 'a choice made on the form stays');
  assert.equal(flashRecipeOf(status(), pass('fast', { rank: 16, stopOn: 'target' })).stopOn, 'target');
  assert.equal(pass('fast', {}, 1000).steps, 300, 'clamped to 300..3000');
  assert.equal(pass('thorough', {}, 10_000_000).steps, 3000);
  assert.equal(pass('balanced', {}, 0).passPreset, 'balanced');
});

test('a scored album budgets score steps and shows the music passes', () => {
  const scored = status({ ...prepared, hasAbc: true });
  const recipe = flashRecipeOf(scored, pass('balanced', {}, prepared.tokens, 5));
  assert.equal(recipe.steps, 1242);
  assert.equal(recipe.saveEvery, 300);
  assert.equal(flashActivePreset(recipe, prepared.tokens, recipe.scoreEvery), 'balanced');
  assert.equal(flashPassesForSteps(prepared.tokens, recipe.window, recipe.steps, recipe.scoreEvery),
    flashPassesForSteps(prepared.tokens, recipe.window, 994));
  assert.equal(pass('thorough', {}, prepared.tokens, recipe.scoreEvery).steps, 1863);
});

test('the save interval stays when the steps change, and never exceeds them', () => {
  assert.equal(flashRecipeOf(status(), { steps: 1500 }).saveEvery, 200);
  assert.equal(flashRecipeOf(status(), { steps: 100 }).saveEvery, 100);
  assert.equal(flashRecipeOf(status(), { steps: 2000, saveEvery: 100 }).saveEvery, 100);
});

test('presets and forms saved before HOT-Approved was the starting point keep their recipe', () => {
  const load = (settings: FlashEdits, s = status()) => flashRecipeOf(s, flashPresetLoad(s, settings));
  assert.deepEqual(load({ rank: 16 }), { ...wasDefault, rank: 16 });
  assert.deepEqual(load({ steps: 2000 }), { ...wasDefault, steps: 2000, saveEvery: 500 });
  assert.equal(load({ rank: 16 }, status({ ...prepared, hasAbc: true })).steps, 1242);
  assert.equal(load({ scoreEvery: 2 }, status({ ...prepared, hasAbc: true })).steps, 1988);
  assert.equal(load({}, status(null)).steps, 1000);
  const oldHot: FlashEdits = { steps: 2000, saveEvery: 200, rank: 64, alpha: 64, adapterType: 'lora' };
  assert.equal(load(oldHot).stopOn, 'budget');
  assert.equal(load({ ...oldHot, stopOn: 'target' }).historyDropout, 0);
  assert.equal(load({ passPreset: 'fast' }).historyDropout, 0);
  assert.equal(load({ historyDropout: 0.3 }).historyDropout, 0.3);
  // A form is not a saved preset: one left untouched or on HOT-Approved is on HOT-Approved as it is now.
  assert.deepEqual(flashOldEdits(status(), {}), {});
  assert.equal(flashHotRecipe(flashRecipeOf(status(), flashOldEdits(status(), oldHot))), true);
  const edited = flashRecipeOf(status(), flashOldEdits(status(), { ...oldHot, seed: 42 }));
  assert.deepEqual([edited.steps, edited.historyDropout, edited.seed], [2000, 0, 42]);
  assert.deepEqual(flashRecipeOf(status(), flashOldEdits(status(), { rank: 16 })), { ...wasDefault, rank: 16 });
});

test('v1 and v2 keep old LoKr settings and custom LoRA edits, but an empty form takes the new preset', () => {
  for (const version of [1, 2] as const) {
    const restore = (old: FlashEdits) => flashRecipeOf(status(), flashPreviousEdits(old, version));
    assert.deepEqual(restore({}), flashDefaults(status()));
    const lokr = restore({ adapterType: 'lokr', rerank: false });
    assert.deepEqual([lokr.lokrDim, lokr.lokrFactor, lokr.alpha, lokr.rerank], [32, 8, 32, false]);
    const lora = restore({ rank: 16, seed: 42 });
    assert.deepEqual([lora.adapterType, lora.rank, lora.alpha, lora.seed], ['lora', 16, 64, 42]);
  }
});

test('a preset saved now names its settings, so it loads as the recipe it was saved from', () => {
  for (const edits of [{}, { learningRate: 1e-4 }, { steps: 100 }, { adapterType: 'lora' }, { adapterType: 'dora', rank: 16 }, { stopOn: 'budget' }, pass('fast')] as FlashEdits[]) {
    const recipe = flashRecipeOf(status(), edits);
    assert.deepEqual(flashRecipeOf(status(), flashPresetLoad(status(), flashPresetSnapshot(recipe, edits))), recipe);
  }
  assert.equal(flashPresetSnapshot(flashDefaults(status()), {}).stopOn, 'target');
});

test('Plan & score starts on for new runs and only an edit appears as changed', () => {
  assert.equal(flashPlanScoreDefault(false), true, 'new forms ask for Plan & score');
  assert.equal(flashPlanScoreDefault(true), false, 'a run keeps its own recipe');
  const on = { ...flashDefaults(status()), planScore: { enabled: true } };
  assert.deepEqual(flashChanged(flashRecipeOf(status(), {}), on), [], 'the form default is not counted as an edit');
  assert.deepEqual(flashChanged(flashRecipeOf(status(), { planScore: { enabled: false } }), on), [['planScore', false]]);
  assert.equal(flashRecipeOf(status(), { planScore: { enabled: false } }).planScore?.enabled, false, 'an explicit off is sent');
});

test('changed-from-defaults lists only what moved, in form order', () => {
  const defaults = flashDefaults(status());
  assert.deepEqual(flashChanged(defaults, defaults), []);
  const r = flashRecipeOf(status(), { lokrDim: 32, targets: 'soft', depth: 3 });
  assert.deepEqual(flashChanged(r, defaults), [['lokrDim', 32], ['depth', 3], ['targets', 'soft']]);
  assert.deepEqual(flashChanged(flashRecipeOf(status(), { stopOn: 'budget' }), defaults), [['stopOn', 'budget']]);
  assert.deepEqual(flashChanged(flashRecipeOf(status(), { rerank: false }), defaults), [['rerank', false]]);
});

test('validation names the first bad field', () => {
  const ok = flashDefaults(status());
  assert.equal(flashRecipeError(ok, FLASH_PREVIEW_DEFAULTS), null);
  assert.equal(flashRecipeError({ ...ok, historyDropout: 1 }, FLASH_PREVIEW_DEFAULTS), 'History dropout');
  assert.equal(flashRecipeError({ ...ok, historyDropout: 0.9999 }, FLASH_PREVIEW_DEFAULTS), null);
  assert.equal(flashRecipeError({ ...ok, adapterType: 'lora', rank: 0 }, FLASH_PREVIEW_DEFAULTS), 'Rank');
  assert.equal(flashRecipeError({ ...ok, steps: 100, saveEvery: 250 }, FLASH_PREVIEW_DEFAULTS), 'Save every');
  assert.equal(flashRecipeError(ok, { ...FLASH_PREVIEW_DEFAULTS, adapterScale: 3 }), 'Adapter strength');
  assert.equal(flashRecipeError({ ...ok, learningRate: NaN }, FLASH_PREVIEW_DEFAULTS), 'Learning rate');
});

test('HOT-Approved sizes each adapter from its own projections, independently of rank', () => {
  const recipe = flashDefaults(status());
  assert.equal(flashAdapterBytes(recipe), 125_126_620);
  assert.equal(flashAdapterBytes({ ...recipe, rank: 64 }, 'dit'), 134_566_252);
  assert.equal(flashAdapterBytes({ ...recipe, lokrDim: 32, lokrFactor: 8 }, 'dit'), 16_888_300);
});

test('adapter type reaches the request', () => {
  const recipe = flashRecipeOf(status(), { adapterType: 'lokr', lokrDim: 64, lokrFactor: 8 });
  const preview = FLASH_PREVIEW_DEFAULTS;
  assert.equal(flashTrainRequest({ recipe, preview }).recipe.adapterType, 'lokr');
  assert.equal(flashAdapterBytes(recipe), 31_334_236);
  assert.equal(flashAdapterBytes({ rank: 64, adapterType: 'dora' }), 252_520_708);
  assert.equal(flashAdapterBytes({ rank: 64 }), 250_232_836);
  assert.equal(flashAdapterBytes({ ...recipe, lokrFactor: 0 }), null);
  assert.equal(flashRecipeError({ ...recipe, adapterType: 'dora', alpha: 0 }, preview), 'DoRA needs alpha above 0');
  assert.equal(flashRecipeError({ ...recipe, lokrFactor: 0 }, preview), 'LoKr factor');
});

test('previews run beside training only when asked and the card has room', () => {
  assert.equal(flashPreviewMode(status(), FLASH_PREVIEW_DEFAULTS), 'parallel');
  assert.equal(flashPreviewMode(status(prepared, false), FLASH_PREVIEW_DEFAULTS), 'pause');
  assert.equal(flashPreviewMode(status(), { ...FLASH_PREVIEW_DEFAULTS, parallel: false }), 'pause');
  assert.equal(flashPreviewMode(status(), { ...FLASH_PREVIEW_DEFAULTS, enabled: false }), 'off');
});

test('a resume sends the run and only what may change; a new run sends the whole recipe', () => {
  const recipe = flashDefaults(status());
  const resume = flashTrainRequest({ recipe, preview: FLASH_PREVIEW_DEFAULTS, resumeRun: 'r1' });
  assert.deepEqual(resume.recipe, { steps: recipe.steps, saveEvery: recipe.saveEvery, ditScoreStop: true });
  assert.equal(resume.resumeRun, 'r1');
  const fresh = flashTrainRequest({ recipe, preview: FLASH_PREVIEW_DEFAULTS, gpuUuid: 'GPU-1' });
  assert.deepEqual(fresh.recipe, recipe);
  assert.equal(fresh.gpuUuid, 'GPU-1');
  assert.equal('resumeRun' in fresh, false);
});

test('the DiT step count and save interval are validated against the LM steps and sent on a resume', () => {
  const preview = FLASH_PREVIEW_DEFAULTS;
  const recipe = { ...FLASH_RECIPE_DEFAULTS, steps: 2000, saveEvery: 250 };
  assert.equal(flashRecipeError(recipe, preview), null);
  assert.equal(flashRecipeError({ ...recipe, ditSteps: 600, ditSaveEvery: 100 }, preview), null);
  assert.equal(flashRecipeError({ ...recipe, ditSteps: 2001 }, preview), 'DiT steps');
  assert.equal(flashRecipeError({ ...recipe, ditSteps: 600, ditSaveEvery: 601 }, preview), 'DiT save every');
  assert.deepEqual(flashChanged({ ...recipe, ditSteps: 600 }, recipe).filter(([key]) => key === 'ditSteps'), [['ditSteps', 600]]);
  assert.deepEqual(flashTrainRequest({ recipe: { ...recipe, ditSteps: 600 }, preview, resumeRun: 'r' }).recipe, { steps: 2000, saveEvery: 250, ditSteps: 600 });
  assert.deepEqual(flashTrainRequest({ recipe, preview, resumeRun: 'r' }).recipe, { steps: 2000, saveEvery: 250 });
});

test('the stop rule shows as changed only for target, and is sent with a new run but never with a resume', () => {
  const recipe = { ...FLASH_RECIPE_DEFAULTS, steps: 2000, saveEvery: 250 };
  assert.deepEqual(flashChanged(recipe, recipe), []);
  assert.deepEqual(flashChanged({ ...recipe, stopOn: 'target' }, recipe), [['stopOn', 'target']]);
  assert.deepEqual(flashChanged({ ...recipe, stopOn: 'target', scoreStop: false }, recipe), [['stopOn', 'target'], ['scoreStop', false]]);
  assert.deepEqual(flashChanged({ ...recipe, scoreStop: false }, recipe), [], 'a fixed budget has no score stop to change');
  assert.deepEqual(flashChanged({ ...recipe, stopOn: 'target', ditScoreStop: false }, recipe), [['stopOn', 'target'], ['ditScoreStop', false]]);
  assert.deepEqual(flashChanged({ ...recipe, stopOn: 'target', scoreStop: false, ditScoreStop: false }, recipe), [['stopOn', 'target'], ['scoreStop', false]]);
  assert.equal(flashTrainRequest({ recipe: { ...recipe, ditScoreStop: false }, preview: FLASH_PREVIEW_DEFAULTS, resumeRun: 'r' }).recipe.ditScoreStop, false, 'a resume may turn it off');
  assert.equal('ditScoreStop' in flashTrainRequest({ recipe, preview: FLASH_PREVIEW_DEFAULTS, resumeRun: 'r' }).recipe, false);
  assert.equal(flashTrainRequest({ recipe: { ...recipe, stopOn: 'target' }, preview: FLASH_PREVIEW_DEFAULTS }).recipe?.stopOn, 'target');
  assert.equal('stopOn' in flashTrainRequest({ recipe: { ...recipe, stopOn: 'target' }, preview: FLASH_PREVIEW_DEFAULTS, resumeRun: 'r' }).recipe!, false);
});

test('saving a pass preset before Prepare keeps the pass budget deferred', () => {
  const empty = { ...status(), prepared: null };
  const edits = pass('fast', {}, 0);
  const snapshot = flashPresetSnapshot(flashRecipeOf(empty, edits), edits);
  assert.equal(snapshot.steps, undefined);
  assert.equal(snapshot.saveEvery, undefined);
  assert.equal(flashRecipeOf(status(), flashPresetLoad(status(), snapshot)).steps, 497);
});
