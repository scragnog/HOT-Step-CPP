// flashTrain.test.ts — recipe validation, step maths, the preview-mode decision, pause points and argv.
import assert from 'node:assert/strict';
import test from 'node:test';
import { FLASH_PARALLEL_PREVIEW_MIN_VRAM_MB, FLASH_RECIPE_DEFAULTS, flashPassesForSteps, flashSaveEveryFor, flashStepsForPasses } from '../../contracts/flashTraining.js';
import {
  buildFlashDitTrainArgs, buildFlashPrepareArgs, buildFlashTrainArgs, flashPreviewMode, flashStepStats, nextFlashPause, resolveFlashPreview, resolveFlashRecipe, resumePreview, resumeRecipe,
} from './flashTrain.js';

test('the T2 recipe is the default, and steps follow ten passes over the prepared tokens', () => {
  assert.deepEqual(resolveFlashRecipe({}), FLASH_RECIPE_DEFAULTS);
  // 50,897 tokens at window 512 is 99.4 steps a pass: ten passes is the 1,000 steps that were heard.
  const r = resolveFlashRecipe({}, { tokens: 50_897, hasTopK: true, songs: 13 });
  assert.equal(r.steps, 994);
  assert.equal(r.saveEvery, flashSaveEveryFor(994));
  assert.equal(flashStepsForPasses(100, 512, 10), 300, 'clamped up');
  assert.equal(flashStepsForPasses(10_000_000, 512, 15), 3000, 'clamped down');
  assert.ok(Math.abs(flashPassesForSteps(50_897, 512, 994)! - 10) < 0.05);
  assert.equal(flashPassesForSteps(0, 512, 100), null);
});

test('derived budgets on scored corpora preserve music steps within the total step limits', () => {
  const prepared = { tokens: 64_358, hasTopK: true, hasAbc: true, songs: 13 };
  const recipe = resolveFlashRecipe({}, prepared);
  assert.equal(recipe.steps, 1571);
  assert.equal(recipe.steps - Math.floor(recipe.steps / recipe.scoreEvery!), 1257);
  assert.equal(recipe.saveEvery, flashSaveEveryFor(recipe.steps));
  assert.equal(resolveFlashRecipe({ scoreEvery: 0 }, prepared).steps, 1257);
  assert.equal(resolveFlashRecipe({ scoreEvery: 2 }, prepared).steps, 2514);
  assert.equal(resolveFlashRecipe({ steps: 1257 }, prepared).steps, 1257);
  assert.equal(resolveFlashRecipe({}, { ...prepared, tokens: 10_000 }).steps, 300);
  assert.equal(resolveFlashRecipe({}, { ...prepared, tokens: 130_000 }).steps, 3000);
});

test('every field is range checked; soft targets need the top-8 files; a hold-out cannot take every song', () => {
  assert.throws(() => resolveFlashRecipe({ rank: 0 }), /rank/);
  assert.throws(() => resolveFlashRecipe({ rank: 1.5 }), /rank/);
  assert.throws(() => resolveFlashRecipe({ learningRate: 1 }), /learningRate/);
  assert.throws(() => resolveFlashRecipe({ steps: '100' }), /steps/);
  assert.throws(() => resolveFlashRecipe({ steps: 100, saveEvery: 200 }), /saveEvery/);
  assert.throws(() => resolveFlashRecipe({ depth: 4 }), /depth/);
  assert.throws(() => resolveFlashRecipe({ targets: 'medium' }), /targets/);
  assert.throws(() => resolveFlashRecipe({ abcDropout: 1.5 }), /abcDropout/);
  assert.throws(() => resolveFlashRecipe({ scoreEvery: 1 }), /scoreEvery/);
  assert.equal(resolveFlashRecipe({ scoreEvery: 0 }).scoreEvery, 0, 'score steps can be off');
  assert.throws(() => resolveFlashRecipe({ targets: 'soft' }, { tokens: 1, hasTopK: false, songs: 3 }), /top-8/);
  assert.throws(() => resolveFlashRecipe({ holdout: 3 }, { tokens: 1, hasTopK: true, songs: 3 }), /holdout/);
  assert.equal(resolveFlashRecipe({ holdout: 2 }, { tokens: 1000, hasTopK: true, songs: 3 }).holdout, 2);
  assert.equal(resolveFlashRecipe({ holdout: 0 }).holdout, 0, 'hold-out 0 is the default and is allowed');
});

test('preview options default on, in the safe range, with a fixed seed', () => {
  assert.deepEqual(resolveFlashPreview(undefined), { enabled: true, parallel: true, baseline: true, adapterScale: 1, seed: 424242 });
  assert.equal(resolveFlashPreview({ songId: 'abc' }).songId, 'abc');
  assert.throws(() => resolveFlashPreview({ adapterScale: 3 }), /adapterScale/);
  assert.throws(() => resolveFlashPreview({ seed: -1 }), /seed/);
  assert.throws(() => resolveFlashPreview({ baseline: 'yes' }), /baseline/);
});

test('previews render beside training only on a card that holds both, else they pause it', () => {
  const on = { enabled: true, parallel: true };
  assert.equal(flashPreviewMode(on, FLASH_PARALLEL_PREVIEW_MIN_VRAM_MB), 'parallel');
  assert.equal(flashPreviewMode(on, 32 * 1024), 'parallel');
  assert.equal(flashPreviewMode(on, 24 * 1024), 'parallel', 'a 4090 holds training (7.9 GB) and a render (6.0 GB)');
  assert.equal(flashPreviewMode(on, 16 * 1024), 'pause');
  assert.equal(flashPreviewMode(on, null), 'pause', 'an unknown card is not trusted');
  assert.equal(flashPreviewMode({ enabled: true, parallel: false }, 32 * 1024), 'pause', 'the user asked for pausing');
  assert.equal(flashPreviewMode({ enabled: false, parallel: true }, 32 * 1024), 'off');
});

test('pause mode stops at every save but the last, so no rung is lost', () => {
  for (const [steps, every] of [[20, 10], [1000, 250], [1000, 300], [25, 25], [7, 3], [100, 1000 > 100 ? 100 : 1]] as const) {
    const saves = new Set<number>();
    for (let k = every; k < steps; k += every) saves.add(k);
    const paused: number[] = [];
    for (let from = 0, at = nextFlashPause(from, every, steps); at; from = at, at = nextFlashPause(from, every, steps)) paused.push(at);
    assert.deepEqual(paused, [...saves].sort((a, b) => a - b), `${steps}/${every}`);
  }
  assert.equal(nextFlashPause(250, 250, 1000), 500, 'resumed from a pause: the next save, not the same one');
  assert.equal(nextFlashPause(990, 250, 1000), 0, 'the last segment runs to done');
});

test('a resume may change steps and the save cadence and nothing else', () => {
  const stored = { ...FLASH_RECIPE_DEFAULTS, steps: 500, saveEvery: 100, rank: 16 };
  assert.deepEqual(resumeRecipe(stored, undefined), stored);
  assert.deepEqual(resumeRecipe(stored, { steps: 800, saveEvery: 200, rank: 64, learningRate: 1 }), { ...stored, steps: 800, saveEvery: 200 });
  assert.throws(() => resumeRecipe(stored, { saveEvery: 600 }), /saveEvery/);
  assert.throws(() => resumeRecipe(stored, { steps: 0 }), /steps/);
});

test('argv carries every recipe flag, soft targets, the resume state and the pause step', () => {
  const recipe = { ...FLASH_RECIPE_DEFAULTS, steps: 40, saveEvery: 20, targets: 'soft' as const, holdout: 2 };
  const args = buildFlashTrainArgs({ lm: 'lm.gguf', corpus: 'c', out: 'o', recipe, resumeState: 'o/state-step000020.bin', pauseAt: 30 });
  assert.equal(args[0], 'flash-lm-train');
  const at = (flag: string) => args[args.indexOf(flag) + 1];
  assert.deepEqual(['--lm', '--corpus', '--out', '--holdout', '--rank', '--alpha', '--lr', '--wd', '--warmup', '--steps', '--save-every', '--window', '--depth', '--seed', '--resume', '--pause-at']
    .map(at), ['lm.gguf', 'c', 'o', '2', '32', '32', '0.00008', '0', '25', '40', '20', '512', '2', '1', 'o/state-step000020.bin', '30']);
  assert.ok(args.includes('--soft'));
  const plain = buildFlashTrainArgs({ lm: 'l', corpus: 'c', out: 'o', recipe: FLASH_RECIPE_DEFAULTS });
  assert.ok(!plain.includes('--soft') && !plain.includes('--resume') && !plain.includes('--pause-at'));
  const scored = buildFlashTrainArgs({ lm: 'l', corpus: 'c', out: 'o', recipe: { ...FLASH_RECIPE_DEFAULTS, abcDropout: 0.25, scoreEvery: 0 } });
  assert.deepEqual(['--abc-dropout', '--score-every'].map(f => scored[scored.indexOf(f) + 1]), ['0.25', '0']);
  assert.deepEqual(['--abc-dropout', '--score-every'].map(f => plain[plain.indexOf(f) + 1]), ['0.5', '5']);
  // Recipes saved before ABC training keep their original settings on resume.
  const { abcDropout: _a, scoreEvery: _s, ...old } = FLASH_RECIPE_DEFAULTS;
  const resumed = buildFlashTrainArgs({ lm: 'l', corpus: 'c', out: 'o', recipe: old });
  assert.deepEqual(['--abc-dropout', '--score-every'].map(f => resumed[resumed.indexOf(f) + 1]), ['1', '0']);
  assert.deepEqual([FLASH_RECIPE_DEFAULTS.abcDropout, FLASH_RECIPE_DEFAULTS.scoreEvery], [0.5, 5]);
});

test('adapter recipes validate and reach both trainer commands', () => {
  const model = { lm: 'lm', dit: 'dit', corpus: 'corpus', out: 'out' };
  const { adapterType: _type, ...legacy } = FLASH_RECIPE_DEFAULTS;
  for (const [recipe, type, dim, factor] of [
    [legacy, 'lora', undefined, undefined],
    [resolveFlashRecipe({ adapterType: 'dora' }), 'dora', undefined, undefined],
    [resolveFlashRecipe({ adapterType: 'lokr' }), 'lokr', '32', '8'],
    [resolveFlashRecipe({ adapterType: 'lokr', lokrDim: 64, lokrFactor: -1 }), 'lokr', '64', '-1'],
  ] as const) {
    for (const argv of [buildFlashTrainArgs({ ...model, recipe }), buildFlashDitTrainArgs({ ...model, recipe })]) {
      const value = (flag: string) => argv.includes(flag) ? argv[argv.indexOf(flag) + 1] : undefined;
      assert.deepEqual(['--adapter-type', '--lokr-dim', '--lokr-factor'].map(value), [type, dim, factor]);
    }
  }
  assert.throws(() => resolveFlashRecipe({ adapterType: 'dora', alpha: 0 }), /alpha above 0/);
  assert.throws(() => resolveFlashRecipe({ adapterType: 'unknown' }), /adapterType/);
  assert.throws(() => resolveFlashRecipe({ adapterType: 'lokr', lokrDim: 0 }), /lokrDim/);
  assert.throws(() => resolveFlashRecipe({ adapterType: 'lokr', lokrFactor: 0 }), /lokrFactor/);
  const saved = resolveFlashRecipe({ adapterType: 'lokr', lokrDim: 48, lokrFactor: 4 });
  assert.deepEqual(resumeRecipe(saved, { adapterType: 'dora', lokrDim: 32, lokrFactor: 8 }), saved);
});

test('both Flash trainers receive the trigger as one argument when set', () => {
  const options = { dit: 'd', lm: 'l', corpus: 'c', out: 'o', recipe: FLASH_RECIPE_DEFAULTS };
  for (const build of [buildFlashTrainArgs, buildFlashDitTrainArgs]) {
    assert.equal(build(options).includes('--trigger'), false);
    const args = build({ ...options, trigger: 'a two-word phrase' });
    assert.equal(args[args.indexOf('--trigger') + 1], 'a two-word phrase');
  }
});

test('prepare argv keeps its defaults and can add model-written plans and latents independently', () => {
  const options = { dataset: 'd', out: 'o', mert: 'm', head: 'h' };
  const base = ['flash-prepare', '--dataset', 'd', '--out', 'o', '--mert', 'm', '--head', 'h'];
  const latent = { encoderId: 'encoder-v2', registry: 'registry.json', models: 'models' };
  const latentArgs = ['--latent-encoder', 'encoder-v2', '--model-registry', 'registry.json', '--models', 'models'];
  const planLm = 'model dir/flash/lm.gguf';
  assert.deepEqual(buildFlashPrepareArgs(options), base);
  assert.deepEqual(buildFlashPrepareArgs({ ...options, latent }), [...base, ...latentArgs]);
  assert.deepEqual(buildFlashPrepareArgs({ ...options, planLm }), [...base, '--plan-lm', planLm]);
  assert.deepEqual(buildFlashPrepareArgs({ ...options, latent, planLm }), [...base, ...latentArgs, '--plan-lm', planLm]);
  assert.deepEqual(buildFlashPrepareArgs({ ...options, latent: { ...latent, decoder: 'flash/dec.gguf' } }), [...base, ...latentArgs, '--decoder', 'flash/dec.gguf']);
});

test('a resume pins the previews to the run: only on/off and beside-or-pause can change', () => {
  const stored = resolveFlashPreview({ enabled: false, seed: 77, adapterScale: 0.8, songId: 'abc', baseline: false });
  const resumed = resumePreview(stored, { enabled: true, parallel: false, seed: 5, adapterScale: 2, songId: 'zzz', baseline: true });
  assert.equal(resumed.enabled, true);
  assert.equal(resumed.parallel, false);
  assert.equal(resumed.seed, 77);
  assert.equal(resumed.adapterScale, 0.8);
  assert.equal(resumed.songId, 'abc');
  assert.equal(resumed.baseline, false);
  assert.deepEqual(resumePreview(stored, undefined), stored);
  assert.throws(() => resumePreview(stored, { enabled: 'yes' }), /enabled/);
});

test('DiT trainer receives its models, recipe and resume boundary', () => {
  const args = buildFlashDitTrainArgs({ dit: 'dit.gguf', lm: 'lm.gguf', corpus: 'corpus', out: 'out', resumeState: 'out/state-step000250.bin', pauseAt: 500 });
  const value = (flag: string) => args[args.indexOf(flag) + 1];
  assert.equal(args[0], 'flash-dit-train');
  assert.deepEqual(['--dit', '--lm', '--corpus', '--out', '--rank', '--steps', '--save-every', '--resume', '--pause-at'].map(value),
    ['dit.gguf', 'lm.gguf', 'corpus', 'out', '16', '2000', '250', 'out/state-step000250.bin', '500']);
  const paired = buildFlashDitTrainArgs({ dit: 'd', lm: 'l', corpus: 'c', out: 'o', recipe: { steps: 1234, saveEvery: 100 } });
  const pairedValue = (flag: string) => paired[paired.indexOf(flag) + 1];
  assert.deepEqual(['--rank', '--steps', '--save-every'].map(pairedValue), ['16', '1234', '100']);
  assert.equal(pairedValue('--stats-every'), '10');
});

test('Flash trainers sample stats and preserve sparse diagnostics', () => {
  const args = buildFlashTrainArgs({ lm: 'l', corpus: 'c', out: 'o', recipe: FLASH_RECIPE_DEFAULTS });
  assert.equal(args[args.indexOf('--stats-every') + 1], '10');
  assert.deepEqual(flashStepStats({ grad_norm: 0, adapter_norm: 2, t: 0.3, prefix: 0, abc: false }),
    { grad_norm: 0, adapter_norm: 2, t: 0.3, prefix: 0, abc: false });
  assert.deepEqual(flashStepStats({ grad_norm: null, adapter_norm: NaN, t: '1', abc: 'false' }), {});
});
