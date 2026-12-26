// flashTrain.test.ts — recipe validation, step maths, the preview-mode decision, pause points and argv.
import assert from 'node:assert/strict';
import test from 'node:test';
import fs from 'node:fs';
import path from 'node:path';
import { FLASH_JOINT_PARALLEL_PREVIEW_MIN_VRAM_MB, FLASH_JOINT_TRAIN_MIN_VRAM_MB, flashJointTrainingFits, FLASH_PARALLEL_PREVIEW_MIN_VRAM_MB, FLASH_RECIPE_DEFAULTS, flashPassesForSteps, flashSaveEveryFor, flashStepsForPasses } from '../../contracts/flashTraining.js';
import {
  buildFlashDitTrainArgs, buildFlashPrepareArgs, buildFlashTrainArgs, chooseFlashPlanRung, flashPlanRecipe, flashTrainingLms, flashPreviewMode, flashStepStats, nextFlashPause, resolveFlashPreview, resolveFlashRecipe, resumePreview, resumeRecipe, flashJointDitResumeProblem,
} from './flashTrain.js';

test('Flash training lists installed LM files and prefers stock when present', () => {
  const models = fs.mkdtempSync(path.resolve('.test-flash-models-'));
  const flash = path.join(models, 'flash');
  const stock = 'flash-lm-bf16.gguf', stockQ8 = 'flash-lm-Q8_0.gguf', king = 'flash-lm-king-diverse-bf16.gguf';
  const kingQ8 = 'flash-lm-king-diverse-Q8_0.gguf';
  try {
    fs.mkdirSync(flash);
    const lm = path.join(flash, king);
    fs.writeFileSync(lm, '');
    fs.writeFileSync(path.join(flash, kingQ8), '');
    fs.mkdirSync(path.join(flash, 'flash-lm-king-balance-bf16.gguf'));
    fs.writeFileSync(path.join(flash, 'flash-dit-bf16.gguf'), '');
    assert.deepEqual(flashTrainingLms(models).map(m => m.filename), [king, kingQ8]);
    fs.writeFileSync(path.join(flash, stockQ8), '');
    assert.deepEqual(flashTrainingLms(models).map(m => m.filename), [stockQ8, king, kingQ8]);
    fs.writeFileSync(path.join(models, stock), '');
    assert.deepEqual(flashTrainingLms(models).map(m => m.filename), [stock, stockQ8, king, kingQ8]);
    const selected = flashTrainingLms(models).find(m => m.filename === king)!;
    const opts = { lm: selected.file, dit: 'dit', corpus: 'corpus', out: 'out', recipe: FLASH_RECIPE_DEFAULTS };
    for (const args of [buildFlashTrainArgs(opts), buildFlashDitTrainArgs(opts)]) {
      assert.equal(args[args.indexOf('--lm') + 1], lm);
    }
  } finally {
    fs.rmSync(models, { recursive: true, force: true });
  }
});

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
  assert.equal(resolveFlashRecipe({ holdout: 0 }).holdout, 0, 'hold-out 0 is allowed');
  assert.equal(resolveFlashRecipe({}).holdout, 1, 'one song is held out by default');
  assert.equal(resolveFlashRecipe({}, { tokens: 1000, hasTopK: true, songs: 13 }).holdout, 1);
  assert.equal(resolveFlashRecipe({}, { tokens: 1000, hasTopK: true, songs: 4 }).holdout, 0, 'a small album trains on every song by default');
});

test('Plan & score defaults to on for a dataset with a scored training song; an explicit off is kept', () => {
  const prepared = { tokens: 30_000, hasTopK: false, hasAbc: true, songs: 6 };
  const asked: Array<{ holdout: number; window: number }> = [];
  const scored = (n: number) => (r: { holdout: number; window: number }) => { asked.push(r); return n; };
  assert.deepEqual(resolveFlashRecipe({}, prepared, scored(5)).planScore, { enabled: true });
  assert.deepEqual(asked[0], { holdout: 1, window: 512 }, 'counted with the resolved hold-out and window');
  assert.deepEqual(resolveFlashRecipe({ planScore: { enabled: false } }, prepared, scored(5)).planScore, { enabled: false });
  assert.equal(resolveFlashRecipe({}, prepared, scored(0)).planScore, undefined, 'only the held-out song is scored');
  assert.equal(resolveFlashRecipe({}, { ...prepared, hasAbc: false }, scored(5)).planScore, undefined, 'no ABC scores: off');
  assert.equal(resolveFlashRecipe({}, prepared).planScore, undefined, 'nothing to count: off, as before');
});

test('Plan & score budgets whole scores without changing the music recipe', () => {
  const prepared = { tokens: 30_000, hasTopK: false, hasAbc: true, songs: 4 };
  const legacy = resolveFlashRecipe({}, prepared);
  assert.equal(legacy.planScore, undefined);
  const { planScore, ...music } = resolveFlashRecipe({ planScore: { enabled: true } }, prepared);
  assert.deepEqual(music, legacy);
  assert.deepEqual(planScore, { enabled: true });
  assert.throws(() => resolveFlashRecipe({ planScore }, { ...prepared, hasAbc: false }), /ABC scores/);
  assert.throws(() => resolveFlashRecipe({ planScore: { enabled: 'yes' } }, prepared), /must be true or false/);
  assert.equal(resumeRecipe(legacy, { planScore }).planScore, undefined);
  const plan = flashPlanRecipe(3, music);
  assert.equal(plan.steps - Math.floor(plan.steps / 4), 60);
  assert.equal(plan.saveEvery, 50);
  assert.equal(plan.rank, 32);
  assert.equal(plan.learningRate, 8e-5);
  const opts = { lm: 'lm.gguf', corpus: 'corpus', out: 'phase' };
  const planArgs = buildFlashTrainArgs({ ...opts, recipe: plan, planScore: true });
  assert.deepEqual(planArgs.slice(-5), ['--score-only', '--score-window', '8192', '--plan-every', '4']);
  const musicArgs = buildFlashTrainArgs({ ...opts, recipe: { ...music, planScore } });
  assert.deepEqual(musicArgs, buildFlashTrainArgs({ ...opts, recipe: legacy }));
});

test('preview options default on, in the safe range, with a fixed seed', () => {
  assert.deepEqual(resolveFlashPreview(undefined), { enabled: true, parallel: true, baseline: true, adapterScale: 1, seed: 424242 });
  assert.equal(resolveFlashPreview({ songId: 'abc' }).songId, 'abc');
  assert.equal(resolveFlashPreview({ lyricsSource: 'dataset' }).lyricsSource, 'dataset');
  assert.throws(() => resolveFlashPreview({ lyricsSource: 'lyric-studio' }), /lyricsSource/);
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

test('joint training and joint parallel previews have separate VRAM floors', () => {
  const on = { enabled: true, parallel: true };
  assert.equal(flashJointTrainingFits(null), false);
  assert.equal(flashJointTrainingFits(FLASH_JOINT_TRAIN_MIN_VRAM_MB - 1), false);
  assert.equal(flashJointTrainingFits(FLASH_JOINT_TRAIN_MIN_VRAM_MB), true);
  assert.equal(flashJointTrainingFits(16_380), false); // a 16 GB card stays independent
  assert.equal(flashJointTrainingFits(24_563), true); // a 24 GB card as it reports itself
  assert.equal(flashPreviewMode(on, FLASH_JOINT_PARALLEL_PREVIEW_MIN_VRAM_MB - 1, 'together'), 'pause');
  assert.equal(flashPreviewMode(on, FLASH_JOINT_PARALLEL_PREVIEW_MIN_VRAM_MB, 'together'), 'parallel');
  assert.equal(flashPreviewMode({ ...on, parallel: false }, Infinity, 'together'), 'pause');
  assert.equal(flashPreviewMode(on, Infinity, 'independent'), 'pause');
  assert.equal(flashPreviewMode({ ...on, enabled: false }, Infinity, 'together'), 'off');
  // Target mode pauses a joint run at every save to read the DiT's loss, so its previews pause too (HOTSTEP-1759).
  assert.equal(flashPreviewMode(on, Infinity, 'together', { stopOn: 'target' }), 'pause');
  assert.equal(flashPreviewMode(on, Infinity, undefined, { stopOn: 'target' }), 'parallel');
  assert.equal(flashPreviewMode(on, Infinity, undefined, { stopOn: 'target', scoreStop: true }), 'pause', 'the score test pauses at every save');
  assert.equal(flashPreviewMode(on, Infinity, 'together', { stopOn: 'budget' }), 'parallel');
  assert.equal(flashPreviewMode({ ...on, enabled: false }, Infinity, 'together', { stopOn: 'target' }), 'off');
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

test('stopOn defaults to budget and a resume keeps the recorded mode', () => {
  assert.equal(resolveFlashRecipe({}).stopOn, 'budget');
  const target = resolveFlashRecipe({ stopOn: 'target' });
  assert.equal(target.stopOn, 'target');
  assert.equal(flashPlanRecipe(10, target).stopOn, 'target');
  assert.equal(resumeRecipe(target, { stopOn: 'budget' }).stopOn, 'target');
  assert.throws(() => resolveFlashRecipe({ stopOn: 'loss' }), /stopOn/);
  assert.throws(() => resolveFlashRecipe({ stopOn: null }), /stopOn/);
  assert.equal(target.scoreStop, true, 'the score stop is on in target mode');
  assert.equal(resolveFlashRecipe({ stopOn: 'target', scoreStop: false }).scoreStop, false);
  assert.equal('scoreStop' in resolveFlashRecipe({ scoreStop: true }), false, 'a fixed budget has no stop');
  assert.throws(() => resolveFlashRecipe({ stopOn: 'target', scoreStop: 1 }), /scoreStop/);
  // The DiT stops with the LM: on for new runs, never added to an old one, and a resume may change it.
  assert.equal(target.ditScoreStop, true);
  assert.equal(resolveFlashRecipe({ stopOn: 'target', ditScoreStop: false }).ditScoreStop, false);
  assert.equal('ditScoreStop' in resolveFlashRecipe({ stopOn: 'target', scoreStop: false }), false, 'nothing to stop with');
  assert.throws(() => resolveFlashRecipe({ stopOn: 'target', ditScoreStop: 1 }), /ditScoreStop/);
  const { ditScoreStop: _d, ...old } = target;
  assert.deepEqual(resumeRecipe(old, {}), old);
  assert.equal(resumeRecipe(old, { ditScoreStop: true }).ditScoreStop, true);
  assert.equal(resumeRecipe(target, { ditScoreStop: false }).ditScoreStop, false);
  assert.throws(() => resumeRecipe(target, { ditScoreStop: 'no' }), /ditScoreStop/);
});

test('history dropout applies only to Music, alone or together with the DiT', () => {
  for (const historyDropout of [-0.1, 1, 1.1, NaN, Infinity, '0.5', null]) {
    assert.throws(() => resolveFlashRecipe({ historyDropout }), /historyDropout/);
  }
  assert.equal(resolveFlashRecipe({ historyDropout: 0.9999 }).historyDropout, 0.9999);
  const recipe = resolveFlashRecipe({ historyDropout: 0.5 });
  const opts = { lm: 'lm', dit: 'dit', corpus: 'c', out: 'o', recipe };
  const flag = '--history-dropout';
  for (const jointDit of [undefined, { model: 'dit', out: 'd' }]) {
    const args = buildFlashTrainArgs({ ...opts, jointDit });
    assert.equal(args[args.indexOf(flag) + 1], '0.5');
  }
  assert.equal(buildFlashTrainArgs({ ...opts, planScore: true }).includes(flag), false);
  assert.equal(buildFlashDitTrainArgs(opts).includes(flag), false);
});

test('resume keeps the saved history dropout and an older state resumes with it off', () => {
  const saved = resolveFlashRecipe({ historyDropout: 0.25 });
  const { historyDropout: _dropout, ...old } = saved;
  assert.equal(resolveFlashRecipe({}).historyDropout, 0);
  assert.equal(resumeRecipe(saved, { historyDropout: 0 }).historyDropout, 0.25);
  const recipe = resumeRecipe(old, { historyDropout: 0.5 });
  assert.equal(recipe.historyDropout, 0);
  const args = buildFlashTrainArgs({ lm: 'lm', corpus: 'c', out: 'o', recipe, resumeState: 'state.bin' });
  assert.equal(args.includes('--history-dropout'), false);
});

test('a recipe without stopOn builds the original trainer argv byte for byte', () => {
  const { stopOn: _stopOn, ...legacy } = FLASH_RECIPE_DEFAULTS;
  const options = { lm: 'lm.gguf', corpus: 'corpus', out: 'run', recipe: legacy };
  const budget = [
    'flash-lm-train', '--lm', 'lm.gguf', '--corpus', 'corpus', '--out', 'run',
    '--holdout', '1', '--rank', '32', '--alpha', '32', '--lr', '0.00008', '--wd', '0',
    '--warmup', '25', '--steps', '1000', '--save-every', '250', '--window', '512', '--depth', '2', '--seed', '1',
    '--abc-dropout', '0.5', '--score-every', '5', '--stats-every', '10', '--adapter-type', 'lora',
  ];
  const pause = ['--pause-at', '250'];
  const jointDit = { model: 'dit.gguf', out: 'dit run' };
  for (const recipe of [legacy, resolveFlashRecipe({}), resolveFlashRecipe({ stopOn: 'budget' })]) {
    assert.deepEqual(buildFlashTrainArgs({ ...options, recipe }), budget);
    assert.deepEqual(buildFlashTrainArgs({ ...options, recipe, pauseAt: 250 }), [...budget, ...pause]);
    assert.deepEqual(buildFlashTrainArgs({ ...options, recipe, jointDit, pauseAt: 250 }),
      [...budget, '--dit', 'dit.gguf', '--dit-out', 'dit run', ...pause]);
    assert.deepEqual(buildFlashTrainArgs({ ...options, recipe, planScore: true }),
      [...budget, '--score-only', '--score-window', '8192', '--plan-every', '4']);
  }
});

test('the Plan & score target confirms a knee with two subsequent saves', () => {
  const rung = (step: number, score: number, se = 0.06, guard = 30, eligible = true) => ({ step, score, se, guard, eligible });
  const knee = [rung(50, 0.5), rung(100, 0.51), rung(150, 0.505)];
  assert.equal(chooseFlashPlanRung(knee.slice(0, 2), 300), undefined);
  assert.equal(chooseFlashPlanRung(knee, 300), 50);
  const noise = [rung(50, 0.4), rung(100, 0.408), rung(150, 0.7), rung(200, 0.65), rung(250, 0.68)];
  assert.equal(chooseFlashPlanRung(noise.slice(0, 4), 300), undefined, 'a higher peak resets confirmation');
  assert.equal(chooseFlashPlanRung(noise, 300), 150);
  const invalid = [knee[0], rung(100, 0.505, 0.06, 30, false), knee[2]];
  assert.equal(chooseFlashPlanRung(invalid, 300), undefined, 'a failed plan or tempo gate cannot confirm');
  const rising = [rung(50, 0.10, 0.03), rung(100, 0.11, 0.03), rung(150, 0.12, 0.03)];
  assert.equal(chooseFlashPlanRung(rising, 300), undefined, 'rising scores inside one SE still exceed the gain margin');
  assert.equal(chooseFlashPlanRung(rising, 150), 150, 'the budget is the hard ceiling');
  assert.equal(chooseFlashPlanRung(knee.slice(0, 2), 100), 100, 'an unconfirmed candidate loses to the budget rung');
  for (const se of [null, NaN, Infinity]) {
    const badSe = [knee[0], { ...knee[1], se }, knee[2]];
    assert.equal(chooseFlashPlanRung(badSe, 300), undefined, 'a rung with no finite paired SE cannot confirm');
    assert.equal(chooseFlashPlanRung([{ ...knee[0], se }, ...knee.slice(1), rung(200, 0.505)], 300), 100,
      'a rung with no finite paired SE cannot become a candidate');
  }
  assert.equal(chooseFlashPlanRung([...knee.slice(0, 2), rung(150, 1, 0.06, 31)], 300), 100, 'the guard caps at the previous safe rung');
  assert.equal(chooseFlashPlanRung([rung(50, 1, 0.06, 31)], 300), 0, 'a first-save guard keeps base');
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

test('new LoKr runs train the DiT at alpha = dim in both modes; LoRA, DoRA and older LoKr runs keep 16', () => {
  const model = { lm: 'lm', dit: 'dit', corpus: 'corpus', out: 'out' };
  const at = (args: string[], flag: string) => args.includes(flag) ? args[args.indexOf(flag) + 1] : undefined;
  const alphas = (recipe: Parameters<typeof buildFlashTrainArgs>[0]['recipe']) => ({
    independent: at(buildFlashDitTrainArgs({ ...model, recipe }), '--alpha'),
    joint: at(buildFlashTrainArgs({ ...model, recipe, jointDit: { model: 'dit', out: 'd' } }), '--dit-alpha'),
    musicOnly: at(buildFlashTrainArgs({ ...model, recipe }), '--dit-alpha'),
  });
  const lokr = resolveFlashRecipe({ adapterType: 'lokr', lokrDim: 128, lokrFactor: 4, alpha: 64 });
  assert.deepEqual(alphas(lokr), { independent: '128', joint: '128', musicOnly: undefined });
  for (const adapterType of ['lora', 'dora']) {
    const recipe = resolveFlashRecipe({ adapterType, rank: 64, alpha: 64 });
    assert.equal('ditAlpha' in recipe, false);
    assert.deepEqual(alphas(recipe), { independent: '16', joint: undefined, musicOnly: undefined });
  }
  // The DiT state is tied to its alpha: a resume keeps the stored one, and a run from before the field trained at 16.
  assert.deepEqual(alphas(resumeRecipe(lokr, { steps: 2000, ditAlpha: 16 })), alphas(lokr));
  const { ditAlpha: _alpha, ...older } = lokr;
  const resumed = resumeRecipe(older, { steps: 2000, ditAlpha: 128 });
  assert.equal('ditAlpha' in resumed, false);
  assert.deepEqual(alphas(resumed), { independent: '16', joint: undefined, musicOnly: undefined });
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

test('joint argv starts both models and resumes both at the same pause boundary', () => {
  const opts = { lm: 'lm.gguf', corpus: 'corpus', out: 'lm run', recipe: FLASH_RECIPE_DEFAULTS };
  const jointDit = { model: 'dit model.gguf', out: 'dit run' };
  const fresh = buildFlashTrainArgs({ ...opts, jointDit });
  assert.deepEqual(fresh.slice(-4), ['--dit', 'dit model.gguf', '--dit-out', 'dit run']);
  assert.equal(fresh.includes('--dit-resume'), false);
  assert.equal(buildFlashTrainArgs(opts).includes('--dit'), false);
  const resumed = buildFlashTrainArgs({ ...opts, resumeState: 'lm run/state-step000020.bin', pauseAt: 40,
    jointDit: { ...jointDit, resumeState: 'dit run/state-step000020.bin' } });
  assert.deepEqual(resumed.slice(-10), ['--resume', 'lm run/state-step000020.bin', '--dit', 'dit model.gguf', '--dit-out', 'dit run',
    '--dit-resume', 'dit run/state-step000020.bin', '--pause-at', '40']);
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

test('the DiT step count and save interval are optional, bounded by the LM steps and absent by default', () => {
  assert.equal('ditSteps' in resolveFlashRecipe({ steps: 1000 }), false);
  assert.equal('ditSaveEvery' in resolveFlashRecipe({ steps: 1000 }), false);
  assert.equal('ditSteps' in resolveFlashRecipe({ steps: 1000, ditSteps: 1000 }), false, 'equal to steps is the default');
  const own = resolveFlashRecipe({ steps: 2000, saveEvery: 250, ditSteps: 600, ditSaveEvery: 100 });
  assert.equal(own.ditSteps, 600);
  assert.equal(own.ditSaveEvery, 100);
  assert.throws(() => resolveFlashRecipe({ steps: 500, ditSteps: 501 }), /ditSteps/);
  assert.throws(() => resolveFlashRecipe({ steps: 500, ditSteps: 100, ditSaveEvery: 101 }), /ditSaveEvery/);
  assert.throws(() => resolveFlashRecipe({ steps: 500, ditSteps: 0 }), /ditSteps/);
});

test('the joint argv adds --dit-steps only when the DiT stops before the LM', () => {
  const opts = { lm: 'lm.gguf', corpus: 'corpus', out: 'lm run' };
  const jointDit = { model: 'dit.gguf', out: 'dit run', resumeState: 'dit run/state-step000500.bin' };
  const full = resolveFlashRecipe({ steps: 2000, saveEvery: 250 });
  assert.equal(buildFlashTrainArgs({ ...opts, recipe: full, jointDit }).includes('--dit-steps'), false);
  const early = buildFlashTrainArgs({ ...opts, recipe: { ...full, ditSteps: 700 }, jointDit, pauseAt: 750 });
  assert.deepEqual(early.slice(-6), ['--dit-resume', 'dit run/state-step000500.bin', '--dit-steps', '700', '--pause-at', '750']);
  assert.equal(buildFlashTrainArgs({ ...opts, recipe: { ...full, ditSteps: 700 } }).includes('--dit-steps'), false, 'no DiT, no flag');
});

test('a resume may lower, raise or clear the DiT step count and save interval', () => {
  const stored = resolveFlashRecipe({ steps: 2000, saveEvery: 250, ditSteps: 800, ditSaveEvery: 200 });
  assert.equal(resumeRecipe(stored, undefined).ditSteps, 800);
  assert.equal(resumeRecipe(stored, { ditSteps: 500 }).ditSteps, 500);
  assert.equal(resumeRecipe(stored, { ditSteps: 500 }).ditSaveEvery, 200);
  assert.equal('ditSteps' in resumeRecipe(stored, { ditSteps: null } as never), false);
  assert.throws(() => resumeRecipe(stored, { steps: 700 }), /ditSteps/, 'the LM steps cannot fall below the DiT steps');
  assert.equal('ditSteps' in resumeRecipe(resolveFlashRecipe({ steps: 1000 }), { steps: 1500 }), false);
  // A target-mode stop is not written into the recipe: the budget and save interval stay as asked, and the stop caps them in the runner.
  const unset = { ...resolveFlashRecipe({ steps: 2000, stopOn: 'target' }), ditSaveEvery: 1600 };
  assert.deepEqual(resumeRecipe(unset, undefined), unset, 'a DiT save interval above the stop is still a valid resume');
});

test('a joint resume may lower the DiT stop, but a stopped DiT cannot start again', () => {
  const states = [250, 500, 700];
  assert.equal(flashJointDitResumeProblem(1000, 500, states), undefined, 'DiT and LM at one step');
  assert.equal(flashJointDitResumeProblem(300, 500, states), undefined, 'a lower stop than the DiT has reached');
  assert.equal(flashJointDitResumeProblem(700, 750, states), undefined, 'the DiT stopped at 700 and still does');
  assert.equal(flashJointDitResumeProblem(500, 750, states), undefined, 'a lower stop after it stopped');
  assert.match(flashJointDitResumeProblem(900, 750, states)!, /stopped at step 700/);
  assert.match(flashJointDitResumeProblem(900, 100, states)!, /no saved state/);
});

test('independent DiT stage args take the DiT step count and its own save interval', () => {
  const r = resolveFlashRecipe({ steps: 2000, saveEvery: 250, ditSteps: 600, ditSaveEvery: 100 });
  const args = buildFlashDitTrainArgs({ dit: 'd', lm: 'l', corpus: 'c', out: 'o', recipe: { ...r, steps: r.ditSteps!, saveEvery: r.ditSaveEvery ?? r.saveEvery } });
  const value = (flag: string) => args[args.indexOf(flag) + 1];
  assert.deepEqual(['--steps', '--save-every'].map(value), ['600', '100']);
});

test('a joint DiT stop off the save cadence is a pause point of its own', () => {
  assert.equal(nextFlashPause(20, 10, 40, 25), 25);
  assert.equal(nextFlashPause(25, 10, 40, 25), 30, 'past the stop, the cadence again');
  assert.equal(nextFlashPause(0, 10, 40, 5), 5);
  assert.equal(nextFlashPause(20, 10, 40, 30), 30, 'a stop on the cadence is the same save');
  assert.equal(nextFlashPause(20, 10, 40, 40), 30, 'a stop at the last step adds nothing');
  assert.equal(nextFlashPause(20, 10, 40), 30);
});
