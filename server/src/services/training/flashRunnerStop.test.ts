// flashRunnerStop.test.ts — where the two models stop once the score test stops the LM, and what a resume does then.
// The whole runner runs against a stand-in trainer that writes the files the real one does. Marks are planted, so no
// engine is needed. Every run here has 60 steps, a save every 10, and by default loses the score from step 20 on.
import assert from 'node:assert/strict';
import cp from 'node:child_process';
import { EventEmitter } from 'node:events';
import fs from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import os from 'node:os';
import path from 'node:path';
import { PassThrough } from 'node:stream';
import test, { after, type TestContext } from 'node:test';
import type { FlashDitMode, FlashRecipe } from '../../contracts/flashTraining.js';
import type { TrainingJob } from './labelingQueue.js';

const root = fs.mkdtempSync(path.join(os.tmpdir(), 'flash-stop-'));
process.env.DATA_DIR = path.join(root, 'library');
process.env.TRAINING_DIR = path.join(root, 'training');
process.env.ACESTEPCPP_ADAPTERS = path.join(root, 'adapters');
const realSpawn = cp.spawn;
cp.spawn = fakeSpawn as never;
// Whisper binds execFile on import. Stand in for both transcribers without running either binary.
const realExecFile = cp.execFile;
const transcripts: Array<string | null> = [];
const heard: Array<{ audio: string; language: string }> = [];
cp.execFile = ((exe: string, args: string[], options: object, done: (err: Error | null, stdout: string, stderr: string) => void) => {
  const arg = (flag: string) => args[args.indexOf(flag) + 1];
  if (args[0] === 'yue2-sheet') {
    const file = arg('--manifest');
    const sheet = JSON.parse(fs.readFileSync(file, 'utf8'));
    for (const source of sheet.sources) source.abc = sung;
    fs.writeFileSync(file, JSON.stringify(sheet));
  } else if (exe === whisperExe) {
    const wav = arg('-f');
    heard.push({ audio: fs.readFileSync(wav, 'utf8'), language: arg('--language') });
    const text = transcripts.shift();
    if (text == null) return done(new Error('fixture failure'), '', '');
    fs.writeFileSync(wav + '.json', JSON.stringify({ transcription: text.split(' ').map(text => ({ text })) }));
  } else return realExecFile(exe, args, options, done);
  done(null, '', '');
}) as typeof cp.execFile;
const whisperExe = path.join(root, 'bin', 'fixture-whisper');
syncBuiltinESMExports();
const { config } = await import('../../config.js');
config.whisper.exe = whisperExe;
config.whisper.modelsDir = path.join(root, 'whisper');
config.aceServer.exe = path.join(root, 'bin', 'no-engine-here');
config.aceServer.models = path.join(root, 'models');
const { initDb, getDb, closeDb } = await import('../../db/database.js');
const { FLASH_PREVIEW_DEFAULTS } = await import('../../contracts/flashTraining.js');
const queue = await import('./labelingQueue.js');
const runs = await import('./flashRuns.js');
const train = await import('./flashTrain.js');
const { runFlashTrainJob } = await import('./flashRunner.js');

const touch = (file: string, body = 'x') => { fs.mkdirSync(path.dirname(file), { recursive: true }); fs.writeFileSync(file, body); };
initDb();
getDb().prepare('INSERT INTO training_datasets (id, slug, name, source_dir) VALUES (?, ?, ?, ?)').run('ds', 'album', 'An album', root);
touch(path.join(train.flashCorpusDir('album'), 'manifest.jsonl'), '{}\n');
for (const file of ['flash-lm-bf16.gguf', 'flash-dit-bf16.gguf', 'sheetsage2-f16.gguf']) touch(path.join(root, 'models', file));
touch(path.join(root, 'bin', process.platform === 'win32' ? 'ace-train.exe' : 'ace-train'));
after(() => { cp.spawn = realSpawn; cp.execFile = realExecFile; syncBuiltinESMExports(); closeDb(); fs.rmSync(root, { recursive: true, force: true }); });

// ── the stand-in trainer ─────────────────────────────────────────────────

let job: TrainingJob;
/** What the trainers ran since the last start: `both 0-10`, `lm 30-40`, `dit 30-60`. */
let trained: string[] = [];
/** The first step whose planted marks lose the score. */
let losesFrom = 20;
/** Called at each step: a place to press Stop. */
let during: ((who: string, step: number) => void) | undefined;

function fakeSpawn(_exe: string, args: string[]) {
  const child = Object.assign(new EventEmitter(), { stdout: new PassThrough(), stderr: new PassThrough(), exitCode: null, signalCode: null });
  void fakeTrainer(args, event => child.stdout.write(JSON.stringify(event) + '\n')).then(code => {
    child.stdout.on('end', () => setImmediate(() => child.emit('close', code, null)));
    child.stdout.end(); child.stderr.end();
  }, err => child.emit('error', err));
  return child;
}

async function fakeTrainer(args: string[], say: (event: object) => void): Promise<number> {
  const opt = (name: string) => args.includes(name) ? args[args.indexOf(name) + 1] : undefined;
  const stepOf = (file?: string) => file ? Number(/(\d+)\.bin$/.exec(file)![1]) : 0;
  const out = opt('--out')!, ditOut = opt('--dit-out'), steps = Number(opt('--steps')), end = Number(opt('--pause-at') ?? steps);
  const who = args[0] === 'flash-dit-train' ? 'dit' : ditOut ? 'both' : 'lm', from = stepOf(opt('--resume')), ditSteps = Number(opt('--dit-steps') ?? steps);
  if (ditOut) assert.equal(stepOf(opt('--dit-resume')), Math.min(from, ditSteps), 'the pair resumes from one step');
  fs.mkdirSync(out, { recursive: true });
  say({ stage: 'load', step: from, total: steps, songs: 3, device: 'CPU' });
  while (job.phase !== 'training' && job.phase !== 'music-training') await new Promise(resolve => setTimeout(resolve, 1));
  const manifest = who !== 'dit' && job.phase === 'training' ? runs.readFlashManifest(out) : null;
  if (manifest && !manifest.preview.enabled && !manifest.follow) {
    const mark = (step: number) => [1, 2].map(seed => ({ seed, vocal: step < losesFrom ? 0.95 : 0.3, late: 0.3, instruments: 0.9 }));
    runs.patchFlashManifest(out, { follow: { songs: [{ seed: 1, abc: 'X:1' }, { seed: 2, abc: 'X:1' }],
      readings: Object.fromEntries([0, 10, 20, 30, 40, 50, 60].map(step => [step, mark(step)])) } });
  }
  const save = (step: number) => {
    for (const [dir, at] of [[out, step], ...(ditOut ? [[ditOut, Math.min(step, ditSteps)] as const] : [])] as Array<[string, number]>) {
      touch(train.flashAdapterFile(dir, at)); touch(train.flashStateFile(dir, at));
    }
    say({ stage: 'checkpoint', step, adapter: train.flashAdapterFile(out, step), ...(ditOut ? { dit_adapter: train.flashAdapterFile(ditOut, Math.min(step, ditSteps)) } : {}) });
  };
  for (let step = from + 1; step <= end; step++) {
    during?.(who, step);
    if (fs.existsSync(path.join(out, 'STOP'))) {
      fs.rmSync(path.join(out, 'STOP')); save(step); trained.push(`${who} ${from}-${step}`);
      say({ stage: 'cancelled', step, resume: train.flashStateFile(out, step) });
      return 130;
    }
    if (step % Number(opt('--save-every')) === 0 || step === end) save(step);
  }
  trained.push(`${who} ${from}-${end}`);
  say(end < steps ? { stage: 'paused', step: end, resume: train.flashStateFile(out, end) } : { stage: 'done', step: end });
  return 0;
}

// ── starting a run as the route does ─────────────────────────────────────

const preview = { ...FLASH_PREVIEW_DEFAULTS, enabled: false };
const abc = (voice: string) => `X:1\nM:4/4\nL:1/8\nQ:1/4=120\nV: Vocal\nV: Ins\nK:C\nV: Vocal\n${voice}|\nV: Ins\nC8|\n`;
const silent = abc('Z3'), sung = abc('C8|D8|E8');

const lm = 'flash-lm-bf16.gguf';
const previewRun = (run: string) => ({ version: 1, run, datasetId: 'ds', datasetSlug: 'album', datasetName: 'An album', createdAt: 1, lm,
  recipe: train.resolveFlashRecipe({ steps: 20, saveEvery: 10 }), preview: { ...FLASH_PREVIEW_DEFAULTS, baseline: false },
  previewPrompt: { songId: 'x', title: 'Track', caption: 'c', lyrics: '[Verse]\nWords' }, previewMode: 'parallel' } as const);

async function previewEngine(t: TestContext, write = (seed: number) => seed === 424242 || seed === 424243 ? silent : sung, language?: string) {
  const { setEngineReady } = await import('../../engineState.js');
  const { _setEvictionBackends } = await import('../generation/residency.js');
  const { flashBackend } = await import('../backends/flash/index.js');
  t.mock.method(flashBackend, 'models', async () => ({ buckets: { lm: [lm] }, defaults: { lm } }));
  setEngineReady(true, 'fixture');
  _setEvictionBackends(() => []);
  t.after(() => { setEngineReady(false, ''); _setEvictionBackends(null); });
  const requests: Array<{ seed: number; cases?: Array<{ seed: number }>; score_only?: boolean; score?: string; dit_lora?: string; plan_lora?: string; lora_plan_scale?: number }> = [];
  t.mock.method(globalThis, 'fetch', async (url: string, init?: RequestInit) => {
    const u = new URL(url);
    if (u.pathname === '/flash/synth') {
      requests.push(JSON.parse(String(init?.body)));
      return Response.json({ job_id: String(requests.length) });
    }
    if (u.searchParams.has('result')) return new Response('RIFF');
    const req = requests[Number(u.searchParams.get('id')) - 1];
    if (req.cases) return Response.json({ status: 'done', flash_plan: { cases: req.cases.map(({ seed }) => ({ abc: write(seed), language })) } });
    return Response.json({ status: 'done', abc: req.score ?? write(req.seed), flash_plan: { language } });
  });
  return requests;
}

/** Every score the engine was asked for, in order. One job can hold several. */
const scoreSeeds = (requests: Awaited<ReturnType<typeof previewEngine>>) =>
  requests.filter(r => r.score_only).flatMap(r => r.cases?.map(c => c.seed) ?? [r.seed]);

test('Whisper scores the same takes as the note test, preserving preview metadata and the mark on failure', async t => {
  const requests = await previewEngine(t, () => sung, 'fr');
  const { checkFlashStep } = await import('./flashFollowCheck.js');
  const { listFlashPreviews, saveFlashTake } = await import('./flashPreview.js');
  const { flashLadder } = await import('./flashLadder.js');
  const run = 'album-words', dir = train.flashRunDir(run), manifest = previewRun(run);
  touch(train.flashAdapterFile(dir, 10));
  runs.writeFlashManifest(dir, { ...manifest, preview: { ...manifest.preview, seed: 1 },
    previewPrompt: { ...manifest.previewPrompt, lyrics: '[Verse]\nOne two three' } });
  saveFlashTake(dir, { wav: Buffer.from('saved'), record: { id: 'fixed', step: 10, base: false, file: '', seconds: 1,
    seed: 1, caption: 'c', ms: 1, ts: 1, extra: false, endedOnItsOwn: true, abc: sung } });
  touch(config.whisper.exe);
  fs.chmodSync(config.whisper.exe, 0o755);
  const model = path.join(config.whisper.modelsDir, 'ggml-base.bin');
  touch(model);
  t.after(() => fs.unlinkSync(model));
  transcripts.push('one two three', 'one two three', 'one four three', null);
  for (const step of [0, 10]) await checkFlashStep(run, step, new AbortController().signal, () => {});
  assert.deepEqual(requests.filter(r => !r.score_only).map(r => r.seed), [1, 2, 2]);
  assert.deepEqual(heard, ['RIFF', 'RIFF', 'saved', 'RIFF'].map(audio => ({ audio, language: 'fr' })));
  assert.equal(listFlashPreviews(dir)[0].abc, sung);
  const result = flashLadder('ds', run).follow!;
  assert.deepEqual(result.base.map(s => s.words), [{ right: 3, total: 3 }, { right: 3, total: 3 }]);
  assert.deepEqual(result.steps[0].songs.map(s => s.words), [{ right: 2, total: 3 }, 'failed']);
  assert.equal(result.steps[0].mark, 'follows');
});

test('parallel DiT previews play the first checked song, including a replacement for a silent seed', async t => {
  const requests = await previewEngine(t);
  const { listFlashPreviews } = await import('./flashPreview.js');
  const run = 'album-preview', runDir = train.flashRunDir(run);
  const manifest = { ...previewRun(run), dit: { encoderId: 'e', mode: 'together', state: 'pending' } };
  await go({ run, runDir, resume: false, manifest, previewMode: 'parallel' });
  const takes = listFlashPreviews(train.flashDitRunDir(run));
  assert.deepEqual(takes.map(p => p.seed), [1424275, 1424275]);
  const follow = runs.readFlashManifest(runDir)!.follow!;
  assert.deepEqual(follow.songs, [{ seed: 1424275, abc: sung }, { seed: 1424276, abc: sung }]);
  // Both first attempts together, then four rewrites a song.
  const rewrites = (seed: number) => [1, 2, 3, 4].map(k => seed + k * 1_000_033);
  assert.deepEqual(scoreSeeds(requests), [424242, 424243, ...rewrites(424242), ...rewrites(424243)]);
  assert.ok(requests.filter(r => !r.score_only).every(r => r.score === sung && r.dit_lora && r.lora_plan_scale === 0));
  const marks = follow.songs.map(({ seed }) => ({ seed, vocal: 0.94, instruments: 0.9, late: null }));
  runs.patchFlashManifest(runDir, { follow: { ...follow, readings: { 0: marks, 10: marks } } });
  const { flashLadder } = await import('./flashLadder.js');
  const [matching] = flashLadder('ds', run).previews;
  assert.ok(!matching.noVocalNotes && !matching.differentTestSong);
});

test('paused independent DiT previews use the settled Plan adapter and its checked score', async t => {
  const requests = await previewEngine(t);
  const { testHooks } = await import('../aceEngineProcess.js');
  const { aceClient } = await import('../aceClient.js');
  // A pause restarts the engine. The fixture has no PID and never opens a port.
  t.mock.method(testHooks, 'spawn', () => Object.assign(new EventEmitter(), { exitCode: null, signalCode: null }));
  t.mock.method(testHooks, 'listGpus', () => []);
  t.mock.method(aceClient, 'isReachable', async () => true);
  const fixture = path.join(root, 'bin', 'no-engine-here');
  touch(fixture);
  t.after(() => fs.unlinkSync(fixture));
  const run = 'album-paused', runDir = train.flashRunDir(run);
  const plan = train.flashAdapterFile(path.join(runDir, 'plan'), 20);
  touch(plan);
  const base = previewRun(run);
  const manifest = { ...base, previewMode: 'pause', dit: { encoderId: 'e', mode: 'independent', state: 'pending' },
    phases: { plan: { recipe: base.recipe, checkpointStep: 20 }, music: { steps: 20 } } } as const;
  runs.writeFlashManifest(runDir, manifest);
  await go({ run, runDir, resume: true, manifest, previewMode: 'pause' });
  assert.ok(requests.every(r => r.plan_lora === plan));
  assert.deepEqual(requests.filter(r => !r.score_only).map(r => [r.seed, r.score, !!r.dit_lora]),
    [[1424275, sung, true], [1424275, sung, true]]);
});

test('a resume keeps the old DiT rung score even when the marks came from other songs', async t => {
  const requests = await previewEngine(t);
  const { saveFlashTake, listFlashPreviews } = await import('./flashPreview.js');
  const { flashLadder } = await import('./flashLadder.js');
  const run = 'album-resume', runDir = train.flashRunDir(run), ditDir = train.flashDitRunDir(run);
  const songs = [424242, 424243].map(seed => ({ seed, abc: sung }));
  const marks = songs.map(({ seed }) => ({ seed, vocal: 0.94, instruments: 0.9, late: null }));
  const follow = { songs, readings: { 0: marks, 10: marks } };
  const manifest = { ...previewRun(run), follow, dit: { encoderId: 'e', mode: 'together', state: 'pending' } } as const;
  for (const dir of [runDir, ditDir]) { touch(train.flashAdapterFile(dir, 10)); touch(train.flashStateFile(dir, 10)); }
  runs.writeFlashManifest(runDir, manifest);
  saveFlashTake(ditDir, { wav: Buffer.from('RIFF'), record: { id: 'old', step: 10, base: false, file: '', seconds: 1,
    seed: 424242, caption: 'c', ms: 1, ts: 1, extra: false, endedOnItsOwn: true, abc: silent } });
  await go({ run, runDir, resume: true, manifest, previewMode: 'parallel' });
  assert.deepEqual(requests.map(r => [r.seed, r.score]), [[424242, silent]]);
  assert.equal(listFlashPreviews(ditDir)[1].abc, silent);
  assert.deepEqual(runs.readFlashManifest(runDir)!.follow, follow);
  const [old, fresh] = flashLadder('ds', run).previews;
  assert.ok(old.noVocalNotes && old.differentTestSong && !('abc' in old));
  assert.ok(fresh.noVocalNotes && !fresh.differentTestSong, 'no mark yet');
});

test('Review retries a silent extra take and accepts instruments alone for a tag-only prompt', async t => {
  let tries = 0;
  const requests = await previewEngine(t, () => ++tries === 2 ? sung : silent);
  const { renderFlashLadderTake } = await import('./flashLadder.js');
  const { saveFlashTake } = await import('./flashPreview.js');
  const run = 'album-review', dir = train.flashRunDir(run), manifest = previewRun(run);
  touch(train.flashAdapterFile(dir, 10));
  runs.writeFlashManifest(dir, manifest);
  saveFlashTake(dir, { wav: Buffer.from('RIFF'), record: { id: 'fixed', step: 10, base: false, file: '', seconds: 1,
    seed: 1424275, caption: 'c', ms: 1, ts: 1, extra: false, endedOnItsOwn: true, abc: sung } });
  const [extra] = await renderFlashLadderTake('ds', run, 10);
  assert.equal(requests.length, 3);
  assert.equal(extra.seed, requests[0].seed + 1_000_033);
  assert.ok(extra.extra && requests[2].seed === extra.seed && requests[2].score === sung);
  runs.patchFlashManifest(dir, { previewPrompt: { ...manifest.previewPrompt, lyrics: '[Instrumental]' } });
  const [instrumental] = await renderFlashLadderTake('ds', run, 10);
  assert.equal(tries, 3);
  assert.equal(requests.at(-1)?.score, silent);
  assert.ok(instrumental.hasScore && !instrumental.noVocalNotes);
});

test('the guard warns and keeps the best score when all attempts fail', async t => {
  const late = abc('Z21|C8|D8|E8');
  await previewEngine(t, seed => seed === 1424275 ? late : silent);
  const { guardedFlashSong } = await import('./flashFollowCheck.js');
  const manifest = previewRun('album-fallback'), warnings: string[] = [];
  const chosen = await guardedFlashSong(manifest, manifest.previewPrompt, undefined, new AbortController().signal,
    (level, text) => { if (level === 'warn') warnings.push(text); }, 424242);
  assert.deepEqual(chosen, { seed: 1424275, abc: late });
  assert.match(warnings.at(-1)!, /Every attempt failed.*1424275/);
});

test('without SheetSage2 the rung still plays the fallback, but silent songs cannot judge sung lyrics', async t => {
  const sheet = path.join(root, 'models', 'sheetsage2-f16.gguf');
  fs.unlinkSync(sheet);
  t.after(() => touch(sheet));
  const requests = await previewEngine(t, () => silent);
  const { checkFlashStep, flashFollowProblem } = await import('./flashFollowCheck.js');
  const run = 'album-no-sheet', runDir = train.flashRunDir(run);
  const manifest = { ...previewRun(run), recipe: train.resolveFlashRecipe({ steps: 10, saveEvery: 10, stopOn: 'target', scoreStop: false }) };
  assert.equal(flashFollowProblem(lm), 'transcriber');
  await go({ run, runDir, resume: false, manifest, previewMode: 'parallel' });
  assert.equal(scoreSeeds(requests).length, 20);
  assert.equal(requests.at(-1)?.score, silent);
  await assert.rejects(checkFlashStep(run, 0, new AbortController().signal, () => {}), /Neither saved score has singing/);
  assert.deepEqual(runs.readFlashManifest(runDir)!.follow?.readings, {});
});

async function go(opts: Record<string, unknown>) {
  trained = [];
  job = queue.createJob('flash-train', 'ds', [], { previewMode: 'off', ...opts });
  await runFlashTrainJob(job);
  during = undefined;
  assert.equal(job.error, null);
}
let count = 0;
async function start(ditMode: FlashDitMode, recipe: Record<string, unknown> = {}, old = false): Promise<string> {
  const run = `album-${++count}`;
  const full: FlashRecipe = train.resolveFlashRecipe({ steps: 60, saveEvery: 10, stopOn: 'target', ...recipe });
  if (old) delete full.ditScoreStop;
  await go({ run, runDir: train.flashRunDir(run), resume: false, manifest: { version: 1, run, datasetId: 'ds', datasetSlug: 'album', datasetName: 'An album',
    createdAt: count, recipe: full, preview, previewMode: 'off', lm: 'flash-lm-bf16.gguf', dit: { encoderId: 'e', mode: ditMode, state: 'pending' } } });
  return run;
}
async function resume(run: string, asked: Record<string, unknown> = {}) {
  const { manifest, dir } = runs.readFlashRun(run)!;
  await go({ run, runDir: dir, resume: true, manifest: { ...manifest, recipe: train.resumeRecipe(manifest.recipe, asked) } });
}
function state(run: string) {
  const info = runs.readFlashRun(run)!, { lmStop, dit } = info.manifest, summary = runs.flashRunSummary(info, false);
  return { state: summary.state, resumable: summary.resumable, lmStop, withLm: dit!.withLm, alone: dit!.alone,
    lm: info.steps.at(-1), dit: runs.flashAdapterSteps(train.flashDitRunDir(run)).at(-1) };
}
const TO_30 = { together: ['both 0-10', 'both 10-20', 'both 20-30'], independent: ['lm 0-10', 'dit 0-10', 'lm 10-20', 'dit 10-20', 'lm 20-30', 'dit 20-30'] };
const ON_FROM_30 = { together: ['both 30-40', 'both 40-50', 'both 50-60'], independent: ['lm 30-40', 'dit 30-40', 'lm 40-50', 'dit 40-50', 'lm 50-60', 'dit 50-60'] };
const DIT_FROM_30 = ['dit 30-40', 'dit 40-50', 'dit 50-60'];
const STOPPED = { state: 'finished', resumable: true, lmStop: 30, withLm: 30, alone: undefined, lm: 30, dit: 30 };
const BOTH_DONE = { state: 'finished', resumable: false, lmStop: undefined, withLm: undefined, alone: undefined, lm: 60, dit: 60 };
const DIT_DONE = { state: 'finished', resumable: true, lmStop: 30, withLm: undefined, alone: 60, lm: 30, dit: 60 };

for (const mode of ['together', 'independent'] as const) {
  test(`${mode}: the DiT stops with the LM, and a resume trains both on, or with the option off finishes the DiT`, async () => {
    const on = await start(mode);
    assert.deepEqual(trained, TO_30[mode], 'no stage after the stop');
    assert.deepEqual(state(on), STOPPED);
    assert.deepEqual(runs.flashRunSummary(runs.readFlashRun(on)!, false).target?.dit, { budget: 60, curve: [], withLm: 30 });
    await resume(on);
    assert.deepEqual(trained, ON_FROM_30[mode]);
    assert.deepEqual(state(on), BOTH_DONE);

    const off = await start(mode);
    await resume(off, { ditScoreStop: false });
    assert.deepEqual(trained, DIT_FROM_30);
    assert.deepEqual(state(off), DIT_DONE);
    // The next resume is the old one: the LM alone, whatever the option says.
    await resume(off, { ditScoreStop: true });
    assert.deepEqual(trained, ['lm 30-60']);
    assert.deepEqual(state(off), { ...DIT_DONE, resumable: false, lmStop: undefined, lm: 60 });
  });

  test(`${mode}: off, or on a run from before the option, the DiT trains on by itself`, async () => {
    for (const run of [await start(mode, { ditScoreStop: false }), await start(mode, {}, true)]) assert.deepEqual(state(run), DIT_DONE);
    // An old run stopped by hand before the score test had spoken keeps the old rule when resumed.
    during = (who, step) => { if (who !== 'dit' && step === 25) queue.cancelJob(job.id); };
    const old = await start(mode, {}, true);
    await resume(old);
    assert.deepEqual(state(old), DIT_DONE);
  });

  test(`${mode}: a DiT that was done before the stop, and an LM that keeps the score, are left alone`, async () => {
    const early = await start(mode, { ditSteps: 20 });
    assert.deepEqual(state(early), { ...STOPPED, withLm: undefined, dit: 20 });
    losesFrom = 99;
    try { assert.deepEqual(state(await start(mode)), BOTH_DONE); } finally { losesFrom = 20; }
  });

  test(`${mode}: resumes after the user's own Stop`, async () => {
    // Between two saves, before the score test has spoken.
    during = (who, step) => { if (who !== 'dit' && step === 25) queue.cancelJob(job.id); };
    const run = await start(mode);
    assert.deepEqual(state(run), { ...STOPPED, state: 'stopped', lmStop: undefined, withLm: undefined, lm: 25, dit: mode === 'together' ? 25 : 20 });
    await resume(run);
    assert.deepEqual(state(run), STOPPED);
    // Finishing the DiT, stopped before it has trained a step: both can still train on.
    const off = resume(run, { ditScoreStop: false });
    assert.equal(job.phase, 'engine-stop');
    queue.cancelJob(job.id);
    await off;
    assert.deepEqual(trained, []);
    assert.deepEqual(state(run), { ...STOPPED, state: 'stopped' });
    // Stopped once it is past the LM: only the DiT can go on, also with the option back on.
    during = (who, step) => { if (who === 'dit' && step === 45) queue.cancelJob(job.id); };
    await resume(run, { ditScoreStop: false });
    assert.deepEqual(state(run), { ...STOPPED, state: 'stopped', withLm: undefined, dit: 45 });
    await resume(run, { ditScoreStop: true });
    assert.deepEqual(trained, ['dit 45-50', 'dit 50-60']);
    assert.deepEqual(state(run), DIT_DONE);
  });
}
