import assert from 'node:assert/strict';
import cp from 'node:child_process';
import { EventEmitter, once } from 'node:events';
import fs from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import type { AddressInfo } from 'node:net';
import path from 'node:path';
import { PassThrough } from 'node:stream';
import test, { after } from 'node:test';
import express from 'express';
import { FLASH_DEFAULT_LATENT_ENCODER, FLASH_PREVIEW_DEFAULTS, FLASH_RECIPE_DEFAULTS, FLASH_RERANK_STRENGTH } from '../../contracts/flashTraining.js';

const root = fs.mkdtempSync(path.resolve('.test-flash-start-'));
process.env.DATA_DIR = path.join(root, 'library');
process.env.TRAINING_DIR = path.join(root, 'training');
process.env.ACESTEPCPP_ADAPTERS = path.join(root, 'adapters');
const realSpawn = cp.spawn;
const realExecFileSync = cp.execFileSync;
cp.execFileSync = ((file: string, args: string[], options: object) => file === 'nvidia-smi'
  ? '0, GPU-fixture, Fixture, 32768' : realExecFileSync(file, args, options)) as typeof cp.execFileSync;
cp.spawn = spawnTrainer as never;
syncBuiltinESMExports();

const { config } = await import('../../config.js');
config.data.dir = path.join(root, 'library');
config.aceServer.exe = path.join(root, 'bin', 'no-engine-here');
config.aceServer.models = path.join(root, 'models');
const { initDb, getDb, closeDb } = await import('../../db/database.js');
const { flashBackend } = await import('../../services/backends/flash/index.js');
flashBackend.models = async () => ({ buckets: {}, defaults: { lm: 'flash-lm-bf16.gguf' } });
const { buildSamples } = await import('../../services/training/datasetScan.js');
const { getDataset } = await import('../../services/training/datasetsRepo.js');
const { readAbcSidecar } = await import('../../services/training/abcSidecar.js');
const { readFlashRun, writeFlashManifest } = await import('../../services/training/flashRuns.js');
const { flashPrepared, writeFlashDatasetJson, writeFlashSource } = await import('../../services/training/flashPrepare.js');
const { flashAdapterFile, flashCorpusDir, flashRunDir, flashStateFile } = await import('../../services/training/flashTrain.js');
const queue = await import('../../services/training/labelingQueue.js');
const { mountFlashTrainingRoutes } = await import('./flash.js');

const touch = (file: string, text = 'fixture') => {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, text);
};
const model = (file: string) => path.join(config.aceServer.models, file);
const sheetModel = model('sheetsage2-f16.gguf');
for (const file of ['flash/flash-lm-bf16.gguf', 'flash/flash-dit-bf16.gguf', 'flash/flash-token-head-f16.gguf',
  'flash/flash-decoder-f16.gguf', 'flash/flash-latent-encoder-ms2-f16.gguf', 'yue2-tok-f16.gguf']) touch(model(file));
touch(sheetModel);
touch(path.join(root, 'bin', process.platform === 'win32' ? 'ace-train.exe' : 'ace-train'));
touch(path.join(root, 'bin', 'ggml-cuda.dll'));

initDb();
const app = express();
const router = express.Router();
mountFlashTrainingRoutes(router);
app.use(express.json(), router);
const http = app.listen(0, '127.0.0.1');
await once(http, 'listening');
const url = `http://127.0.0.1:${(http.address() as AddressInfo).port}/datasets`;
after(async () => {
  await new Promise<void>(resolve => http.close(() => resolve()));
  cp.spawn = realSpawn;
  cp.execFileSync = realExecFileSync;
  syncBuiltinESMExports();
  closeDb();
  fs.rmSync(root, { recursive: true, force: true });
});

const ABC = 'X:1\nK:C\nC D E F|';
const calls: string[] = [];
let noScores = false;
let failTrack = '';
let sheetCrash = false;
let stopAfterFirst = false;
let stopRerank = false;
let sheetTargets: string[] = [];
let scoresAtRerank = 0;

function spawnTrainer(exe: string, args: string[], options: Parameters<typeof cp.spawn>[2]) {
  if (exe === config.aceServer.exe) throw new Error('The fixture does not launch the engine');
  if (!/^ace-train(?:\.exe)?$/.test(path.basename(exe))) return realSpawn(exe, args, options);
  const child = Object.assign(new EventEmitter(), { stdout: new PassThrough(), stderr: new PassThrough(), exitCode: null, signalCode: null });
  setImmediate(() => {
    try {
      const arg = (flag: string) => args[args.indexOf(flag) + 1];
      const out = arg('--out');
      const steps = Number(arg('--steps'));
      const say = (event: object | string) => child.stdout.write((typeof event === 'string' ? event : JSON.stringify(event)) + '\n');
      if (args[0] === 'yue2-sheet') {
        calls.push('scores');
        if (sheetCrash) {
          child.stderr.write('[yue2-sheet] FATAL cannot load the model\n');
          child.stdout.end(); child.stderr.end();
          setImmediate(() => child.emit('close', 1, null));
          return;
        }
        const file = arg('--manifest');
        const manifest = JSON.parse(fs.readFileSync(file, 'utf8'));
        sheetTargets = manifest.sources.map((row: { name: string }) => row.name);
        for (const [i, row] of manifest.sources.entries()) {
          if (noScores || row.name === failTrack) row.abc_error = 'fixture could not transcribe';
          else row.abc = ABC;
          fs.writeFileSync(file, JSON.stringify(manifest));
          say(`[yue2-sheet] ${i + 1}/${manifest.sources.length} ${noScores ? 'FAIL' : 'ok'} track`);
          if (stopAfterFirst) {
            const job = queue.listJobs().find(job => job.status === 'running')!;
            queue.cancelJob(job.id);
            break;
          }
        }
      } else if (args[0] === 'flash-prepare') {
        calls.push('prepare');
        assert.equal(arg('--plan-lm'), model('flash/flash-lm-bf16.gguf'));
        const { samples } = JSON.parse(fs.readFileSync(path.join(arg('--dataset'), 'dataset.json'), 'utf8'));
        const encoder = args.includes('--latent-encoder') ? arg('--latent-encoder') : undefined;
        writeCorpus(out, samples, encoder);
        say('[flash-prepare] a01 81920 tokens');
      } else if (args[0] === 'flash-rerank') {
        calls.push('rerank');
        assert.deepEqual([arg('--lm'), arg('--strength')], [model('flash/flash-lm-bf16.gguf'), String(FLASH_RERANK_STRENGTH)]);
        assert.equal((options!.env as NodeJS.ProcessEnv).NVIDIA_TF32_OVERRIDE, undefined, 'only MERT and the head run with TF32 off');
        const file = path.join(arg('--corpus'), 'manifest.jsonl');
        const rows = fs.readFileSync(file, 'utf8').trim().split('\n').map(line => JSON.parse(line));
        scoresAtRerank = rows.filter(row => row.abc).length;
        say('[flash-rerank] a01 500/81920 (song 1 of 1)');
        if (stopRerank) queue.cancelJob(queue.listJobs().find(job => job.status === 'running')!.id);
        else fs.writeFileSync(file, rows.map(row => JSON.stringify({ ...row, rerank: Number(arg('--strength')) }) + '\n').join(''));
      } else {
        const plan = args.includes('--score-only');
        calls.push(plan ? 'plan' : 'music');
        for (const dir of [out, ...(args.includes('--dit-out') ? [arg('--dit-out')] : [])]) {
          touch(flashAdapterFile(dir, steps));
          touch(flashStateFile(dir, steps));
        }
        say({ stage: 'load', step: 0, total: steps, songs: 1, device: 'CPU' });
        say({ stage: 'done', step: steps });
      }
      child.stdout.end(); child.stderr.end();
      setImmediate(() => child.emit('close', 0, null));
    } catch (err) {
      child.emit('error', err);
    }
  });
  return child;
}

function writeCorpus(dir: string, samples: Array<{ audio_path: string; abc?: string }>, encoder?: string, rerank?: number) {
  const rows = samples.map((sample, i) => ({ id: `a0${i + 1}`, audio: sample.audio_path, n_tokens: 81920,
    abc: sample.abc, rerank, ...(encoder ? { latent_encoder: encoder, latents: `${i}.npy` } : {}) }));
  touch(path.join(dir, 'manifest.jsonl'), rows.map(row => JSON.stringify(row)).join('\n') + '\n');
  touch(path.join(dir, 'original-tokens.npy'));
  if (encoder) rows.forEach((_, i) => touch(path.join(dir, `${i}.npy`)));
}

async function fixture(id: string, options: { prepared?: boolean; encoder?: string; tracks?: number; stale?: boolean; scored?: boolean; rerank?: number } = {}) {
  const dir = path.join(root, id);
  for (let i = 0; i < (options.tracks ?? 1); i++) {
    const wav = Buffer.alloc(44 + 4096);
    wav.write('RIFF', 0); wav.writeUInt32LE(wav.length - 8, 4); wav.write('WAVEfmt ', 8);
    wav.writeUInt32LE(16, 16); wav.writeUInt16LE(1, 20); wav.writeUInt16LE(1, 22);
    wav.writeUInt32LE(8000, 24); wav.writeUInt32LE(16000, 28); wav.writeUInt16LE(2, 32); wav.writeUInt16LE(16, 34);
    wav.write('data', 36); wav.writeUInt32LE(wav.length - 44, 40);
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(path.join(dir, `track${i}.wav`), wav);
    touch(path.join(dir, `track${i}.txt`), 'caption: Fixture caption');
    if (options.scored) touch(path.join(dir, `track${i}.abc`), ABC);
  }
  getDb().prepare('INSERT INTO training_datasets (id, slug, name, source_dir) VALUES (?, ?, ?, ?)').run(id, id, id, dir);
  const ds = getDataset(id)!;
  const samples = await buildSamples(ds);
  assert.equal(samples.length, options.tracks ?? 1);
  if (options.prepared) {
    const { source, file } = writeFlashDatasetJson(ds.slug, samples);
    writeCorpus(flashCorpusDir(id), JSON.parse(fs.readFileSync(file, 'utf8')).samples, options.encoder, options.rerank);
    writeFlashSource(id, source);
    if (options.stale) touch(path.join(dir, 'track0.txt'), 'caption: Edited caption');
  }
  return { status: async () => flashPrepared(id, await buildSamples(ds)), dir };
}

const post = (id: string, body: Record<string, unknown>) =>
  fetch(`${url}/${id}/flash-train`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });
/** Re-ranking off: these start from a corpus without it. The tests at the end turn it on. */
const request = { recipe: { steps: 10, holdout: 0, rerank: false, planScore: { enabled: true } }, preview: { enabled: false } };
async function train(id: string, body: Record<string, unknown> = request) {
  calls.length = 0;
  const response = await post(id, body);
  const result = await response.json() as { jobId: string; run: string; error?: string };
  assert.equal(response.status, 202, result.error);
  for (let n = 0; n < 500; n++) {
    const job = queue.getJob(result.jobId) ?? queue.listJobs().find(job => job.id === result.jobId);
    if (job && !['queued', 'running'].includes(job.status) && !queue.trainersExiting().includes(job.id)) return { ...result, job };
    await new Promise(resolve => setTimeout(resolve, 10));
  }
  throw new Error('Training job did not settle');
}

test('Start adds scores to the current tokens and latents, then trains the requested phases', async () => {
  const id = 'scores-only';
  const { status } = await fixture(id, { prepared: true, encoder: 'existing' });
  const tokenFile = path.join(flashCorpusDir(id), 'original-tokens.npy');
  const before = fs.statSync(tokenFile).mtimeMs;
  const { run, job } = await train(id);
  assert.equal(job.status, 'done', job.error ?? undefined);
  assert.deepEqual(calls, ['scores', 'plan', 'music']);
  assert.equal(fs.statSync(tokenFile).mtimeMs, before);
  assert.deepEqual([(await status())?.hasAbc, (await status())?.stale, (await status())?.latentEncoderId], [true, false, 'existing']);
  assert.equal(readFlashRun(run)?.manifest.recipe.steps, 10);
});

test('a batch item with an unscored corpus runs the same score and training phases', async () => {
  const id = 'batch-scores';
  await fixture(id, { prepared: true });
  const { run, job } = await train(id, { recipe: { steps: 10, rerank: false }, preview: { enabled: false }, batchPrepare: {} });
  assert.equal(job.status, 'done', job.error ?? undefined);
  assert.deepEqual(calls, ['scores', 'plan', 'music']);
  assert.equal(readFlashRun(run)?.manifest.recipe.planScore?.enabled, true);
});

test('an API request with no Plan & score setting retains the corpus-based default', async () => {
  for (const scored of [false, true]) {
    const id = `api-default-${scored}`;
    await fixture(id, { prepared: true, scored });
    const { run, job } = await train(id, { recipe: { steps: 10, rerank: false }, preview: { enabled: false } });
    assert.equal(job.status, 'done', job.error ?? undefined);
    assert.deepEqual(calls, scored ? ['plan', 'music'] : ['music']);
    assert.equal(readFlashRun(run)?.manifest.recipe.planScore?.enabled, scored ? true : undefined);
  }
});

test('batch fallback covers missing SheetSage2 and an unusable transcription; opt-out skips it', async () => {
  const body = { ...request, batchPrepare: {} };
  for (const id of ['uninstalled', 'unusable', 'opt-out']) {
    await fixture(id, { prepared: true });
    if (id === 'uninstalled') fs.unlinkSync(sheetModel);
    noScores = id === 'unusable';
    try {
      if (id !== 'opt-out') {
        const single = await post(id, request);
        if (id === 'uninstalled') assert.match((await single.json() as { error: string }).error, /Install SheetSage2/);
        else {
          const started = await single.json() as { jobId: string };
          for (let n = 0; queue.trainersExiting().includes(started.jobId) || queue.getJob(started.jobId)?.status !== 'failed'; n++) {
            assert.ok(n < 500, 'the single run should fail before Music');
            await new Promise(resolve => setTimeout(resolve, 10));
          }
          assert.match(queue.getJob(started.jobId)?.error ?? '', /No usable ABC scores/);
        }
      }
      const { run, job } = await train(id, id === 'opt-out' ? { ...body, recipe: { steps: 10, rerank: false, planScore: { enabled: false } } } : body);
      assert.equal(job.status, 'done', job.error ?? undefined);
      assert.deepEqual(calls, id === 'unusable' ? ['scores', 'music'] : ['music']);
      assert.equal(readFlashRun(run)?.manifest.recipe.planScore?.enabled, false);
      if (id !== 'opt-out') {
        assert.ok(queue.getJob(job.id)?.events.some(e => e.type === 'log' && /Training without Plan & score/.test(e.message)));
      }
    } finally {
      noScores = false;
      touch(sheetModel);
    }
  }
});

test('Stop keeps partial scores and the current corpus; Start transcribes the remaining tracks', async () => {
  const id = 'partial';
  const { dir, status } = await fixture(id, { prepared: true, tracks: 2 });
  stopAfterFirst = true;
  try {
    const { job } = await train(id);
    assert.equal(job.status, 'cancelled');
    assert.deepEqual(calls, ['scores']);
    assert.ok(readAbcSidecar(path.join(dir, 'track0.wav')));
    assert.deepEqual([(await status())?.scoredSongs, (await status())?.stale, (await status())?.scoresPending], [1, false, true]);
  } finally { stopAfterFirst = false; }
  const { job } = await train(id);
  assert.equal(job.status, 'done', job.error ?? undefined);
  assert.deepEqual(sheetTargets, ['track1.wav']);
  assert.deepEqual([(await status())?.scoredSongs, (await status())?.scoresPending], [2, undefined]);
});

test('new single runs prepare an absent, stale or latent-free corpus with the default encoder', async () => {
  for (const [id, options] of [['raw', {}], ['stale', { prepared: true, stale: true }], ['no-latents', { prepared: true }]] as const) {
    const { status } = await fixture(id, options);
    const { run, job } = await train(id, { ...request, recipe: { rerank: false, planScore: { enabled: true } }, passPreset: 'fast',
      trainDit: true, ditMode: 'together' });
    assert.equal(job.status, 'done', job.error ?? undefined);
    assert.ok(calls.includes('prepare'));
    assert.deepEqual(calls.slice(-2), ['plan', 'music']);
    assert.equal((await status())?.latentEncoderId, FLASH_DEFAULT_LATENT_ENCODER);
    assert.equal(readFlashRun(run)?.manifest.recipe.steps, 1000);
  }
});

test('a resume with missing latents is refused without preparing', async () => {
  const id = 'resume';
  await fixture(id, { prepared: true, scored: true });
  const run = 'resume-fixture';
  const dir = flashRunDir(run);
  touch(flashStateFile(dir, 1)); touch(flashAdapterFile(dir, 1));
  writeFlashManifest(dir, { version: 1, run, datasetId: id, datasetSlug: id, datasetName: id, createdAt: 1, lm: 'flash-lm-bf16.gguf',
    recipe: { ...FLASH_RECIPE_DEFAULTS, rerank: false }, preview: FLASH_PREVIEW_DEFAULTS, previewMode: 'off', dit: { encoderId: 'existing', state: 'pending' } });
  calls.length = 0;
  const response = await post(id, { resumeRun: run });
  assert.equal(response.status, 409);
  assert.match((await response.json() as { error: string }).error, /latents changed/);
  assert.deepEqual(calls, []);
});

const reranked = { ...request, recipe: { ...request.recipe, rerank: undefined } };

test('a new run re-ranks the tokens by default, after the scores are in, and rebuilds a corpus made the other way', async () => {
  const id = 'rerank';
  const { status } = await fixture(id, { prepared: true, tracks: 2 });
  const first = await train(id, reranked);
  assert.equal(first.job.status, 'done', first.job.error ?? undefined);
  assert.deepEqual([...calls].sort(), ['music', 'plan', 'prepare', 'rerank', 'scores']);
  assert.deepEqual(calls.slice(-3), ['rerank', 'plan', 'music']);
  assert.equal(scoresAtRerank, 2);
  assert.equal(readFlashRun(first.run)?.manifest.recipe.rerank, true);
  // Run names count in seconds: clear each run so the next can start in the same one.
  const clear = (run: string) => fs.rmSync(flashRunDir(run), { recursive: true });
  clear(first.run);
  assert.deepEqual([(await status())?.rerank, (await status())?.stale], [FLASH_RERANK_STRENGTH, false]);
  clear((await train(id, reranked)).run);
  assert.deepEqual(calls, ['plan', 'music'], 'the corpus is current');
  const off = await train(id);
  assert.deepEqual(calls, ['prepare', 'plan', 'music']);
  assert.equal(readFlashRun(off.run)?.manifest.recipe.rerank, false);
  assert.equal((await status())?.rerank, undefined);
});

test('turning Plan & score on writes the scores a corpus was made without, and asks for each song only once', async () => {
  const id = 'plan-later';
  const { dir, status } = await fixture(id, { tracks: 3 });
  touch(path.join(dir, 'track0.abc'), ABC);
  const off = { ...reranked, recipe: { ...reranked.recipe, planScore: { enabled: false } } };
  const start = async (body: Record<string, unknown>) => {
    const { run, job } = await train(id, body);
    assert.equal(job.status, 'done', job.error ?? undefined);
    fs.rmSync(flashRunDir(run), { recursive: true });
    return [...calls];
  };
  assert.deepEqual(await start(off), ['prepare', 'rerank', 'music']);
  assert.deepEqual([(await status())?.scoredSongs, (await status())?.scoresPending], [1, true]);
  assert.deepEqual(await start(off), ['music'], 'without Plan & score the missing scores are no reason to prepare');
  // Nothing can write the scores: train on the one there is, and do not prepare for nothing.
  fs.unlinkSync(sheetModel);
  try { assert.deepEqual(await start(reranked), ['plan', 'music']); } finally { touch(sheetModel); }
  failTrack = 'track1.wav';
  try { assert.deepEqual((await start(reranked)).sort(), ['music', 'plan', 'prepare', 'rerank', 'scores']); } finally { failTrack = ''; }
  assert.deepEqual([sheetTargets, scoresAtRerank], [['track1.wav', 'track2.wav'], 2]);
  assert.deepEqual([(await status())?.scoredSongs, (await status())?.scoresPending, (await status())?.stale], [2, undefined, false]);
  assert.deepEqual(await start(reranked), ['plan', 'music'], 'a song that could not be transcribed is not tried on every start');
});

test('scores that a crashed SheetSage2 never tried are written by the next Start', async () => {
  for (const rerank of [undefined, false]) {
    const id = `sheet-crash-${rerank}`;
    const { dir, status } = await fixture(id, { tracks: 2 });
    touch(path.join(dir, 'track0.abc'), ABC);
    const start = async (enabled: boolean) => {
      const { run, job } = await train(id, { ...request, recipe: { ...request.recipe, rerank, planScore: { enabled } } });
      assert.equal(job.status, 'done', job.error ?? undefined);
      fs.rmSync(flashRunDir(run), { recursive: true });
      return [...calls].sort();
    };
    const wrote = rerank === false ? ['music', 'plan', 'scores'] : ['music', 'plan', 'prepare', 'rerank', 'scores'];
    const counts = async () => [(await status())?.scoredSongs, (await status())?.scoresPending, (await status())?.stale];
    sheetCrash = true;
    try {
      // The first Start prepares the dataset; the second finds a corpus that only lacks the score.
      assert.deepEqual(await start(true), [...new Set([...wrote, 'prepare'])].sort());
      assert.deepEqual(await counts(), [1, true, false]);
      assert.deepEqual(await start(true), wrote);
      assert.deepEqual(await counts(), [1, true, false]);
    } finally { sheetCrash = false; }
    assert.deepEqual(await start(true), wrote);
    assert.deepEqual([sheetTargets, await counts()], [['track1.wav'], [2, undefined, false]]);
    assert.deepEqual(await start(true), ['music', 'plan']);
  }
});

test('a corpus made without SheetSage2 gets its scores once it is installed', async () => {
  const id = 'sheet-later';
  const { dir, status } = await fixture(id, { tracks: 2 });
  touch(path.join(dir, 'track0.abc'), ABC);
  fs.unlinkSync(sheetModel);
  try {
    const { run, job } = await train(id, reranked);
    assert.equal(job.status, 'done', job.error ?? undefined);
    assert.deepEqual(calls, ['prepare', 'rerank', 'plan', 'music']);
    assert.equal((await status())?.scoresPending, true);
    fs.rmSync(flashRunDir(run), { recursive: true });
  } finally { touch(sheetModel); }
  await train(id, reranked);
  assert.deepEqual([...calls].sort(), ['music', 'plan', 'prepare', 'rerank', 'scores']);
  assert.deepEqual([(await status())?.scoredSongs, (await status())?.scoresPending], [2, undefined]);
});

test('Stop during re-ranking keeps the corpus that was there', async () => {
  const id = 'rerank-stop';
  const { status } = await fixture(id, { prepared: true, scored: true });
  const before = await status();
  stopRerank = true;
  try {
    const { job } = await train(id, reranked);
    assert.equal(job.status, 'cancelled');
    assert.deepEqual(calls, ['prepare', 'rerank']);
    assert.deepEqual(await status(), before);
    assert.deepEqual(fs.readdirSync(path.join(flashCorpusDir(id), '..')).filter(name => name.startsWith('flash-prepare-')), []);
  } finally { stopRerank = false; }
});

test('scores that a stopped pass wrote are not added to a re-ranked corpus', async () => {
  const id = 'rerank-pending';
  const { status } = await fixture(id, { prepared: true, tracks: 2, rerank: FLASH_RERANK_STRENGTH });
  stopAfterFirst = true;
  try {
    assert.equal((await train(id, reranked)).job.status, 'cancelled');
  } finally { stopAfterFirst = false; }
  assert.deepEqual([(await status())?.scoredSongs, (await status())?.stale], [0, true]);
});

test('without SheetSage2 a batch keeps a current re-ranked corpus', async () => {
  const id = 'rerank-uninstalled';
  await fixture(id, { prepared: true, rerank: FLASH_RERANK_STRENGTH });
  fs.unlinkSync(sheetModel);
  try {
    const { job } = await train(id, { ...reranked, batchPrepare: {} });
    assert.equal(job.status, 'done', job.error ?? undefined);
    assert.deepEqual(calls, ['music']);
    assert.ok(queue.getJob(job.id)?.events.some(e => e.type === 'log' && /Training without Plan & score.*SheetSage2 is not installed/.test(e.message)));
  } finally { touch(sheetModel); }
});

test('Prepare re-ranks unless told not to, and a run does not resume on tokens made the other way', async () => {
  const id = 'rerank-manual';
  const { status } = await fixture(id, { scored: true });
  for (const [body, strength] of [[{}, FLASH_RERANK_STRENGTH], [{ rerank: false }, undefined]] as const) {
    const response = await fetch(`${url}/${id}/flash-prepare`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ ...body, modelWrittenPlans: true }) });
    assert.equal(response.status, 202);
    const { jobId } = await response.json() as { jobId: string };
    for (let n = 0; queue.trainersExiting().includes(jobId) || queue.getJob(jobId)?.status !== 'done'; n++) {
      assert.ok(n < 500 && queue.getJob(jobId)?.status !== 'failed', queue.getJob(jobId)?.error ?? 'Prepare did not settle');
      await new Promise(resolve => setTimeout(resolve, 10));
    }
    assert.equal((await status())?.rerank, strength);
  }
  const run = 'rerank-resume';
  touch(flashStateFile(flashRunDir(run), 1)); touch(flashAdapterFile(flashRunDir(run), 1));
  writeFlashManifest(flashRunDir(run), { version: 1, run, datasetId: id, datasetSlug: id, datasetName: id, createdAt: 1, lm: 'flash-lm-bf16.gguf',
    recipe: { ...FLASH_RECIPE_DEFAULTS, rerank: true }, preview: FLASH_PREVIEW_DEFAULTS, previewMode: 'off' });
  const response = await post(id, { resumeRun: run });
  assert.equal(response.status, 409);
  assert.match((await response.json() as { error: string }).error, /other re-ranking setting/);
});
