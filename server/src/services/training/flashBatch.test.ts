import assert from 'node:assert/strict';
import test, { after } from 'node:test';
import fs from 'node:fs';
import path from 'node:path';
import type { FlashPreparedCorpus, FlashRunSummary } from '../../contracts/flashTraining.js';

const root = fs.mkdtempSync(path.join(process.cwd(), '.test-flash-batch-'));
process.env.DATA_DIR = path.join(root, 'library');
process.env.TRAINING_DIR = path.join(root, 'training');
const { config } = await import('../../config.js');
config.data.dir = path.join(root, 'library');
const { initDb, getDb, closeDb } = await import('../../db/database.js');
initDb();
const runner = await import('./yue2BatchRunner.js');
const queue = await import('./labelingQueue.js');
const { flashCorpusDir } = await import('./flashTrain.js');
for (const id of ['first', 'second', 'third']) {
  fs.mkdirSync(path.join(root, id), { recursive: true });
  getDb().prepare('INSERT INTO training_datasets (id, slug, name, source_dir) VALUES (?, ?, ?, ?)').run(id, id, id, path.join(root, id));
}
// 'second' already has a current corpus (no audio, so the empty fingerprint matches).
fs.mkdirSync(flashCorpusDir('second'), { recursive: true });
fs.writeFileSync(path.join(flashCorpusDir('second'), 'manifest.jsonl'), JSON.stringify({ n_tokens: 1000 }) + '\n');
fs.writeFileSync(path.join(flashCorpusDir('second'), 'source.json'), JSON.stringify({ version: 1, preparedAt: '2026-12-16T00:00:00Z', samples: [] }));
after(() => { closeDb(); fs.rmSync(root, { recursive: true, force: true }); });

async function until(done: () => boolean) {
  for (let n = 0; n < 300; n++) { if (done()) return; await new Promise(resolve => setTimeout(resolve, 20)); }
  throw new Error('Batch did not finish');
}

const prepared = (over: Partial<FlashPreparedCorpus> = {}): FlashPreparedCorpus =>
  ({ songs: 3, tokens: 9000, hasTopK: false, hasAbc: false, preparedAt: '', stale: false, ...over });

test('Flash prepare is skipped only for a current corpus, with latents when DiT trains', () => {
  const recipe = { recipe: { steps: 10 }, trainDit: true, gpuUuid: 'GPU-1' };
  assert.equal(runner.flashBatchBody('prepare', recipe, prepared({ latentEncoderId: 'enc' })), null);
  // MS2 unless only Roman V2 is installed; with neither, MS2, so the error names the file to install.
  assert.deepEqual(runner.flashBatchBody('prepare', recipe, prepared()), { gpuUuid: 'GPU-1', latentEncoderId: 'flash-latent-encoder-ms2-f16' });
  const roman = { id: 'flash-latent-encoder-roman-v2-f16', installed: true }, ms2 = { id: 'flash-latent-encoder-ms2-f16', installed: true };
  assert.deepEqual(runner.flashBatchBody('prepare', recipe, prepared(), undefined, [roman]), { gpuUuid: 'GPU-1', latentEncoderId: roman.id });
  assert.deepEqual(runner.flashBatchBody('prepare', recipe, prepared(), undefined, [roman, ms2]), { gpuUuid: 'GPU-1', latentEncoderId: ms2.id });
  assert.deepEqual(runner.flashBatchBody('prepare', recipe, prepared(), undefined, [{ ...ms2, installed: false }]), { gpuUuid: 'GPU-1', latentEncoderId: ms2.id });
  assert.deepEqual(runner.flashBatchBody('prepare', { ...recipe, trainDit: false, prepare: { modelWrittenPlans: true } }, prepared({ stale: true })),
    { gpuUuid: 'GPU-1', modelWrittenPlans: true });
  assert.equal(runner.flashBatchBody('prepare', { recipe: {} }, prepared()), null);
  assert.deepEqual(runner.flashBatchBody('prepare', { recipe: {} }, null), {});
});

test('Flash batch training continues its own run, skips a finished one, else starts fresh', () => {
  const recipe = { recipe: { steps: 10 }, trainDit: true, prepare: { modelWrittenPlans: true } };
  const run = { run: 'r1', state: 'stopped', resumable: true } as FlashRunSummary;
  assert.deepEqual(runner.flashBatchBody('train', recipe, null), { recipe: { steps: 10 }, trainDit: true });
  assert.deepEqual(runner.flashBatchBody('train', recipe, null, run), { resumeRun: 'r1' });
  assert.equal(runner.flashBatchBody('train', recipe, null, { ...run, state: 'finished', resumable: false }), null);
  assert.deepEqual(runner.flashBatchBody('train', recipe, null, { ...run, state: 'failed', resumable: false }), { recipe: { steps: 10 }, trainDit: true });
});

test('a Flash batch prepares what needs it, fails one item without stalling, and runs appended datasets last', async () => {
  const calls: string[] = [];
  const original = globalThis.fetch;
  let hold: ReturnType<typeof queue.createJob> | undefined;
  globalThis.fetch = async (url, init) => {
    const parts = String(url).split('/'); const id = parts.at(-2)!; const route = parts.at(-1)!;
    calls.push(`${id}/${route}`);
    if (id === 'first' && route === 'flash-train') return Response.json({ error: 'Flash training models are missing: flash-lm' }, { status: 409 });
    if (route === 'flash-train') assert.deepEqual(JSON.parse(String(init!.body)), { recipe: { steps: 10 }, preview: { enabled: false } });
    const job = queue.createJob(route as 'flash-prepare' | 'flash-train', id, [], {});
    if (id === 'second' && !hold) hold = job; else queue.finishJob(job, 'done');
    return Response.json({ jobId: job.id, ...(route === 'flash-train' ? { run: `${id}-run` } : {}) });
  };
  try {
    const batch = runner.startBatch({ family: 'flash', datasetIds: ['first', 'second'], lyricTiming: false,
      recipe: { recipe: { steps: 10 }, preview: { enabled: false } } });
    assert.ok(!('error' in batch));
    await until(() => !!hold);
    const appended = runner.appendToBatch(batch.id, ['third']);
    assert.ok(!('error' in appended));
    queue.finishJob(hold!, 'done');
    await until(() => ['done', 'failed'].includes(runner.getBatch(batch.id)?.status ?? ''));
    assert.deepEqual(calls, ['first/flash-prepare', 'first/flash-train', 'second/flash-train', 'third/flash-prepare', 'third/flash-train']);
    const done = runner.getBatch(batch.id)!;
    assert.equal(done.family, 'flash'); assert.equal(done.status, 'failed');
    assert.deepEqual(done.items.map(i => i.status), ['failed', 'done', 'done']);
    assert.match(done.items[0].error ?? '', /models are missing/);
    assert.equal(done.items[1].stages[1].runId, 'second-run');
  } finally { globalThis.fetch = original; }
});
