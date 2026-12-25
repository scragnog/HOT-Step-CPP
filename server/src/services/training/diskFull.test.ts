import assert from 'node:assert/strict';
import test, { after, mock } from 'node:test';
import fs from 'node:fs';
import path from 'node:path';

const root = fs.mkdtempSync(path.join(process.cwd(), '.test-disk-full-'));
process.env.DATA_DIR = path.join(root, 'library');
process.env.TRAINING_DIR = path.join(root, 'training');
const { config } = await import('../../config.js');
config.data.dir = path.join(root, 'library');
const { initDb, getDb, closeDb } = await import('../../db/database.js');
initDb();
const runner = await import('./yue2BatchRunner.js');
const queue = await import('./labelingQueue.js');
const disk = await import('./diskSpace.js');
for (const id of ['first', 'second']) {
  fs.mkdirSync(path.join(root, id), { recursive: true });
  getDb().prepare('INSERT INTO training_datasets (id, slug, name, source_dir) VALUES (?, ?, ?, ?)').run(id, id, id, path.join(root, id));
}

const GiB = 1024 ** 3;
let freeBytes = 100 * GiB;
mock.method(fs, 'statfsSync', () => ({ bsize: 1, bavail: freeBytes }));
after(() => { mock.restoreAll(); closeDb(); fs.rmSync(root, { recursive: true, force: true }); });

async function until(done: () => boolean) {
  for (let n = 0; n < 300; n++) { if (done()) return; await new Promise(resolve => setTimeout(resolve, 20)); }
  throw new Error('Batch did not get there');
}

test('the Flash estimate covers the measured 1,000-step run and shrinks on resume', () => {
  const recipe = { steps: 1000, saveEvery: 200, rank: 64 };
  assert.ok(disk.flashDiskNeed(recipe, true) > 6.6e9);
  assert.ok(disk.flashDiskNeed(recipe, true, 800) < disk.flashDiskNeed(recipe, true) / 2);
});

test('only a write failure on a full drive is called a full drive', () => {
  freeBytes = 100 * GiB;
  assert.equal(disk.plainDiskError('cannot write x'), 'cannot write x');
  freeBytes = 0.3 * GiB;
  assert.equal(disk.plainDiskError('out of memory'), 'out of memory');
  assert.match(disk.plainDiskError('flash-lm-train: cannot write a or b'), /^Disk full: .* only 0\.3 GB free.*cannot write a or b/);
});

test('a drive that is full before an item, or fills during one, pauses the batch with the queue intact', async () => {
  const calls: string[] = [];
  const original = globalThis.fetch;
  let fill = true;
  globalThis.fetch = async (url) => {
    const parts = String(url).split('/'); const id = parts.at(-2)!; const route = parts.at(-1)!;
    calls.push(id);
    // Flash: what the flash-train route answers when there is no room.
    const short = disk.adapterDiskShortfall(8 * GiB);
    if (short) return Response.json({ error: short }, { status: 409 });
    const job = queue.createJob(route as 'flash-train', id, [], {});
    if (fill) { fill = false; freeBytes = 0.1 * GiB; queue.finishJob(job, 'failed', 'flash-lm-train: cannot write adapter-step000050.safetensors or state-step000050.bin'); }
    else queue.finishJob(job, 'done');
    return Response.json({ jobId: job.id, run: `${id}-run` });
  };
  try {
    freeBytes = 1 * GiB;
    const batch = runner.startBatch({ family: 'flash', datasetIds: ['first', 'second'], lyricTiming: false, recipe: { recipe: { steps: 10 } } });
    assert.ok(!('error' in batch));
    const state = () => runner.getBatch(batch.id)!;
    const held = async (message: RegExp) => {
      await until(() => state().status === 'paused');
      assert.deepEqual(state().items.map(i => i.status), ['pending', 'pending']);
      assert.match(state().items[0].error ?? '', message);
    };
    await held(/^Disk full: the drive holding .* has 1\.0 GB free/);
    assert.deepEqual(calls, ['first']);

    freeBytes = 100 * GiB;
    assert.equal(runner.resumeBatch(batch.id), 'ok');
    await held(/^Disk full: .* only 0\.1 GB free/);
    assert.deepEqual(calls, ['first', 'first']);

    freeBytes = 100 * GiB;
    assert.equal(runner.resumeBatch(batch.id), 'ok');
    await until(() => state().status === 'done');
    assert.deepEqual(calls, ['first', 'first', 'first', 'second']);
  } finally { globalThis.fetch = original; }
});

test('the other families are checked by the runner before anything starts', async () => {
  freeBytes = 1 * GiB;
  const batch = runner.startBatch({ family: 'mm3', datasetIds: ['first'], lyricTiming: false, recipe: {} });
  assert.ok(!('error' in batch));
  await until(() => runner.getBatch(batch.id)!.status === 'paused');
  assert.match(runner.getBatch(batch.id)!.items[0].error ?? '', /^Disk full:/);
  runner.cancelBatch(batch.id);
  await until(() => runner.getBatch(batch.id)!.status === 'cancelled');
});

test('Resume retries a failed batch, and Dismiss retires one', async () => {
  freeBytes = 100 * GiB;
  const original = globalThis.fetch;
  let fail = true;
  globalThis.fetch = async (url) => {
    const id = String(url).split('/').at(-2)!;
    if (fail) return Response.json({ error: 'models are missing' }, { status: 409 });
    const job = queue.createJob('flash-train', id, [], {});
    queue.finishJob(job, 'done');
    return Response.json({ jobId: job.id });
  };
  try {
    const start = () => {
      const batch = runner.startBatch({ family: 'flash', datasetIds: ['first'], lyricTiming: false, recipe: { recipe: { steps: 10 } } });
      assert.ok(!('error' in batch));
      return batch.id;
    };
    const id = start();
    await until(() => runner.getBatch(id)!.status === 'failed');
    fail = false;
    assert.equal(runner.resumeBatch(id), 'ok');
    await until(() => runner.getBatch(id)!.status === 'done');

    fail = true;
    const other = start();
    await until(() => runner.getBatch(other)!.status === 'failed');
    assert.equal(runner.cancelBatch(other), true);
    assert.equal(runner.getBatch(other)!.status, 'cancelled');
  } finally { globalThis.fetch = original; }
});
