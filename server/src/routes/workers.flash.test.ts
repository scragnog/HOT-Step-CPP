// Run the actual worker routes in a separate process so both machines can use the
// same dataset id and slug with independent databases and training folders.
import assert from 'node:assert/strict';
import { fork } from 'node:child_process';
import { once } from 'node:events';
import fs from 'node:fs';
import type { AddressInfo } from 'node:net';
import path from 'node:path';
import test from 'node:test';
import express from 'express';
import { FLASH_DEFAULT_LATENT_ENCODER, FLASH_RERANK_STRENGTH, flashPreparationNeeded, type FlashPreparedCorpus } from '../contracts/flashTraining.js';

const worker = process.env.FLASH_TEST_WORKER;
const root = worker || fs.mkdtempSync(path.resolve('.test-worker-flash-'));
process.env.DATA_DIR = path.join(root, 'library');
process.env.TRAINING_DIR = path.join(root, 'training');
process.env.ACESTEPCPP_ADAPTERS = path.join(root, 'adapters');
const { initDb, closeDb } = await import('../db/database.js');
const repo = await import('../services/training/datasetsRepo.js');
const { buildSamples } = await import('../services/training/datasetScan.js');
const { flashCorpusDir } = await import('../services/training/flashTrain.js');
const { flashPrepared, writeFlashDatasetJson, writeFlashSource } = await import('../services/training/flashPrepare.js');
const { getDispatch, startDispatch } = await import('../services/training/trainingWorkers.js');
initDb();

if (worker) {
  const { workerRouter } = await import('./workers.js');
  const app = express();
  app.use(express.json());
  const { createJob } = await import('../services/training/labelingQueue.js');
  // Simulate a sidecar edit or job start after the worker requested the set.
  app.post('/api/training/worker/datasets/:id', (req, res, next) => {
    if (req.is('multipart/form-data')) {
      const id = req.params.id;
      // At a fixed upload rate the worker's deadline translates to a byte limit.
      if (id === 'timeout' || (id === 'slow' && Number(req.headers['content-length']) > 8 * 1024 * 1024 + 4096)) {
        req.resume();
        res.sendStatus(408);
        return;
      }
      if (id === 'edited') fs.writeFileSync(path.join(repo.getDataset(id)!.sourceDir, 'song.caption.txt'), 'new caption');
      if (id === 'busy' && req.query.upload) createJob('flash-train', id, [], {});
      if (id === 'late' && req.query.upload) fs.appendFileSync(path.join(repo.getDataset(id)!.sourceDir, 'song.wav'), 'changed');
      if (id === 'edited' && req.query.upload) { res.sendStatus(400); return; }
    }
    next();
  });
  app.use('/api/training/worker', workerRouter);
  app.get('/api/training/datasets/:id/flash', async (req, res) => {
    const ds = repo.getDataset(req.params.id)!;
    const prepared = flashPrepared(ds.slug, await buildSamples(ds), ds.customTag);
    const canPrepare = ds.id === 'timeout';
    res.json({ prepared, trainable: true, ditModelInstalled: true,
      missingModels: canPrepare ? [] : ['flash-token-head-f16'],
      latentEncoders: [{ id: FLASH_DEFAULT_LATENT_ENCODER, installed: canPrepare }] });
  });
  app.post('/api/training/flash-batch', (_req, res) => res.json({ batch: { id: 'test' } }));
  const server = app.listen(0, '127.0.0.1');
  await once(server, 'listening');
  process.send!((server.address() as AddressInfo).port);
  process.on('disconnect', () => { server.close(); closeDb(); });
} else {
  const remote = path.join(root, 'remote');
  const child = fork(new URL(import.meta.url), [], {
    execArgv: ['--import', 'tsx'], env: { ...process.env, FLASH_TEST_WORKER: remote }, timeout: 30000,
  });
  test.after(async () => {
    if (child.connected) child.disconnect();
    if (child.exitCode === null && !child.signalCode) await once(child, 'exit');
    closeDb();
    fs.rmSync(root, { recursive: true, force: true });
  });
  const [port] = await once(child, 'message', { signal: AbortSignal.timeout(20000) });
  const w = { name: 'fixture', url: `http://127.0.0.1:${port}` };
  const corpus = (id: string) => path.join(remote, 'training/datasets', id, 'flash-corpus');
  async function status(id: string) {
    const res = await fetch(`${w.url}/api/training/datasets/${id}/flash`);
    assert.equal(res.status, 200);
    return (await res.json() as { prepared: FlashPreparedCorpus | null }).prepared;
  }
  async function prepare(id: string) {
    const sourceDir = path.join(root, id);
    fs.mkdirSync(sourceDir);
    const audio = path.join(sourceDir, 'song.wav');
    fs.writeFileSync(audio, 'audio');
    fs.utimesSync(audio, 1700000000, 1700000000.9998);
    fs.writeFileSync(path.join(sourceDir, 'song.caption.txt'), 'fixture');
    repo.insertDataset({ id, slug: id, name: id, sourceDir, recursive: true, customTag: `tag-${id}`, tagPosition: 'prepend',
      genreRatio: 0, defaultArtist: '', defaultAlbum: '', defaultGenre: '', defaultLanguage: '', sampleCount: 0,
      labeledCount: 0, excludedCount: 0, status: 'draft', builtAt: '', datasetJsonPath: '', albumName: '', createdAt: '', updatedAt: '' });
    const samples = await buildSamples(repo.getDataset(id)!);
    const abc = 'X:1\nK:C\nC D E F|';
    if (id === 'ranked') fs.writeFileSync(path.join(sourceDir, 'song.abc'), abc);
    const { source } = writeFlashDatasetJson(id, samples, `tag-${id}`);
    assert.equal(source[0].mtimeS, 1700000000);
    const dir = flashCorpusDir(id);
    const row = { id: 'a01', audio, n_tokens: 10, tokens: 'tokens/a01.npy', topk_ids: 'topk/a01.ids.npy',
      topk_probs: 'topk/a01.probs.npy', latents: 'latents/a01.npy', latent_encoder: 'enc' };
    if (id === 'ranked') {
      Object.assign(row, { tokens: 'rerank/a01.npy', topk_ids: 'rerank/a01.ids.npy', topk_probs: 'rerank/a01.probs.npy',
        abc: abc + '\n\n', rerank: FLASH_RERANK_STRENGTH });
      fs.mkdirSync(path.join(dir, 'tokens'), { recursive: true });
      fs.writeFileSync(path.join(dir, 'tokens/a01.npy'), 'unused');
    }
    for (const rel of [row.tokens, row.topk_ids, row.topk_probs, row.latents]) {
      fs.mkdirSync(path.dirname(path.join(dir, rel)), { recursive: true });
      fs.writeFileSync(path.join(dir, rel), id === 'slow' ? Buffer.alloc(3 * 1024 * 1024, 7) : rel);
    }
    fs.writeFileSync(path.join(dir, 'manifest.jsonl'), JSON.stringify(row) + '\n');
    writeFlashSource(id, source, `tag-${id}`);
    assert.equal(flashPrepared(id, samples, `tag-${id}`)?.stale, false);
    return audio;
  }
  async function dispatch(id: string) {
    startDispatch(w, { family: 'flash', datasetIds: [id], lyricTiming: false,
      recipe: { trainDit: true, recipe: id === 'ranked' ? {} : { rerank: false, planScore: { enabled: false } } } });
    for (let i = 0; i < 500 && getDispatch(w.name)?.running; i++) await new Promise(r => setTimeout(r, 10));
    return getDispatch(w.name)!.items[0];
  }

  test('Flash dispatch leaves nothing to prepare even without the token head or encoder on the worker', async () => {
    const id = 'ready';
    await prepare(id);
    const item = await dispatch(id);
    assert.equal(item.status, 'queued', item.error ?? '');
    assert.equal(flashPreparationNeeded(await status(id), true, false, false), undefined);
    const row = JSON.parse(fs.readFileSync(path.join(corpus(id), 'manifest.jsonl'), 'utf8'));
    assert.equal(row.audio, path.join(remote, 'training/worker-datasets', id, 'song.wav'));
    assert.equal(fs.readFileSync(path.join(corpus(id), row.topk_probs), 'utf8'), row.topk_probs);
    assert.equal((await dispatch(id)).bytes, 0);
  });

  test('a set larger than the worker can receive in one request still arrives complete', async () => {
    await prepare('slow');
    const item = await dispatch('slow');
    assert.equal(item.status, 'queued', item.error ?? '');
    assert.equal(item.sent, 8);
    assert.ok(item.bytes! > 12 * 1024 * 1024);
    assert.equal(flashPreparationNeeded(await status('slow'), true, false, false), undefined);
    assert.equal(fs.statSync(path.join(corpus('slow'), 'latents/a01.npy')).size, 3 * 1024 * 1024);
  });

  test('a timed-out corpus still queues on a worker that can run Prepare', async () => {
    await prepare('timeout');
    const item = await dispatch('timeout');
    assert.equal(item.status, 'queued', item.error ?? '');
    assert.equal(item.sent, 2);
    assert.equal(flashPreparationNeeded(await status('timeout'), true, false, false), 'full');
  });

  test('the default batch reuses scores and re-ranked tokens without sending the originals', async () => {
    await prepare('ranked');
    assert.equal((await dispatch('ranked')).status, 'queued');
    assert.equal(flashPreparationNeeded(await status('ranked'), true, true, true), undefined);
    assert.equal(fs.existsSync(path.join(corpus('ranked'), 'tokens/a01.npy')), false);
    assert.equal(fs.existsSync(path.join(corpus('ranked'), 'rerank/a01.npy')), true);
  });

  test('a stale local set stays here and the worker still needs Prepare', async () => {
    const id = 'stale';
    fs.appendFileSync(await prepare(id), 'changed');
    assert.match((await dispatch(id)).error ?? '', /flash-token-head/);
    assert.equal(flashPreparationNeeded(await status(id), true, false, false), 'full');
    assert.equal(fs.existsSync(corpus(id)), false);
  });

  test('a stale worker copy is replaced only after the complete upload checks out', async () => {
    const id = 'replace';
    await prepare(id);
    assert.equal((await dispatch(id)).status, 'queued');
    const dir = corpus(id);
    const source = path.join(dir, 'source.json');
    const old = JSON.parse(fs.readFileSync(source, 'utf8'));
    const url = (slug: string) => `${w.url}/api/training/worker/datasets/${id}?slug=${slug}`;
    const row = JSON.parse(fs.readFileSync(path.join(dir, 'manifest.jsonl'), 'utf8'));
    const metadata = new FormData();
    metadata.append('manifest.jsonl', new Blob([JSON.stringify({ ...row, audio: old.samples[0].id })]), 'manifest.jsonl');
    metadata.append('source.json', new Blob([JSON.stringify(old)]), 'source.json');
    old.trigger = 'old';
    fs.writeFileSync(source, JSON.stringify(old));
    fs.writeFileSync(path.join(dir, 'old'), 'old');
    assert.equal((await status(id))?.stale, true);

    const start = await fetch(url(id), { method: 'POST', body: metadata });
    const { upload } = await start.json() as { upload: string };
    assert.ok(upload);
    const malformed = new FormData();
    malformed.append('../escape', new Blob(['bad']), 'bad');
    const send = (slug: string) => fetch(`${url(slug)}&upload=${upload}`, { method: 'POST', body: malformed });
    assert.equal((await send('other')).status, 409);
    const refused = await send(id);
    assert.deepEqual(await refused.json(), { installed: false });
    assert.equal((await send(id)).status, 409);
    assert.equal(fs.existsSync(path.join(dir, '../escape')), false);
    assert.equal(fs.existsSync(path.join(dir, 'old')), true);

    assert.equal((await dispatch(id)).status, 'queued');
    assert.equal((await status(id))?.stale, false);
    assert.equal(fs.existsSync(path.join(dir, 'old')), false);
    const cut = await fetch(url(id), { method: 'POST', headers: { 'content-type': 'multipart/form-data; boundary=cut' },
      body: '--cut\r\nContent-Disposition: form-data; name="source.json"; filename="source.json"\r\n\r\npartial' });
    assert.equal(cut.ok, false);
    assert.equal((await status(id))?.stale, false);
    assert.deepEqual(fs.readdirSync(path.dirname(dir)).filter(f => f.startsWith('flash-corpus')), ['flash-corpus']);
  });

  test('the worker rejects a current local set if its own caption changed during dispatch', async () => {
    await prepare('edited');
    const item = await dispatch('edited');
    assert.match(item.error ?? '', /flash-token-head/);
    assert.equal(item.sent, 2);
    assert.equal(item.bytes, Buffer.byteLength('audiofixture'));
    assert.equal(await status('edited'), null);
    assert.equal(fs.existsSync(corpus('edited')), false);
  });

  test('a job start or source edit between batches discards the stage', async () => {
    for (const id of ['busy', 'late']) {
      await prepare(id);
      const item = await dispatch(id);
      assert.match(item.error ?? '', id === 'busy' ? /job is running/ : /flash-token-head/);
      if (id === 'late') assert.equal(item.sent, 2);
      assert.deepEqual(fs.readdirSync(path.dirname(corpus(id))).filter(f => f.startsWith('flash-corpus')), []);
    }
  });
}
