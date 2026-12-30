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
import { FLASH_RERANK_STRENGTH, flashPreparationNeeded, type FlashPreparedCorpus } from '../contracts/flashTraining.js';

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
  app.post('/api/training/worker/datasets/:id', (req, _res, next) => {
    if (req.is('multipart/form-data')) {
      const id = req.params.id;
      if (id === 'edited') fs.writeFileSync(path.join(repo.getDataset(id)!.sourceDir, 'song.caption.txt'), 'new caption');
      if (id === 'busy') createJob('flash-train', id, [], {});
    }
    next();
  });
  app.use('/api/training/worker', workerRouter);
  app.get('/api/training/datasets/:id/flash', async (req, res) => {
    const ds = repo.getDataset(req.params.id)!;
    const prepared = flashPrepared(ds.slug, await buildSamples(ds), ds.customTag);
    res.json({ prepared, trainable: true, ditModelInstalled: true, missingModels: ['flash-token-head-f16'], latentEncoders: [] });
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
      fs.writeFileSync(path.join(dir, rel), rel);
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
    old.trigger = 'old';
    fs.writeFileSync(source, JSON.stringify(old));
    fs.writeFileSync(path.join(dir, 'old'), 'old');
    assert.equal((await status(id))?.stale, true);
    assert.equal((await dispatch(id)).status, 'queued');
    assert.equal((await status(id))?.stale, false);
    assert.equal(fs.existsSync(path.join(dir, 'old')), false);

    const url = `${w.url}/api/training/worker/datasets/${id}?slug=${id}`;
    const malformed = new FormData();
    malformed.append('../escape', new Blob(['bad']), 'bad');
    const refused = await fetch(url, { method: 'POST', body: malformed });
    assert.deepEqual(await refused.json(), { installed: false });
    assert.equal(fs.existsSync(path.join(dir, '../escape')), false);
    const cut = await fetch(url, { method: 'POST', headers: { 'content-type': 'multipart/form-data; boundary=cut' },
      body: '--cut\r\nContent-Disposition: form-data; name="source.json"; filename="source.json"\r\n\r\npartial' });
    assert.equal(cut.ok, false);
    assert.equal((await status(id))?.stale, false);
    assert.deepEqual(fs.readdirSync(path.dirname(dir)).filter(f => f.startsWith('flash-corpus')), ['flash-corpus']);
  });

  test('the worker rejects a current local set if its own caption changed during dispatch', async () => {
    await prepare('edited');
    assert.match((await dispatch('edited')).error ?? '', /flash-token-head/);
    assert.equal(await status('edited'), null);
    assert.equal(fs.existsSync(corpus('edited')), false);
  });

  test('a dataset job blocks corpus upload', async () => {
    await prepare('busy');
    assert.match((await dispatch('busy')).error ?? '', /job is running/);
    assert.equal(fs.existsSync(corpus('busy')), false);
  });
}
