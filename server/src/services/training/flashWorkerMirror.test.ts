// Flash on a training worker: what the worker offers (trainingWorkers.ts,
// workerFlashMirrorManifest) and the controller copying a run's LM and DiT
// folders back (yue2Mirror.ts, mirrorFlashRuns) against a fake worker. One
// process with its own TRAINING_DIR / ACESTEPCPP_ADAPTERS / DATA_DIR.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import test, { after } from 'node:test';
import { createHash } from 'node:crypto';

const root = fs.mkdtempSync(path.join(os.tmpdir(), 'flash-worker-'));
process.env.DATA_DIR = path.join(root, 'data');
process.env.TRAINING_DIR = path.join(root, 'training');
process.env.ACESTEPCPP_ADAPTERS = path.join(root, 'adapters');
const { initDb, closeDb } = await import('../../db/database.js');
const repo = await import('./datasetsRepo.js');
const { syncYue2Mirror } = await import('./yue2Mirror.js');
const { flashMirrorLive, readFlashRun } = await import('./flashRuns.js');
const { flashDitRunDir, flashRunDir } = await import('./flashTrain.js');
const { deleteFlashRun } = await import('./flashLadder.js');
const { getDispatch, startDispatch, workerDatasetsDir, workerFlashMirrorFile, workerFlashMirrorManifest } = await import('./trainingWorkers.js');
initDb();
after(() => { closeDb(); fs.rmSync(root, { recursive: true, force: true }); });

const iso = new Date().toISOString();
function dataset(id: string, slug: string, sourceDir: string) {
  repo.insertDataset({ id, slug, name: slug, sourceDir, recursive: true, customTag: '', tagPosition: 'prefix',
    genreRatio: 0, defaultArtist: '', defaultAlbum: '', defaultGenre: '', defaultLanguage: '', sampleCount: 0, labeledCount: 0, excludedCount: 0,
    status: 'draft', builtAt: '', datasetJsonPath: '', albumName: '', createdAt: iso, updatedAt: iso } as any);
}
const manifest = (run: string, datasetId: string, extra: Record<string, unknown> = {}) => JSON.stringify({
  version: 1, run, datasetId, datasetSlug: 'album', datasetName: 'album', createdAt: 1, lm: 'flash-lm-bf16.gguf',
  recipe: { steps: 20, saveEvery: 10 }, preview: { enabled: true, seed: 1 }, previewMode: 'pause',
  dit: { encoderId: 'enc', state: 'running' }, ...extra });
const sha = (b: Buffer) => createHash('sha256').update(b).digest('hex');
const put = (file: string, text: string) => { fs.mkdirSync(path.dirname(file), { recursive: true }); fs.writeFileSync(file, text); };

// ── Worker: what it offers ──────────────────────────────────────────────────

test('the worker offers Flash runs of pushed datasets: complete rungs and takes, both folders, never a state file', async () => {
  dataset('ds-pushed', 'pushed', path.join(workerDatasetsDir(), 'pushed'));
  dataset('ds-local', 'local', path.join(root, 'src', 'local'));
  const run = 'pushed-20261216-230000';
  const lm = flashRunDir(run), dit = flashDitRunDir(run);
  put(path.join(lm, 'hotstep-run.json'), manifest(run, 'ds-pushed'));
  for (const f of ['songs.json', 'train_log.jsonl', 'train-console.log', 'run.lock', 'adapter-step000010.safetensors', 'state-step000010.bin',
    'adapter-step000020.safetensors', 'previews/step000010.wav', 'previews/step000010.wav.json', 'previews/step000020.wav']) put(path.join(lm, f), f);
  for (const f of ['songs.json', 'train_log.jsonl', 'adapter-step000010.safetensors', 'state-step000010.bin', 'previews/step000010.wav', 'previews/step000010.wav.json']) put(path.join(dit, f), f);
  // An interrupted copy and a run of a dataset trained on the worker itself stay put.
  put(path.join(flashRunDir(`${run}.interrupted-0b0e`), 'hotstep-run.json'), manifest(run, 'ds-pushed'));
  put(path.join(flashRunDir('local-20261216-230000'), 'hotstep-run.json'), manifest('local-20261216-230000', 'ds-local'));

  const offered = workerFlashMirrorManifest();
  assert.deepEqual(offered.map(r => r.run), [run]);
  assert.equal(offered[0].live, false);
  assert.deepEqual(offered[0].files.map(f => f.rel).sort(), [
    'adapter-step000010.safetensors', 'dit/adapter-step000010.safetensors', 'dit/previews/step000010.wav', 'dit/previews/step000010.wav.json',
    'dit/songs.json', 'dit/train_log.jsonl', 'hotstep-run.json', 'previews/step000010.wav', 'previews/step000010.wav.json',
    'songs.json', 'train-console.log', 'train_log.jsonl',
  ]);
  const served = await workerFlashMirrorFile(run, 'dit/adapter-step000010.safetensors');
  assert.equal(path.resolve(served.abs), path.resolve(dit, 'adapter-step000010.safetensors'));
  for (const rel of ['state-step000010.bin', 'adapter-step000020.safetensors', '../x', 'dit/../hotstep-run.json']) {
    await assert.rejects(workerFlashMirrorFile(run, rel), /Not a mirrored file/);
  }
  await assert.rejects(workerFlashMirrorFile('local-20261216-230000', 'hotstep-run.json'), /Run not found/);
  fs.rmSync(path.join(root, 'adapters'), { recursive: true, force: true });
});

// ── Controller: copying a Flash run back ────────────────────────────────────

type FakeFile = { buf: Buffer; mtimeMs: number };
interface FakeFlash { run: string; datasetId: string; live: boolean; files: Record<string, FakeFile> }

async function fakeWorker(runs: FakeFlash[], fail = new Set<string>()) {
  const gets: string[] = [];
  const server = http.createServer((req, res) => {
    const u = new URL(req.url!, 'http://x');
    res.setHeader('content-type', 'application/json');
    if (u.pathname === '/api/training/worker/yue2-mirror' || u.pathname === '/api/training/worker/mm3-mirror') { res.end('{"runs":[]}'); return; }
    if (u.pathname === '/api/training/worker/flash-mirror') {
      res.end(JSON.stringify({ runs: runs.map(r => ({ run: r.run, datasetId: r.datasetId, live: r.live,
        files: Object.entries(r.files).map(([rel, f]) => ({ rel, size: f.buf.length, mtimeMs: f.mtimeMs })) })) }));
      return;
    }
    if (u.pathname === '/api/training/worker/flash-mirror-file') {
      const rel = u.searchParams.get('rel')!;
      const f = runs.find(r => r.run === u.searchParams.get('run'))?.files[rel];
      gets.push(rel);
      if (!f || fail.has(rel)) { res.statusCode = 500; res.end('{}'); return; }
      res.setHeader('content-type', 'application/octet-stream');
      res.setHeader('x-sha256', sha(f.buf));
      res.setHeader('x-mtime', String(f.mtimeMs));
      res.end(f.buf);
      return;
    }
    res.statusCode = 404; res.end('{}');
  });
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
  return { gets, url: `http://127.0.0.1:${(server.address() as any).port}`, close: () => server.close() };
}
const file = (text: string, mtimeMs = 1000): FakeFile => ({ buf: Buffer.from(text), mtimeMs });

test('a Flash worker run lands in both adapter folders, manifest last, reads running while live, and a delete here sticks', async () => {
  dataset('ds-album', 'album', path.join(root, 'src', 'album'));
  const name = 'album-20261216-231500';
  const run: FakeFlash = { run: name, datasetId: 'ds-album', live: true, files: {
    'hotstep-run.json': file(manifest(name, 'ds-album')),
    'train_log.jsonl': file('{"step":10,"loss":2.5}\n'),
    'adapter-step000010.safetensors': file('LM-10-weights'),
    'previews/step000010.wav': file('WAV-LM'),
    'previews/step000010.wav.json': file('{"step":10}'),
    'dit/adapter-step000010.safetensors': file('DIT-10-weights'),
    'dit/previews/step000010.wav': file('WAV-DIT'),
    'dit/previews/step000010.wav.json': file('{"step":10}'),
  } };
  // A failed rung holds the manifest back, so the run does not list half-copied.
  const fail = new Set(['dit/adapter-step000010.safetensors']);
  const fake = await fakeWorker([run], fail);
  const w = { name: 'FlashW', url: fake.url };
  try {
    const first = await syncYue2Mirror(w);
    assert.match(first.lastError ?? '', /dit\/adapter-step000010/);
    assert.equal(fake.gets.includes('hotstep-run.json'), false);
    assert.equal(readFlashRun(name), null);

    fail.clear();
    fake.gets.length = 0;
    const second = await syncYue2Mirror(w);
    assert.equal(second.lastError, null);
    assert.equal(fake.gets.at(-1), 'hotstep-run.json');
    assert.equal(fs.readFileSync(path.join(flashDitRunDir(name), 'adapter-step000010.safetensors'), 'utf8'), 'DIT-10-weights');
    assert.equal(fs.readFileSync(path.join(flashDitRunDir(name), 'previews', 'step000010.wav'), 'utf8'), 'WAV-DIT');
    const listed = readFlashRun(name);
    assert.deepEqual(listed?.steps, [10]);
    assert.deepEqual(listed?.stateSteps, []);
    assert.equal(flashMirrorLive.get(name), 'FlashW');

    // A blind letter given here survives the worker's next manifest; the run ends there.
    const dir = flashRunDir(name);
    const local = JSON.parse(fs.readFileSync(path.join(dir, 'hotstep-run.json'), 'utf8'));
    fs.writeFileSync(path.join(dir, 'hotstep-run.json'), JSON.stringify({ ...local, blindLabels: { 10: 'B' } }));
    run.files['hotstep-run.json'] = file(manifest(name, 'ds-album', { outcome: 'finished' }), 2000);
    run.live = false;
    await syncYue2Mirror(w);
    const merged = JSON.parse(fs.readFileSync(path.join(dir, 'hotstep-run.json'), 'utf8'));
    assert.equal(merged.outcome, 'finished');
    assert.deepEqual(merged.blindLabels, { 10: 'B' });
    assert.equal(flashMirrorLive.has(name), false);

    // Deleted here: both folders go and no later pass brings them back.
    await deleteFlashRun('ds-album', name);
    assert.equal(fs.existsSync(dir), false);
    assert.equal(fs.existsSync(flashDitRunDir(name)), false);
    fake.gets.length = 0;
    await syncYue2Mirror(w);
    assert.equal(fs.existsSync(dir), false);
    assert.equal(fs.existsSync(flashDitRunDir(name)), false);
    assert.deepEqual(fake.gets, []);
  } finally { fake.close(); }
});

test('a Flash worker run whose name a run trained here already has is refused, not merged', async () => {
  const name = 'album-20261216-232000';
  put(path.join(flashRunDir(name), 'hotstep-run.json'), 'LOCAL');
  const fake = await fakeWorker([{ run: name, datasetId: 'ds-album', live: false, files: { 'hotstep-run.json': file(manifest(name, 'ds-album')) } }]);
  try {
    const s = await syncYue2Mirror({ name: 'ClashW', url: fake.url });
    assert.match(s.lastError ?? '', /trained here/);
    assert.equal(fs.readFileSync(path.join(flashRunDir(name), 'hotstep-run.json'), 'utf8'), 'LOCAL');
  } finally { fake.close(); }
});

// ── Dispatch: preflight on the worker, then its batch without this PC's GPU ──

test('a Flash dispatch checks the worker after the push and sends the batch without the GPU UUID of this PC', async () => {
  for (const id of ['ok', 'nopack', 'noenc']) { put(path.join(root, 'src', id, 'a.wav'), 'A'); dataset(`ds-${id}`, id, path.join(root, 'src', id)); }
  const status = (extra: Record<string, unknown>) => ({ trainable: true, missingModels: [], prepared: null,
    latentEncoders: [{ id: 'flash-latent-encoder-roman-v2-f16', name: 'enc', installed: true }], ...extra });
  const statuses: Record<string, unknown> = {
    'ds-ok': status({}),
    'ds-nopack': status({ missingModels: ['flash-lm-bf16'] }),
    'ds-noenc': status({ latentEncoders: [{ id: 'flash-latent-encoder-roman-v2-f16', name: 'enc', installed: false }] }),
  };
  const batches: unknown[] = [];
  const server = http.createServer((req, res) => {
    const u = new URL(req.url!, 'http://x');
    res.setHeader('content-type', 'application/json');
    let body = '';
    req.on('data', c => { body += c; });
    req.on('end', () => {
      if (/\/worker\/datasets\/[^/]+\/files$/.test(u.pathname)) { res.end('{"files":{}}'); return; }
      if (u.pathname.startsWith('/api/training/worker/datasets/')) { res.end('{"ok":true}'); return; }
      const m = /^\/api\/training\/datasets\/([^/]+)\/flash$/.exec(u.pathname);
      if (m) { res.end(JSON.stringify(statuses[decodeURIComponent(m[1])])); return; }
      if (u.pathname === '/api/training/flash-batch') { batches.push(JSON.parse(body)); res.end('{"batch":{"id":"b1"}}'); return; }
      if (u.pathname === '/api/training/yue2-batch/b1/items') { batches.push(JSON.parse(body)); res.end('{"ok":true}'); return; }
      res.statusCode = 404; res.end('{}');
    });
  });
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
  try {
    const w = { name: 'FlashDispatchW', url: `http://127.0.0.1:${(server.address() as any).port}` };
    startDispatch(w, { family: 'flash', datasetIds: ['ds-nopack', 'ds-noenc', 'ds-ok'], lyricTiming: false,
      recipe: { gpuUuid: 'GPU-here', trainDit: true, recipe: { steps: 20, saveEvery: 10 }, prepare: { gpuUuid: 'GPU-here', modelWrittenPlans: true } } });
    for (let i = 0; i < 300 && getDispatch(w.name)?.running !== false; i++) await new Promise(r => setTimeout(r, 10));
    const items = getDispatch(w.name)!.items;
    assert.match(items[0].error ?? '', /missing Flash training files: flash-lm-bf16/);
    assert.match(items[1].error ?? '', /latent encoder flash-latent-encoder-roman-v2-f16/);
    assert.equal(items[2].status, 'queued');
    assert.deepEqual(batches, [{ datasetIds: ['ds-ok'], recipe: { trainDit: true, recipe: { steps: 20, saveEvery: 10 }, prepare: { modelWrittenPlans: true } } }]);
  } finally { server.closeAllConnections(); server.close(); }
});
