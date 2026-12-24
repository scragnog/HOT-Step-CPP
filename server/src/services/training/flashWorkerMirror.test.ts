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
import express from 'express';

const root = fs.mkdtempSync(path.join(os.tmpdir(), 'flash-worker-'));
process.env.DATA_DIR = path.join(root, 'data');
process.env.TRAINING_DIR = path.join(root, 'training');
process.env.ACESTEPCPP_ADAPTERS = path.join(root, 'adapters');
const { initDb, closeDb } = await import('../../db/database.js');
const repo = await import('./datasetsRepo.js');
const { syncYue2Mirror } = await import('./yue2Mirror.js');
const { flashDatasetOnWorker, flashRunLiveOnWorker, readFlashRun } = await import('./flashRuns.js');
const { flashDitRunDir, flashRunDir } = await import('./flashTrain.js');
const { deleteFlashRun, flashLadder, flashPreviewScore } = await import('./flashLadder.js');
const { getDispatch, sameFlashRecipe, startDispatch, workerDatasetsDir, workerFlashMirrorFile, workerFlashMirrorManifest } = await import('./trainingWorkers.js');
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

  // Junctions are never followed: a previews folder or a DiT run folder that is one is left out.
  const outside = path.join(root, 'outside');
  put(path.join(outside, 'step000020.wav'), 'SECRET');
  put(path.join(outside, 'step000020.wav.json'), '{}');
  put(path.join(outside, 'adapter-step000030.safetensors'), 'SECRET');
  put(path.join(outside, 'state-step000030.bin'), 'S');
  fs.rmSync(path.join(lm, 'previews'), { recursive: true });
  fs.symlinkSync(outside, path.join(lm, 'previews'), 'junction');
  fs.rmSync(dit, { recursive: true });
  fs.symlinkSync(outside, dit, 'junction');
  const linked = workerFlashMirrorManifest()[0].files.map(f => f.rel);
  assert.equal(linked.some(r => r.startsWith('previews/') || r.startsWith('dit/')), false, linked.join(','));
  await assert.rejects(workerFlashMirrorFile(run, 'previews/step000020.wav'), /Not a mirrored file/);
  await assert.rejects(workerFlashMirrorFile(run, 'dit/adapter-step000030.safetensors'), /Not a mirrored file/);
  fs.rmSync(path.join(root, 'adapters'), { recursive: true, force: true });
});

test('the worker never takes a dataset id from a linked manifest', async () => {
  const run = 'linked-20261216-230001';
  dataset('ds-linked', 'linked', path.join(workerDatasetsDir(), 'linked'));
  const outside = path.join(root, 'outside.json');
  put(outside, manifest(run, 'ds-linked'));
  put(path.join(flashRunDir(run), 'songs.json'), '[]');
  fs.linkSync(outside, path.join(flashRunDir(run), 'hotstep-run.json'));
  assert.equal(workerFlashMirrorManifest().some(r => r.run === run), false);
  await assert.rejects(workerFlashMirrorFile(run, 'songs.json'), /Run not found/);
});

test('the Flash manifest response uses the bytes hashed before the route sends the headers', async () => {
  const { workerRouter } = await import('../../routes/workers.js');
  const run = 'snapshot-20261216-230002';
  dataset('ds-snapshot', 'snapshot', path.join(workerDatasetsDir(), 'snapshot'));
  const file = path.join(flashRunDir(run), 'hotstep-run.json');
  const original = manifest(run, 'ds-snapshot');
  put(file, original);
  const entry = workerFlashMirrorManifest().find(r => r.run === run)!.files[0];
  const app = express();
  app.use((_req, res, next) => {
    const set = res.setHeader.bind(res);
    res.setHeader = (name, value) => {
      if (name === 'x-mtime') put(file, original.replace('running', 'stopped'));
      return set(name, value);
    };
    next();
  });
  app.use(workerRouter);
  const server = http.createServer(app);
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
  try {
    const response = await fetch(`http://127.0.0.1:${(server.address() as any).port}/flash-mirror-file?run=${run}&rel=hotstep-run.json`);
    assert.equal(await response.text(), original);
    assert.equal(response.headers.get('x-sha256'), sha(Buffer.from(original)));
    assert.equal(response.headers.get('x-sha256'), entry.sha256);
    assert.equal(Number(response.headers.get('x-mtime')), entry.mtimeMs);
  } finally { server.closeAllConnections(); server.close(); }
});

// ── Controller: copying a Flash run back ────────────────────────────────────

type FakeFile = { buf: Buffer; mtimeMs: number };
interface FakeFlash { run: string; datasetId: string; live: boolean; files: Record<string, FakeFile> }

async function fakeWorker(runs: FakeFlash[], fail = new Set<string>(), served: {
  mtime?: Record<string, number>; batches?: unknown[]; onGet?: (rel: string) => void; legacy?: boolean;
} = {}) {
  const gets: string[] = [];
  const server = http.createServer((req, res) => {
    const u = new URL(req.url!, 'http://x');
    res.setHeader('content-type', 'application/json');
    if (u.pathname === '/api/training/worker/yue2-mirror' || u.pathname === '/api/training/worker/mm3-mirror') { res.end('{"runs":[]}'); return; }
    if (u.pathname === '/api/training/yue2-batch') { res.end(JSON.stringify({ batches: served.batches ?? [] })); return; }
    if (u.pathname === '/api/training/worker/flash-mirror') {
      res.end(JSON.stringify({ runs: runs.map(r => ({ run: r.run, datasetId: r.datasetId, live: r.live,
        files: Object.entries(r.files).map(([rel, f]) => ({ rel, size: f.buf.length, mtimeMs: f.mtimeMs,
          sha256: !served.legacy && rel === 'hotstep-run.json' ? sha(f.buf) : undefined })) })) }));
      return;
    }
    if (u.pathname === '/api/training/worker/flash-mirror-file') {
      const rel = u.searchParams.get('rel')!;
      const f = runs.find(r => r.run === u.searchParams.get('run'))?.files[rel];
      gets.push(rel);
      served.onGet?.(rel);
      if (!f || fail.has(rel)) { res.statusCode = 500; res.end('{}'); return; }
      res.setHeader('content-type', 'application/octet-stream');
      res.setHeader('x-sha256', sha(f.buf));
      // served.mtime: the file changed on the worker after it was listed.
      res.setHeader('x-mtime', String(served.mtime?.[rel] ?? f.mtimeMs));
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
  const abc = 'X:1\nK:C\nCDEF|\n';
  const run: FakeFlash = { run: name, datasetId: 'ds-album', live: true, files: {
    'hotstep-run.json': file(manifest(name, 'ds-album')),
    'train_log.jsonl': file('{"step":10,"loss":2.5}\n'),
    'adapter-step000010.safetensors': file('LM-10-weights'),
    'previews/step000010.wav': file('WAV-LM'),
    'previews/step000010.wav.json': file('{"step":10}'),
    'dit/adapter-step000010.safetensors': file('DIT-10-weights'),
    'dit/previews/step000010.wav': file('WAV-DIT'),
    'dit/previews/step000010.wav.json': file(JSON.stringify({ id: 'paired-take', step: 10, abc })),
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
    assert.equal(flashRunLiveOnWorker(name), true);
    const liveLadder = flashLadder('ds-album', name);
    assert.equal(liveLadder.running, true);
    assert.equal(liveLadder.previews.find(p => p.id === 'paired-take')?.hasScore, true);
    assert.deepEqual(flashPreviewScore('ds-album', name, 'paired-take'), { abc });

    // A blind letter given here survives the worker's next manifest; the run ends there.
    const dir = flashRunDir(name);
    const local = JSON.parse(fs.readFileSync(path.join(dir, 'hotstep-run.json'), 'utf8'));
    const follow = { readings: { 10: { step: 10 } } };
    fs.writeFileSync(path.join(dir, 'hotstep-run.json'), JSON.stringify({ ...local, blindLabels: { 10: 'B' }, follow }));
    run.files['hotstep-run.json'] = file(manifest(name, 'ds-album', { outcome: 'finished' }), 2000);
    run.live = false;
    await syncYue2Mirror(w);
    const merged = JSON.parse(fs.readFileSync(path.join(dir, 'hotstep-run.json'), 'utf8'));
    assert.equal(merged.outcome, 'finished');
    assert.deepEqual(merged.blindLabels, { 10: 'B' });
    assert.deepEqual(merged.follow, follow);
    assert.equal(flashRunLiveOnWorker(name), false);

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
  for (const id of ['ok', 'nopack', 'noenc', 'nodit', 'join', 'other']) { put(path.join(root, 'src', id, 'a.wav'), 'A'); dataset(`ds-${id}`, id, path.join(root, 'src', id)); }
  const lm = 'flash-lm-king-diverse-bf16.gguf';
  const status = (extra: Record<string, unknown>) => ({ trainable: true, missingModels: [], prepared: null, ditModelInstalled: true,
    lmModels: [{ filename: lm, name: 'King Diverse' }],
    latentEncoders: [{ id: 'flash-latent-encoder-roman-v2-f16', name: 'enc', installed: true }], ...extra });
  const statuses: Record<string, unknown> = {
    'ds-ok': status({}),
    'ds-nopack': status({ missingModels: ['flash-lm-bf16'], lmModels: [] }),
    'ds-noenc': status({ latentEncoders: [{ id: 'flash-latent-encoder-roman-v2-f16', name: 'enc', installed: false }] }),
    'ds-nodit': status({ ditModelInstalled: false }),
    'ds-join': status({}),
    'ds-other': status({}),
  };
  // Once `foreign` is set, the worker runs someone else's Flash batch and refuses a new one.
  let foreign: Record<string, unknown> | null = null;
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
      if (u.pathname === '/api/training/flash-batch' && foreign) { res.statusCode = 409; res.end('{"error":"A batch is already running"}'); return; }
      if (u.pathname === '/api/training/flash-batch') { batches.push(JSON.parse(body)); res.end('{"batch":{"id":"b1"}}'); return; }
      if (u.pathname === '/api/training/yue2-batch' && req.method === 'GET') { res.end(JSON.stringify({ batches: foreign ? [{ id: 'f1', status: 'running', family: 'flash', recipe: foreign }] : [] })); return; }
      if (u.pathname === '/api/training/yue2-batch/b1/items' || u.pathname === '/api/training/yue2-batch/f1/items') { batches.push({ to: u.pathname, ...JSON.parse(body) }); res.end('{"ok":true}'); return; }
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
    assert.match(items[1].error ?? '', /latent encoder flash-latent-encoder-ms2-f16/);
    assert.equal(items[2].status, 'queued');
    assert.deepEqual(batches, [{ datasetIds: ['ds-ok'], recipe: { trainDit: true, recipe: { steps: 20, saveEvery: 10 }, prepare: { modelWrittenPlans: true } } }]);

    // DiT requested, DiT weights missing there: refused before queueing.
    const until = async () => { for (let i = 0; i < 300 && getDispatch(w.name)?.running !== false; i++) await new Promise(r => setTimeout(r, 10)); };
    startDispatch(w, { family: 'flash', datasetIds: ['ds-nodit'], lyricTiming: false, recipe: { trainDit: true } });
    await until();
    assert.match(getDispatch(w.name)!.items[0].error ?? '', /no Flash DiT training weights/);

    startDispatch(w, { family: 'flash', datasetIds: ['ds-ok'], lyricTiming: false,
      recipe: { lm: 'flash-lm-king-balance-bf16.gguf', recipe: {} } });
    await until();
    assert.match(getDispatch(w.name)!.items[0].error ?? '', /does not have the selected Flash training LM/);
    startDispatch(w, { family: 'flash', datasetIds: ['ds-ok'], lyricTiming: false, recipe: { lm, recipe: {} } });
    await until();
    assert.deepEqual(batches.at(-1), { datasetIds: ['ds-ok'], recipe: { lm, recipe: {} } });

    // Two more submissions before the first push finishes, before we have a batch id.
    batches.length = 0;
    const input = { family: 'flash' as const, lyricTiming: false, recipe: { trainDit: true, preview: { songId: 'x' }, prepare: { gpuUuid: 'a' } } };
    startDispatch(w, { ...input, datasetIds: ['ds-ok'] });
    const rejected = startDispatch(w, { ...input, datasetIds: ['ds-other'], recipe: { ...input.recipe, trainDit: false } });
    startDispatch(w, { ...input, datasetIds: ['ds-join'], recipe: { prepare: { gpuUuid: 'b' }, preview: { songId: 'y' }, trainDit: true } });
    await until();
    assert.match('error' in rejected ? rejected.error : '', /another recipe/);
    assert.deepEqual(getDispatch(w.name)!.items.map(i => i.datasetId), ['ds-ok', 'ds-join']);
    assert.deepEqual(batches.at(-1), { to: '/api/training/yue2-batch/b1/items', datasetIds: ['ds-join'] });

    // Someone else's running Flash batch: joined only with the same recipe.
    batches.length = 0;
    foreign = { trainDit: true, recipe: { steps: 40, saveEvery: 10 } };
    startDispatch(w, { family: 'flash', datasetIds: ['ds-other'], lyricTiming: false, recipe: { trainDit: true, recipe: { steps: 20, saveEvery: 10 } } });
    await until();
    assert.match(getDispatch(w.name)!.items[0].error ?? '', /another recipe/);
    assert.deepEqual(batches, []);
    startDispatch(w, { family: 'flash', datasetIds: ['ds-join'], lyricTiming: false, recipe: { gpuUuid: 'GPU-here', trainDit: true, recipe: { saveEvery: 10, steps: 40 } } });
    await until();
    assert.equal(getDispatch(w.name)!.items[0].status, 'queued');
    assert.deepEqual(batches, [{ to: '/api/training/yue2-batch/f1/items', datasetIds: ['ds-join'] }]);
  } finally { server.closeAllConnections(); server.close(); }
});

test('a manifest newer than the listed rungs waits for the next pass; live state and a queued dataset come from the reply', async () => {
  dataset('ds-next', 'next', path.join(root, 'src', 'next'));
  const name = 'album-20261216-233000';
  const run: FakeFlash = { run: name, datasetId: 'ds-album', live: true, files: {
    'hotstep-run.json': file(manifest(name, 'ds-album')),
    'adapter-step000010.safetensors': file('LM-10'),
  } };
  const served = { mtime: { 'hotstep-run.json': 5000 } as Record<string, number>,
    batches: [{ family: 'flash', status: 'running', items: [{ datasetId: 'ds-album', status: 'running' }, { datasetId: 'ds-next', status: 'pending' }] }] };
  const fake = await fakeWorker([run], new Set(), served);
  const w = { name: 'StaleW', url: fake.url };
  try {
    const first = await syncYue2Mirror(w);
    assert.equal(first.lastError, null);
    assert.equal(first.pendingFiles, 1);
    assert.equal(fs.existsSync(path.join(flashRunDir(name), 'hotstep-run.json')), false);
    assert.equal(readFlashRun(name), null);
    assert.equal(flashRunLiveOnWorker(name), true);
    assert.equal(flashDatasetOnWorker('ds-next'), true);

    served.mtime = {};
    served.batches = [];
    run.live = false;
    const second = await syncYue2Mirror(w);
    assert.equal(second.lastError, null);
    assert.deepEqual(readFlashRun(name)?.steps, [10]);
    assert.equal(flashDatasetOnWorker('ds-next'), false);
    assert.equal(flashRunLiveOnWorker(name), false);
  } finally { fake.close(); }
});

test('a worker without manifest checksums cannot start a partial Flash copy', async () => {
  const name = 'legacy-20261216-233000';
  dataset('ds-legacy', 'legacy', path.join(root, 'src', 'legacy'));
  const files = { 'hotstep-run.json': file(manifest(name, 'ds-legacy')), 'songs.json': file('[]') };
  const fake = await fakeWorker([{ run: name, datasetId: 'ds-legacy', live: false, files }], new Set(), { legacy: true });
  try {
    const status = await syncYue2Mirror({ name: 'LegacyW', url: fake.url });
    assert.match(status.lastError ?? '', /missing Flash manifest checksum/);
    assert.deepEqual(fake.gets, []);
    assert.equal(fs.existsSync(flashRunDir(name)), false);
  } finally { fake.close(); }
});

test('the final copy stays active and a changed manifest with identical size and mtime waits for a new listing', async () => {
  const name = 'copy-20261216-233001';
  const id = 'ds-copy';
  dataset(id, 'copy', path.join(root, 'src', 'copy'));
  const rel = 'hotstep-run.json';
  const run: FakeFlash = { run: name, datasetId: id, live: true, files: { [rel]: file(manifest(name, id)) } };
  const during: boolean[] = [];
  const fake = await fakeWorker([run], new Set(), { onGet: () => {
    if (run.live) return;
    during.push(flashDatasetOnWorker(id));
    if (during.length === 1) run.files[rel].buf = Buffer.from(manifest(name, id, { outcome: 'finished' }));
  } });
  const w = { name: 'CopyW', url: fake.url };
  try {
    await syncYue2Mirror(w);
    run.live = false;
    run.files[rel] = file(manifest(name, id, { outcome: 'finished', createdAt: 2 }), 2000);
    const stale = await syncYue2Mirror(w);
    assert.equal(stale.pendingFiles, 1);
    assert.equal(readFlashRun(name)?.manifest.outcome, undefined);
    assert.equal(flashDatasetOnWorker(id), true);
    await syncYue2Mirror(w);
    assert.deepEqual(during, [true, true]);
    assert.equal(flashDatasetOnWorker(id), false);
    assert.equal(readFlashRun(name)?.manifest.outcome, 'finished');
    // The ledger must also distinguish equal timestamps on successive passes.
    run.files[rel] = file(manifest(name, id, { outcome: 'finished', createdAt: 3 }), 2000);
    await syncYue2Mirror(w);
    assert.equal(readFlashRun(name)?.manifest.createdAt, 3);
  } finally { fake.close(); }
});

for (const rel of ['.mirror.json', 'hotstep-run.json', 'flash-mirror.json']) {
  test(`the controller refuses a linked ${rel} before reading or copying`, async () => {
    const id = rel.split('.')[0] || 'ledger';
    const name = `${id}-20261216-233002`;
    dataset(id, id, path.join(root, 'src', id));
    const files = { 'hotstep-run.json': file(manifest(name, id)) };
    const fake = await fakeWorker([{ run: name, datasetId: id, live: false, files }]);
    const w = { name: id, url: fake.url };
    const dest = path.join(rel === 'flash-mirror.json' ? process.env.TRAINING_DIR! : flashRunDir(name), rel);
    const outside = path.join(root, id + '.json');
    try {
      await syncYue2Mirror(w);
      fs.renameSync(dest, outside);
      fs.linkSync(outside, dest);
      fake.gets.length = 0;
      files['hotstep-run.json'].mtimeMs++;
      const status = await syncYue2Mirror(w);
      assert.match(status.lastError ?? '', /link/);
      assert.deepEqual(fake.gets, []);
    } finally { fake.close(); fs.rmSync(outside, { force: true }); }
  });
}

test('a linked run folder here is refused and nothing is written through it', async () => {
  const name = 'album-20261216-234000';
  const fake = await fakeWorker([{ run: name, datasetId: 'ds-album', live: false, files: {
    'hotstep-run.json': file(manifest(name, 'ds-album')), 'previews/step000010.wav': file('W'), 'previews/step000010.wav.json': file('{}') } }]);
  const w = { name: 'LinkW', url: fake.url };
  const elsewhere = path.join(root, 'elsewhere');
  fs.mkdirSync(elsewhere, { recursive: true });
  try {
    // The first pass claims the run; then its previews folder is swapped for a junction.
    await syncYue2Mirror(w);
    fs.rmSync(path.join(flashRunDir(name), 'previews'), { recursive: true, force: true });
    fs.symlinkSync(elsewhere, path.join(flashRunDir(name), 'previews'), 'junction');
    fake.gets.length = 0;
    const ledger = path.join(flashRunDir(name), '.mirror.json');
    fs.writeFileSync(ledger, '{}');
    const s = await syncYue2Mirror(w);
    assert.match(s.lastError ?? '', /is a link/);
    assert.deepEqual(fake.gets, []);
    assert.deepEqual(fs.readdirSync(elsewhere), []);
  } finally { fake.close(); }
});

test('the recipe a joined Flash batch stores is compared without key order, the preview track or resumeRun', () => {
  const sent = { trainDit: true, recipe: { steps: 20, saveEvery: 10 }, preview: { enabled: true, songId: 's1' }, resumeRun: 'x' };
  assert.equal(sameFlashRecipe({ preview: { enabled: true }, recipe: { saveEvery: 10, steps: 20 }, trainDit: true }, sent), true);
  assert.equal(sameFlashRecipe({ preview: { enabled: true }, recipe: { saveEvery: 10, steps: 40 }, trainDit: true }, sent), false);
  assert.equal(sameFlashRecipe(undefined, sent), false);
});

// ── Review: a run that trained DiT alongside keeps its rung takes in the DiT folder ──

test('the ladder of a run that trained DiT alongside plays the DiT folder takes, the base from the LM folder', () => {
  dataset('ds-ladder', 'ladder', path.join(root, 'src', 'ladder'));
  const name = 'ladder-20261217-010000';
  const lm = flashRunDir(name), dit = flashDitRunDir(name);
  put(path.join(lm, 'hotstep-run.json'), manifest(name, 'ds-ladder', { datasetSlug: 'ladder', outcome: 'finished', dit: { encoderId: 'enc', state: 'finished' } }));
  put(path.join(lm, 'adapter-step000010.safetensors'), 'LM');
  const take = (step: number, base = false) => JSON.stringify({ id: `t${step}`, step, base, seed: 1, extra: false, ts: step, seconds: 1, caption: '' });
  put(path.join(lm, 'previews', 'base.wav'), 'W'); put(path.join(lm, 'previews', 'base.wav.json'), take(0, true));
  put(path.join(dit, 'adapter-step000010.safetensors'), 'DIT');
  put(path.join(dit, 'previews', 'step000010.wav'), 'W'); put(path.join(dit, 'previews', 'step000010.wav.json'), take(10));
  const ladder = flashLadder('ds-ladder', name);
  assert.deepEqual(ladder.previews.map(p => [p.step, p.audioUrl.includes('stage=dit')]), [[0, false], [10, true]]);
});
