// What this guards: POST /api/generate/preflight (preflightGeneration). One engine
// fixture per verdict, the backend without an admission model, engine failure, and a
// body generate would refuse. Engine calls go through a fetch stub; nothing reaches
// a live engine and nothing is queued.
// Run: npx tsx --test src/routes/generate.preflight.test.ts
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

process.env.DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), 'route-preflight-'));
const database = await import('../db/database.js');
database.initDb();
const { setEngineReady } = await import('../engineState.js');
const { preflightGeneration } = await import('./generate.js');
const { gpuLaneBusy } = await import('../services/generation/gpuLane.js');

const calls: { route: string; body: any }[] = [];
let reply: (route: string) => Response = () => { throw new Error('test: no engine'); };
const realFetch = globalThis.fetch;
globalThis.fetch = (async (input: any, init?: RequestInit) => {
  const url = String(input instanceof Request ? input.url : input);
  const m = /^https?:\/\/(?:127\.0\.0\.1|localhost):8085(\/[^?]*(?:\?.*)?)$/.exec(url);
  if (!m) return realFetch(input, init);
  calls.push({ route: m[1], body: init?.body ? JSON.parse(String(init.body)) : undefined });
  return reply(m[1]);
}) as typeof fetch;
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
const GiB = 2 ** 30;

setEngineReady(true, 'test');
const heartmula = { backendOverride: 'heartmula', tags: 'pop, piano', lyrics: '[verse]\nhello', duration: 60 };
const mm3 = { backendOverride: 'minimax-m3', caption: 'synth pop, female vocal', lyrics: '', mm3DitBackend: 'ggml' };

test.beforeEach(() => { calls.length = 0; });

test('HeartMuLa fits: the mapped wire goes to /heartmula/preflight', async () => {
  reply = () => json({ verdict: 'fits', need_bytes: 10.5 * GiB, free_bytes: 20 * GiB, reclaimable_bytes: 0, phase: 'lm', detail: '' });
  const r = await preflightGeneration(heartmula, 'user-1');
  assert.deepEqual(r, { ok: true, preflight: { verdict: 'fits', estimateGb: 10.5, freeGb: 20 } });
  assert.equal(calls.length, 1);
  assert.equal(calls[0].route, '/heartmula/preflight');
  assert.equal(calls[0].body.tags, 'pop, piano');
  assert.equal(calls[0].body.duration_s, 60);
  assert.equal(gpuLaneBusy(), false, 'nothing queued');
});

test('HeartMuLa passes: detail kept', async () => {
  reply = () => json({ verdict: 'passes', need_bytes: 12 * GiB, free_bytes: 8 * GiB, reclaimable_bytes: 9 * GiB, phase: 'lm',
    detail: 'idle models of other backends are unloaded first' });
  const r = await preflightGeneration(heartmula, 'user-1');
  assert.deepEqual(r, { ok: true, preflight: { verdict: 'passes', estimateGb: 12, freeGb: 8,
    detail: 'idle models of other backends are unloaded first' } });
});

test('MM3 refused: the /mm3/synth body goes to /mm3/preflight', async () => {
  reply = () => json({ verdict: 'refused', need_bytes: 30 * GiB, free_bytes: 20 * GiB, budget_bytes: 22 * GiB,
    detail: 'planning does not fit even with the planner cache at Q8_0' });
  const r = await preflightGeneration(mm3, 'user-1');
  assert.deepEqual(r, { ok: true, preflight: { verdict: 'refused', estimateGb: 30, freeGb: 20,
    detail: 'planning does not fit even with the planner cache at Q8_0' } });
  assert.deepEqual(calls.map(c => c.route), ['/mm3/preflight']);
  assert.equal(calls[0].body.caption, 'synth pop, female vocal');
  assert.equal(calls[0].body.dit_backend, 'ggml');
});

const { mm3DitBackend: _, ...mm3Auto } = mm3;

test('MM3 default renderer, cold props cache: unknown, and no engine call', async () => {
  // Runs before anything fills the cache. Guessing ggml would under-budget a
  // TensorRT render by 1 GiB under keep-loaded.
  const r = await preflightGeneration(mm3Auto, 'user-1');
  assert.deepEqual(r, { ok: true, preflight: { verdict: 'unknown', detail: 'the MM3 renderer is not known yet; ask again in a moment' } });
  assert.equal(calls.length, 0);
});

test('MM3 unknown (GPU busy), default renderer: resolves from the cache, never GET /mm3/props', async () => {
  const { mm3Props } = await import('../services/backends/minimax/client.js');
  reply = () => json({ dit_runtime: { available: true } });
  await mm3Props();  // fills the last-good cache: TensorRT available
  calls.length = 0;
  // /mm3/props waits on a running render's mutex; auto must resolve without it.
  reply = route => route === '/mm3/preflight'
    ? json({ verdict: 'unknown', need_bytes: 0, free_bytes: 0, budget_bytes: 0, detail: 'the GPU is busy with another job' })
    : new Promise<Response>(() => {}) as unknown as Response;
  const r = await preflightGeneration(mm3Auto, 'user-1');
  assert.deepEqual(r, { ok: true, preflight: { verdict: 'unknown', detail: 'the GPU is busy with another job' } });
  assert.deepEqual(calls.map(c => c.route), ['/mm3/preflight']);
  assert.equal(calls[0].body.dit_backend, 'tensorrt');
});

test('ACE admission with nothing named is unknown, never a load', async () => {
  // ACE used to have no admission model at all, so this route answered "no VRAM
  // admission model" and the first sign of a machine that could not hold the
  // model set was the load. It now measures host memory against the model files
  // the request names, taking gaps from the engine's defaults; with neither, the
  // honest answer is unknown and nothing is loaded.
  reply = route =>
    route === '/props'
      ? json({ models: { lm: [], embedding: [], dit: [], vae: [] }, adapters: [], default: {} })
      : json({});
  const r = await preflightGeneration({ backendOverride: 'ace', caption: 'rock' }, 'user-1');
  assert.equal(r.ok, true);
  assert.equal(r.ok && r.preflight.verdict, 'unknown');
  assert.match(r.ok ? r.preflight.detail ?? '' : '', /names no ACE model files/);
  assert.deepEqual(calls.map(c => c.route), ['/props'], 'the defaults come from /props');
  assert.equal(gpuLaneBusy(), false, 'nothing queued or loaded');
});

test('ACE refused when the named model set cannot fit in host memory', async () => {
  // Sparse files: stat() reports the size and no disk is used. The set is sized
  // against this machine's real reading, so the case holds on any host.
  const { readHostMemory } = await import('../services/generation/hostMemory.js');
  const { config } = await import('../config.js');
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'ace-models-'));
  const previous = config.aceServer.models;
  config.aceServer.models = dir;
  const need = readHostMemory().availableBytes + 10 * GiB;
  const names = ['dit.gguf', 'lm.gguf', 'vae.gguf', 'emb.gguf'];
  for (const name of names) {
    fs.writeFileSync(path.join(dir, name), '');
    fs.truncateSync(path.join(dir, name), Math.ceil(need / names.length));
  }
  try {
    const r = await preflightGeneration(
      { backendOverride: 'ace', caption: 'rock', ditModel: 'dit.gguf', lmModel: 'lm.gguf', vaeModel: 'vae.gguf', embeddingModel: 'emb.gguf' },
      'user-1',
    );
    assert.equal(r.ok, true);
    if (!r.ok) return;
    assert.equal(r.preflight.verdict, 'refused');
    const needGb = r.preflight.estimateGb ?? 0;
    const freeGb = r.preflight.freeGb ?? 0;
    assert.ok(needGb > freeGb, `need ${needGb} GiB exceeds the ${freeGb} GiB free reading`);
    assert.match(r.preflight.detail ?? '', /close other applications or unload a model/);
    assert.equal(calls.length, 0, 'a fully named request needs no engine call');
  } finally {
    config.aceServer.models = previous;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('ACE model names cannot escape the models folder', async () => {
  // The names arrive in a request body. A `../` name that points at a real file
  // outside the folder must not be measured: if it were, a body could both
  // probe the disk and fake a refusal.
  const { config } = await import('../config.js');
  const previous = config.aceServer.models;
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'ace-escape-'));
  const dir = path.join(root, 'models');
  fs.mkdirSync(dir);
  for (const name of ['lm.gguf', 'vae.gguf', 'emb.gguf']) fs.writeFileSync(path.join(dir, name), 'x'.repeat(1024));
  const outside = path.join(root, 'outside.gguf');
  fs.writeFileSync(outside, '');
  fs.truncateSync(outside, 90 * GiB);
  config.aceServer.models = dir;
  try {
    const r = await preflightGeneration(
      { backendOverride: 'ace', caption: 'rock', ditModel: '../outside.gguf', lmModel: 'lm.gguf', vaeModel: 'vae.gguf', embeddingModel: 'emb.gguf' },
      'user-1',
    );
    assert.equal(r.ok, true);
    if (!r.ok) return;
    assert.equal(r.preflight.verdict, 'unknown', 'the escaping name is unmeasured, never counted');
    assert.match(r.preflight.detail ?? '', /outside\.gguf/);
    assert.ok((r.preflight.estimateGb ?? 0) < 1, 'the 90 GiB outside file is not part of the estimate');
  } finally {
    config.aceServer.models = previous;
    fs.rmSync(root, { recursive: true, force: true });
  }
});

test('an engine error is unknown, not a failed request', async () => {
  reply = () => json({ error: 'HeartMuLa is not ready', code: 'unavailable' }, 503);
  const r = await preflightGeneration(heartmula, 'user-1');
  assert.deepEqual(r, { ok: true, preflight: { verdict: 'unknown', detail: 'HeartMuLa is not ready' } });
});

test('a body generate would refuse gets the same status, and no engine call', async () => {
  const bad = await preflightGeneration({ backendOverride: 'heartmula', tags: '' }, 'user-1');
  assert.equal(bad.ok, false);
  assert.equal(!bad.ok && bad.status, 400);
  const anon = await preflightGeneration(heartmula, null);
  assert.equal(!anon.ok && anon.status, 401);
  assert.equal(calls.length, 0);
});
