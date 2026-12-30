// DAW v1 exposes the capabilities document separately from the status response.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import express from 'express';

const dataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'daw-caps-'));
process.env.DATA_DIR = dataDir;
delete process.env.HOTSTEP_DAW_KEY;
const { default: dawRouter, dawBodyErrorHandler } = await import('../../routes/dawV1.js');
const { __setCaller } = await import('./dawFacade.js');
const { STEM_TRACK_NAMES } = await import('../../contracts/stemSeparation.js');
const { SEED_MAX } = await import('./dawSchema.js');

const app = express();
app.use(express.json({ limit: '50mb' }));
app.use('/api/v1/daw', dawRouter, dawBodyErrorHandler);
const server = http.createServer(app);
await new Promise<void>((r) => server.listen(0, '127.0.0.1', r));
const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}/api/v1/daw`;
test.after(() => {
  server.close();
  fs.rmSync(dataDir, { recursive: true, force: true });
});

let manifest: any = null; // what the stubbed /api/capabilities answers; null = upstream down
__setCaller(async (_method, route) => {
  if (route === '/api/health') return { status: 200, data: { aceServer: { status: 'ok' }, engine: { ready: true, bootStatus: 'ready' }, version: '9.9.9' } };
  if (route === '/api/models') return { status: 200, data: { models: { dit: ['acestep-v15-turbo.gguf', 'acestep-v15-base-q8.gguf'] }, defaults: { synth_model: 'acestep-v15-turbo.gguf' } } };
  if (route === '/api/capabilities') {
    if (manifest === null) return { status: 503, data: { error: 'down' } };
    return { status: 200, data: manifest };
  }
  if (route === '/api/backends') return { status: 200, data: { activeId: manifest?.backend ?? 'ace' } };
  return { status: 404, data: { error: route } };
});

const ACE = { backend: 'ace', features: { stems: true, lyrics: true, lego: true, repaint: true } };
const SA3 = { backend: 'sa3', features: { stems: false } };

async function get(p: string, headers: Record<string, string> = {}) {
  const res = await fetch(base + p, { headers });
  return { status: res.status, body: await res.json() as any };
}

test('capabilities answers 200 with the v2 envelope: capabilities_schema 2 beside api 1', async () => {
  manifest = ACE;
  const { status, body } = await get('/capabilities');
  assert.equal(status, 200);
  assert.equal(body.capabilities_schema, 2);
  assert.equal(body.api, 1, 'the facade version is unchanged: v1 clients keep reading api:1');
  assert.equal(body.backend, 'ace');
});

test('modes lists every DAW mode with needs_source and supported, and marks complete unsupported', async () => {
  manifest = ACE;
  const { body } = await get('/capabilities');
  const byId = Object.fromEntries(body.modes.map((m: any) => [m.id, m]));
  assert.deepEqual(Object.keys(byId).sort(), ['complete', 'lego', 'repaint', 'stems', 'text2music']);
  assert.equal(byId.text2music.needs_source, false);
  assert.equal(byId.lego.needs_source, true);
  assert.equal(byId.repaint.needs_source, true);
  assert.equal(byId.complete.supported, false, "parseDawRequest rejects 'complete', so the document must not advertise it");
  assert.equal(byId.text2music.supported, true);
  assert.equal(byId.lego.supported, true);
  assert.equal(byId.repaint.supported, true);
});

test('lego and repaint follow the backend feature flags', async () => {
  manifest = { backend: 'yue2', features: { lego: false, repaint: false } };
  const { body } = await get('/capabilities');
  assert.deepEqual(body.modes.filter((m: any) => m.supported).map((m: any) => m.id), ['text2music']);
});

test('limits carry the real request bounds (seed 0..SEED_MAX, blend 0..1, steps >= 1)', async () => {
  manifest = ACE;
  const { body } = await get('/capabilities');
  assert.equal(body.limits.seed_max, SEED_MAX);
  assert.equal(body.limits.seed_max, 4294967295);
  assert.deepEqual(body.limits.seed_blend, [0, 1]);
  assert.deepEqual(body.limits.cover_strength, [0, 1]);
  assert.equal(body.limits.steps_min, 1);
  assert.equal(body.limits.guidance_min, 0);
});

test('stems: supported with the real track names on ACE with the stems flag; absent on other backends', async () => {
  manifest = ACE;
  const on = (await get('/capabilities')).body;
  assert.equal(on.stems.supported, true);
  assert.equal(on.modes.find((m: any) => m.id === 'stems').supported, true);
  assert.deepEqual(on.stems.names, [...STEM_TRACK_NAMES]);
  manifest = SA3;
  const off = (await get('/capabilities')).body;
  assert.equal(off.backend, 'sa3');
  assert.equal(off.stems.supported, false);
  assert.deepEqual(off.stems.names, []);
});

test('YuE2 cannot extract stems through the DAW API', async () => {
  manifest = { backend: 'yue2', features: { stems: false, extract: false } };
  const { body } = await get('/capabilities');
  assert.equal(body.backend, 'yue2');
  assert.equal(body.features.stems, false);
  assert.deepEqual(body.stems, { supported: false, names: [] });
  assert.equal(body.modes.find((m: any) => m.id === 'stems').supported, false);
});

test('the backend feature flags pass through, and installed DiT kinds are listed', async () => {
  manifest = ACE;
  const { body } = await get('/capabilities');
  assert.deepEqual(body.features, ACE.features);
  assert.deepEqual(body.dit_models.map((m: any) => m.kind).sort(), ['base', 'turbo']);
});

test('upstream capabilities down: still 200, backend null, no features, stems unsupported (never throws upward)', async () => {
  manifest = null;
  const { status, body } = await get('/capabilities');
  assert.equal(status, 200);
  assert.equal(body.capabilities_schema, 2);
  assert.equal(body.backend, null);
  assert.deepEqual(body.features, {});
  assert.equal(body.stems.supported, false);
});

test('v1 clients unaffected: GET /status keeps api:1, its capabilities manifest, and gains no v2 keys', async () => {
  manifest = ACE;
  const { status, body } = await get('/status');
  assert.equal(status, 200);
  assert.equal(body.api, 1);
  assert.equal(body.capabilities.backend, 'ace', 'status still carries the raw backend manifest');
  assert.ok(!('capabilities_schema' in body), 'status must not grow the v2 field');
  assert.ok(!('modes' in body) && !('limits' in body), 'status must not grow v2 sections');
  for (const k of ['api', 'ace_server_alive', 'ready', 'boot_status', 'version', 'loaded_model', 'dit_models', 'non_turbo_available', 'base_available', 'capabilities', 'eta', 'eta_by_backend']) {
    assert.ok(k in body, `v1 status key lost: ${k}`);
  }
});

test('the key gate covers /capabilities: 401 without X-DAW-Key, 200 with it', async () => {
  manifest = ACE;
  process.env.HOTSTEP_DAW_KEY = 'test-key-123';
  try {
    const denied = await get('/capabilities');
    const allowed = await get('/capabilities', { 'X-DAW-Key': 'test-key-123' });

    assert.equal(denied.status, 401);
    assert.equal(allowed.status, 200);
    assert.equal(allowed.body.capabilities_schema, 2);
  } finally {
    delete process.env.HOTSTEP_DAW_KEY;
  }
});

test('an unknown DAW path is still a 404 in the DAW envelope', async () => {
  const { status, body } = await get('/capabilities/nope');
  assert.equal(status, 404);
  assert.equal(body.error.code, 'not_found');
});
