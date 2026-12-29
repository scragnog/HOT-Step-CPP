// What this guards: card hs-daw-v1-compat-gate-1219, round 2. POST /api/v1/daw/generate refuses a solver,
// scheduler or guidance_mode the engine does not list, with a 422 `unsupported_option` that names the
// valid ids, and it does so BEFORE any upstream call, so a typo no longer reaches the engine as a silent
// default. Source of truth is the same plugin registry the capabilities document publishes.
// Contract: names in the registry pass and are forwarded unchanged; the composite/beta:/power: scheduler
// forms the UI builds are judged by their prefix; a kind with an empty or unreadable registry is NOT
// gated (the facade cannot judge, so it never blocks a request on missing information).
// Run: npx tsx --test src/services/daw/dawPluginGate.test.ts
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import express from 'express';

process.env.DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), 'daw-gate-'));
delete process.env.HOTSTEP_DAW_KEY;
const { default: dawRouter, dawBodyErrorHandler } = await import('../../routes/dawV1.js');
const { __setCaller } = await import('./dawFacade.js');

const app = express();
app.use(express.json({ limit: '50mb' }));
app.use('/api/v1/daw', dawRouter, dawBodyErrorHandler);
const server = http.createServer(app);
await new Promise<void>((r) => server.listen(0, '127.0.0.1', r));
const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}/api/v1/daw`;
test.after(() => { server.close(); });

const REGISTRY = {
  solvers: [{ name: 'euler', display: 'Euler', params: [] }, { name: 'sde', display: 'SDE', params: [] }],
  schedulers: [{ name: 'linear', display: 'Linear', params: [] }, { name: 'beta57', display: 'Beta57', params: [] }],
  guidance: [{ name: 'apg', display: 'APG', params: [] }],
  postprocess: [],
};
let registry: any = REGISTRY; // null = /api/plugins down
let posts: any[] = [];
__setCaller(async (method, route, body) => {
  if (route === '/api/backends') return { status: 200, data: { activeId: 'ace' } };
  if (route === '/api/plugins') return registry === null ? { status: 503, data: { error: 'down' } } : { status: 200, data: registry };
  if (method === 'POST' && route === '/api/generate') { posts.push(body); return { status: 200, data: { jobId: 'up0' } }; }
  return { status: 404, data: { error: route } };
});

async function gen(extra: Record<string, unknown>) {
  posts = [];
  const res = await fetch(`${base}/generate`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ mode: 'text2music', caption: 'x', ...extra }) });
  return { status: res.status, body: await res.json() as any };
}

test('an unknown solver is refused with 422 unsupported_option, naming the valid ids, before any upstream call', async () => {
  registry = REGISTRY;
  const { status, body } = await gen({ solver: 'eulr' });
  console.log('PASS/FAIL bad solver:', status, JSON.stringify(body), 'upstream posts=', posts.length);
  assert.equal(status, 422);
  assert.equal(body.error.code, 'unsupported_option');
  assert.match(body.error.message, /solver/);
  assert.match(body.error.message, /euler/);
  assert.match(body.error.message, /sde/);
  assert.equal(posts.length, 0, 'a refused request must not reach the engine');
});

test('an unknown scheduler is refused 422', async () => {
  registry = REGISTRY;
  const { status, body } = await gen({ scheduler: 'zigzag' });
  console.log('PASS/FAIL bad scheduler:', status, body?.error?.code, 'posts=', posts.length);
  assert.equal(status, 422);
  assert.equal(body.error.code, 'unsupported_option');
  assert.equal(posts.length, 0);
});

test('an unknown guidance_mode is refused 422', async () => {
  registry = REGISTRY;
  const { status, body } = await gen({ guidance_mode: 'turbocfg' });
  console.log('PASS/FAIL bad guidance:', status, body?.error?.code, 'posts=', posts.length);
  assert.equal(status, 422);
  assert.equal(body.error.code, 'unsupported_option');
  assert.equal(posts.length, 0);
});

test('names the registry lists pass and reach the engine unchanged', async () => {
  registry = REGISTRY;
  const { status } = await gen({ solver: 'sde', scheduler: 'beta57', guidance_mode: 'apg' });
  const p = posts[0] ?? {};
  console.log('PASS/FAIL good names:', status, JSON.stringify({ inferMethod: p.inferMethod, scheduler: p.scheduler, guidanceMode: p.guidanceMode }));
  assert.equal(status, 202);
  assert.equal(posts.length, 1);
  assert.deepEqual([p.inferMethod, p.scheduler, p.guidanceMode], ['sde', 'beta57', 'apg']);
});

test('the UI composite scheduler forms are judged by their prefix', async () => {
  registry = REGISTRY;
  const ok = await gen({ scheduler: 'beta57:0.5,0.5' });
  const ok2 = await gen({ scheduler: 'composite:linear,beta57,0.5,0.5' });
  const bad = await gen({ scheduler: 'nope:1,2' });
  console.log('PASS/FAIL prefix:', ok.status, ok2.status, bad.status);
  assert.equal(ok.status, 202, 'beta57: prefix is a registry scheduler');
  assert.equal(ok2.status, 202, 'composite is the UI two-stage form, not a Lua plugin');
  assert.equal(bad.status, 422);
});

test('a request that sets none of the three is untouched, even with the registry down', async () => {
  registry = null;
  const { status } = await gen({});
  console.log('PASS/FAIL none set, registry down:', status);
  assert.equal(status, 202);
});

test('with the registry unreadable or empty nothing is gated: the facade cannot judge', async () => {
  registry = null;
  const down = await gen({ solver: 'anything' });
  registry = { solvers: [], schedulers: [], guidance: [], postprocess: [] };
  const empty = await gen({ solver: 'anything', scheduler: 'whatever', guidance_mode: 'whatever' });
  console.log('PASS/FAIL ungated:', down.status, empty.status);
  assert.equal(down.status, 202);
  assert.equal(empty.status, 202);
});

test('a kind the registry lists nothing for is not gated while the other kinds are', async () => {
  registry = { solvers: REGISTRY.solvers, schedulers: [], guidance: [], postprocess: [] };
  const free = await gen({ scheduler: 'anything', guidance_mode: 'anything' });
  const gated = await gen({ solver: 'nope' });
  console.log('PASS/FAIL per-kind:', free.status, gated.status);
  assert.equal(free.status, 202);
  assert.equal(gated.status, 422);
});
