// What this guards: card hs-daw-v1-compat-gate-1219, round 1. GET /api/v1/daw/capabilities lists the
// solvers, schedulers and guiders the engine can run, each with a typed parameter schema, so a DAW client
// can build its controls and send only names the engine knows. Source of truth is the Lua plugin
// registry the node server already proxies at /api/plugins.
// Contract: `solvers`, `schedulers`, `guiders` are arrays of {id, display, params[]}; solvers also carry
// the engine flags (nfe, order, stateful, stochastic, needs_model); params are typed (slider has
// min/max/step/default, select has option values, toggle/text have a default); `plugins_available`
// says whether the registry could be read; an unreadable or empty registry gives empty lists and
// plugins_available:false, never an error; capabilities_schema stays 2 (additive section).
// Run: npx tsx --test src/services/daw/dawCapabilitiesPlugins.test.ts
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import express from 'express';

process.env.DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), 'daw-caps-plug-'));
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
  solvers: [
    { name: 'euler', display: 'Euler', nfe: 1, order: 1, stateful: false, stochastic: false, needs_model: true, params: [] },
    {
      name: 'sde', display: 'SDE', nfe: 1, order: 1, stateful: false, stochastic: true, needs_model: true,
      params: [
        { key: 'eta', type: 'slider', label: 'Eta', min: 0, max: 2, step: 0.05, default: 1 },
        { key: 'noise_kind', type: 'select', label: 'Noise', default: 'philox', options: [{ value: 'philox', label: 'Philox' }, { value: 'gauss', label: 'Gauss' }] },
        { key: 'renorm', type: 'toggle', label: 'Renorm', default: true },
      ],
    },
  ],
  schedulers: [{ name: 'linear', display: 'Linear', params: [] }, { name: 'beta57', display: 'Beta57', params: [{ key: 'alpha', type: 'slider', label: 'Alpha', min: 0.1, max: 3, step: 0.1, default: 0.5 }] }],
  guidance: [{ name: 'apg', display: 'APG', params: [{ key: 'momentum', type: 'slider', label: 'Momentum', min: -1, max: 1, step: 0.01, default: -0.75 }] }],
  postprocess: [],
};

let registry: any = REGISTRY; // what the stubbed /api/plugins answers; null = upstream down
__setCaller(async (_method, route) => {
  if (route === '/api/health') return { status: 200, data: { aceServer: { status: 'ok' }, engine: { ready: true, bootStatus: 'ready' }, version: '9.9.9' } };
  if (route === '/api/models') return { status: 200, data: { models: { dit: ['acestep-v15-turbo.gguf'] }, defaults: { synth_model: 'acestep-v15-turbo.gguf' } } };
  if (route === '/api/capabilities') return { status: 200, data: { backend: 'ace', features: {} } };
  if (route === '/api/backends') return { status: 200, data: { activeId: 'ace' } };
  if (route === '/api/plugins') {
    if (registry === null) return { status: 503, data: { error: 'down' } };
    return { status: 200, data: registry };
  }
  return { status: 404, data: { error: route } };
});

async function caps() {
  const res = await fetch(base + '/capabilities');
  return { status: res.status, body: await res.json() as any };
}

test('solvers, schedulers and guiders are listed with ids and display names', async () => {
  registry = REGISTRY;
  const { status, body } = await caps();
  console.log('PASS/FAIL lists:', status, JSON.stringify({ s: body.solvers?.map((x: any) => x.id), sc: body.schedulers?.map((x: any) => x.id), g: body.guiders?.map((x: any) => x.id) }));
  assert.equal(status, 200);
  assert.equal(body.capabilities_schema, 2, 'additive section: the schema number does not move');
  assert.deepEqual(body.solvers.map((x: any) => x.id), ['euler', 'sde']);
  assert.deepEqual(body.schedulers.map((x: any) => x.id), ['linear', 'beta57']);
  assert.deepEqual(body.guiders.map((x: any) => x.id), ['apg']);
  assert.equal(body.solvers[1].display, 'SDE');
  assert.equal(body.plugins_available, true);
});

test('solver descriptors carry the engine flags the client needs', async () => {
  registry = REGISTRY;
  const { body } = await caps();
  const sde = body.solvers.find((x: any) => x.id === 'sde');
  console.log('PASS/FAIL sde flags:', JSON.stringify({ nfe: sde.nfe, order: sde.order, stateful: sde.stateful, stochastic: sde.stochastic, needs_model: sde.needs_model }));
  assert.equal(sde.stochastic, true);
  assert.equal(sde.stateful, false);
  assert.equal(sde.needs_model, true);
  assert.equal(sde.nfe, 1);
  assert.equal(sde.order, 1);
});

test('params are typed: slider range, select option values, toggle default', async () => {
  registry = REGISTRY;
  const { body } = await caps();
  const sde = body.solvers.find((x: any) => x.id === 'sde');
  const byKey = Object.fromEntries(sde.params.map((p: any) => [p.key, p]));
  console.log('PASS/FAIL params:', JSON.stringify(sde.params));
  assert.deepEqual([byKey.eta.type, byKey.eta.min, byKey.eta.max, byKey.eta.step, byKey.eta.default], ['slider', 0, 2, 0.05, 1]);
  assert.deepEqual(byKey.noise_kind.options, ['philox', 'gauss'], 'select exposes the option values, not UI labels');
  assert.equal(byKey.noise_kind.type, 'select');
  assert.equal(byKey.renorm.type, 'toggle');
  assert.equal(byKey.renorm.default, true);
  const alpha = body.schedulers.find((x: any) => x.id === 'beta57').params[0];
  assert.deepEqual([alpha.key, alpha.min, alpha.max], ['alpha', 0.1, 3]);
  assert.equal(body.guiders[0].params[0].default, -0.75);
});

test('an unreadable registry gives empty lists and plugins_available:false, not an error', async () => {
  registry = null;
  const { status, body } = await caps();
  console.log('PASS/FAIL down:', status, JSON.stringify({ s: body.solvers, sc: body.schedulers, g: body.guiders, pa: body.plugins_available }));
  assert.equal(status, 200);
  assert.deepEqual(body.solvers, []);
  assert.deepEqual(body.schedulers, []);
  assert.deepEqual(body.guiders, []);
  assert.equal(body.plugins_available, false);
});

test('an empty registry (server fallback shape) counts as unavailable', async () => {
  registry = { solvers: [], schedulers: [], guidance: [], postprocess: [] };
  const { body } = await caps();
  assert.equal(body.plugins_available, false);
  assert.deepEqual(body.solvers, []);
});
