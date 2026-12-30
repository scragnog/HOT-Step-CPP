import { test, type TestContext } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { config } from '../../config.js';
import { flashBackend } from '../backends/flash/index.js';
import { runAceGeneration } from '../backends/ace/generate.js';
import { runHeartmulaGeneration } from '../backends/heartmula/generate.js';
import { runYue2Generation, type Yue2GenerationDeps } from '../backends/yue2/generate.js';
import type { GenerationContext } from '../backends/types.js';
import { listGpusSync, type NvidiaGpu } from '../gpuDevices.js';
import { requireAdapterFiles } from './adapterFiles.js';
import type { GenerationJob } from './jobTypes.js';

function scratch(t: TestContext) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'adapter-files-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const touch = (...parts: string[]) => {
    const file = path.join(dir, ...parts);
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, 'x');
    return file;
  };
  return { dir, touch, gone: path.join(dir, 'moved', 'singer.safetensors') };
}

const signal = new AbortController().signal;

test('files, adapter folders, registry names and empty slots pass; anything gone is named', t => {
  const { dir, touch, gone } = scratch(t);
  const check = (...paths: Array<string | undefined>) =>
    requireAdapterFiles('ACE-Step', paths.map(p => ({ slot: 'DiT', path: p })));
  check(touch('a.safetensors'), path.dirname(touch('peft', 'adapter_model.safetensors')),
    path.dirname(touch('lokr', 'lokr_weights.safetensors')), 'singer.safetensors', 'lm/singer', '', undefined);
  fs.mkdirSync(path.join(dir, 'empty'));
  assert.throws(() => check(path.join(dir, 'empty')), /DiT adapter not found: empty /);
  assert.throws(() => check(gone, 'D:\\loras\\old.safetensors'), (err: Error) => {
    assert.ok(err.message.includes(`ACE-Step DiT adapter not found: singer.safetensors (${gone})`), err.message);
    assert.ok(err.message.includes('old.safetensors (D:\\loras\\old.safetensors)'), err.message);
    return true;
  });
});

test('every backend that takes adapters stops before its engine is asked to render', async t => {
  const { gone } = scratch(t);
  const routes: string[] = [];
  t.mock.method(globalThis, 'fetch', async (input: string | URL | Request) => {
    routes.push(new URL(String(input)).pathname);
    return Response.json({});
  });
  const ctx = (envelope: object) => ({ envelope, signal, attempt: { effective: {}, engineJobIds: [] },
    hooks: { onEngineJob() {} }, pollUntilDone: async () => assert.fail('nothing was submitted') }) as unknown as GenerationContext;
  const make = (id: string, params: object, envelope: object = {}) =>
    ({ id, status: 'running', params: { caption: 'folk', ...params }, envelope: { models: {}, options: {}, ...envelope } }) as unknown as GenerationJob;

  for (const [slot, params] of [['DiT', { loraPath: gone }], ['DiT', { loraStack: [{ path: gone }] }], ['LM', { lmAdapter: gone, cacheLmCodes: false }]] as const) {
    const job = make('ace-gone', params);
    await runAceGeneration(job, { signal, pollUntilDone: async () => assert.fail('nothing was submitted') });
    assert.equal(job.status, 'failed');
    assert.ok(job.error?.startsWith(`ACE-Step ${slot} adapter not found: singer.safetensors (${gone})`), job.error);
  }
  for (const [slot, key] of [['AR', 'lm_adapter_ar'], ['NAR', 'lm_adapter_nar']]) {
    const job = make('yue2-gone', {}, { backendId: 'yue2', models: { [key]: gone } });
    await runYue2Generation(job, { signal } as unknown as Yue2GenerationDeps);
    assert.equal(job.status, 'failed');
    assert.ok(job.error?.startsWith(`YuE2 ${slot} adapter not found: singer.safetensors (${gone})`), job.error);
  }
  const hm = make('hm-gone', {}, { options: { heartmula: { tags: 'folk', adapter: gone, seed: 1 } } });
  await runHeartmulaGeneration(hm, ctx(hm.envelope));
  assert.equal(hm.status, 'failed');
  assert.ok(hm.error?.startsWith('HeartMuLa LM adapter not found: singer.safetensors'), hm.error);
  for (const [slot, key] of [['LM', 'flashLmAdapter'], ['DiT', 'flashDitAdapter'], ['Plan', 'flashPlanAdapter']]) {
    const envelope = { common: { caption: 'folk', lyrics: '', seed: 1 }, models: {}, options: { flash: { [key]: gone } } };
    await assert.rejects(flashBackend.generate(make('flash-gone', {}, envelope), ctx(envelope)),
      new RegExp(`^Error: Flash ${slot} adapter not found: singer\\.safetensors`));
  }
  assert.deepEqual(routes.filter(r => r !== '/mm3/unload'), []);
});

test('ACE: a waiting job whose sound adapter moved is left out of the shared LM pass, and fails alone', async t => {
  const { gone } = scratch(t);
  // A card big enough to share a pass, whatever this machine has.
  const gpus = listGpusSync();
  gpus.splice(0, gpus.length, { memoryMB: 32_000 } as NvidiaGpu);
  const { lmMaxBatch, draftLm, keepLoaded } = config.aceServer;
  t.after(() => { Object.assign(config.aceServer, { lmMaxBatch, draftLm, keepLoaded }); });
  Object.assign(config.aceServer, { lmMaxBatch: 4, draftLm: '', keepLoaded: false });

  const make = (id: string, params: object = {}) => ({ id, status: 'pending', envelope: {},
    params: { caption: id, cacheLmCodes: false, ...params } }) as unknown as GenerationJob;
  const lead = make('lead'), moved = make('moved', { loraPath: gone }), good = make('good');
  let planned: string[] = [];
  let synths = 0;
  t.mock.method(globalThis, 'fetch', async (input: string | URL | Request, init?: RequestInit) => {
    const url = new URL(String(input));
    if (url.pathname === '/lm') {
      planned = (JSON.parse(String(init?.body)) as Array<{ caption: string }>).map(r => r.caption);
      return Response.json({ id: 'lm' });
    }
    if (url.pathname === '/job') return Response.json(planned.map(caption => ({ caption, audio_codes: '1,2,3' })));
    if (url.pathname === '/synth') { synths++; return new Response('test engine', { status: 400 }); }
    return Response.json({});
  });
  const deps = { signal, pollUntilDone: async () => {} };
  await runAceGeneration(lead, { ...deps, pendingJobs: () => [moved, good] });
  assert.deepEqual(planned, ['lead', 'good']);
  assert.equal(synths, 1, 'the lead still reaches synthesis');
  assert.ok(good.aceLmShare && await good.aceLmShare.plans, 'the other follower gets its plan');
  assert.equal(moved.aceLmShare, undefined);
  assert.equal(moved.status, 'pending');

  await runAceGeneration(moved, deps);
  assert.equal(moved.status, 'failed');
  assert.match(moved.error ?? '', /^ACE-Step DiT adapter not found: singer\.safetensors/);
  assert.equal(synths, 1);
});

test('YuE2: a claimed follower whose adapter is gone fails alone and the rest of the batch renders', async t => {
  const { touch } = scratch(t);
  const adapter = touch('singer.safetensors');
  // Members share their adapter paths, so the lead's own check covers them
  // unless the file goes between the two: fail the second job's lookups only.
  const make = (id: string, status: string) => ({ id, userId: 'u', status,
    params: { caption: id, yue2AutoReplan: false, yue2Cot: 'off' },
    envelope: { backendId: 'yue2', models: { lm_adapter_nar: adapter }, options: {} } }) as unknown as GenerationJob;
  const lead = make('lead', 'running'), moved = make('moved', 'pending'), good = make('good', 'pending');
  const stat = fs.statSync;
  t.mock.method(fs, 'statSync', ((file: fs.PathLike, ...rest: []) => {
    if (String(file) === adapter && moved.coalescedInto && moved.status === 'running' && good.stage !== 'checked') {
      good.stage = 'checked';
      throw Object.assign(new Error('gone'), { code: 'ENOENT' });
    }
    return stat(file, ...rest);
  }) as typeof fs.statSync);
  let songs: unknown[] = [];
  t.mock.method(globalThis, 'fetch', async (input: string | URL | Request, init?: RequestInit) => {
    const url = new URL(String(input));
    if (url.pathname === '/yue2/props') return Response.json({ max_lm_batch: 4, max_plan_batch: 4 });
    if (url.pathname === '/yue2/synth') {
      songs = JSON.parse(String(init?.body)).songs;
      return Response.json({ error: 'test engine' }, { status: 400 });
    }
    return Response.json({});
  });
  await runYue2Generation(lead, { signal, pendingJobs: () => [moved, good],
    pollUntilDone: async () => {} } as unknown as Yue2GenerationDeps);
  assert.equal(moved.status, 'failed');
  assert.match(moved.error ?? '', /^YuE2 NAR adapter not found: singer\.safetensors/);
  assert.equal(songs.length, 2, 'lead and the good follower were submitted together');
  assert.notEqual(good.status, 'failed');
});
