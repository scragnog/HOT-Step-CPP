import test from 'node:test';
import assert from 'node:assert/strict';
import { aceClient, aceKeepLoadedLatched, type AceRequest } from './aceClient.js';

test('a keep_loaded request latches co-residence until the engine restores its policy', async () => {
  const real = globalThis.fetch;
  const seen: string[] = [];
  globalThis.fetch = (async (url: string | URL) => {
    seen.push(String(url));
    const body = String(url).includes('/models/restore-policy') ? { restored: true } : { id: '1' };
    return new Response(JSON.stringify(body), { status: 200, headers: { 'content-type': 'application/json' } });
  }) as typeof fetch;
  try {
    const req = { caption: 'c' } as AceRequest;
    await aceClient.submitLm(req);
    assert.equal(aceKeepLoadedLatched(), false, 'a plain request does not latch');
    await aceClient.submitLm(req, undefined, true);
    assert.equal(aceKeepLoadedLatched(), true);
    await aceClient.submitLm(req);
    assert.equal(aceKeepLoadedLatched(), true, 'a later plain request finds the engine still resident');
    assert.equal(await aceClient.restoreEvictPolicy(), true);
    assert.equal(aceKeepLoadedLatched(), false);
    assert.ok(seen.some(u => u.includes('keep_loaded=1')));
  } finally {
    globalThis.fetch = real;
  }
});

test('the latch is per engine: restoring one worker leaves another latched', async () => {
  const { engineWorkerScope } = await import('../config.js');
  const real = globalThis.fetch;
  globalThis.fetch = (async (url: string | URL) => {
    const body = String(url).includes('/models/restore-policy') ? { restored: true } : { id: '1' };
    return new Response(JSON.stringify(body), { status: 200, headers: { 'content-type': 'application/json' } });
  }) as typeof fetch;
  const A = { scopedUrl: 'http://127.0.0.1:18101' };
  const B = { scopedUrl: 'http://127.0.0.1:18102' };
  const req = { caption: 'c' } as AceRequest;
  try {
    await engineWorkerScope.run(A, () => aceClient.submitLm(req, undefined, true));
    await engineWorkerScope.run(B, () => aceClient.submitLm(req, undefined, true));
    assert.equal(await engineWorkerScope.run(A, () => aceClient.restoreEvictPolicy()), true);
    assert.equal(engineWorkerScope.run(A, () => aceKeepLoadedLatched()), false);
    assert.equal(engineWorkerScope.run(B, () => aceKeepLoadedLatched()), true);
  } finally {
    globalThis.fetch = real;
  }
});

test('a refused probe while the engine is suspended fails at once, without retry or warning', async () => {
  const { stopAceServer } = await import('./aceEngineProcess.js');
  const real = globalThis.fetch;
  const realWarn = console.warn;
  let calls = 0;
  const warns: string[] = [];
  globalThis.fetch = (async () => {
    calls++;
    throw Object.assign(new TypeError('fetch failed'), { cause: { code: 'ECONNREFUSED' } });
  }) as typeof fetch;
  console.warn = (m: string) => { warns.push(String(m)); };
  try {
    await stopAceServer('Paused for test', 50);
    await assert.rejects(aceClient.health(1000));
    assert.equal(calls, 1, 'no retry while suspended');
    assert.deepEqual(warns, []);
  } finally {
    console.warn = realWarn;
    globalThis.fetch = real;
    // The test file runs in its own process. Leave the engine suspended so cleanup never starts a real child.
  }
});
