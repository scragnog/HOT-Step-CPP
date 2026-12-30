import assert from 'node:assert/strict';
import test from 'node:test';
import { register } from 'node:module';

register('data:text/javascript,' + encodeURIComponent(
  'export async function load(url, ctx, next) { if (url.endsWith(".css")) return { format: "module", source: "export default {}", shortCircuit: true }; return next(url, ctx); }'));
// What Reuse on a saved Build song left behind in v1.4.1 to v1.5.2.
const storage = new Map([['hs-backendParams', JSON.stringify({ yue2Build: { session: 'old-song' }, yue2Cot: 'full' })]]);
Object.defineProperty(globalThis, 'localStorage', { configurable: true, value: {
  getItem: (key: string) => storage.get(key) ?? null,
  setItem: (key: string, value: string) => storage.set(key, value),
} });
const { useGlobalParamsStore } = await import('./globalParamsStore');

test('a stored Build session marker never reaches a render, so a new cover is not the old song', () => {
  const store = useGlobalParamsStore.getState();
  assert.ok(store.backendParams.yue2Build, 'the stored settings were read');
  const params = store.getGlobalParams() as Record<string, unknown>;
  assert.equal('yue2Build' in params, false);
  assert.equal(params.yue2Cot, 'full');
});
