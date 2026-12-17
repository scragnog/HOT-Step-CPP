import assert from 'node:assert/strict';
import { register } from 'node:module';
import test from 'node:test';

register(
  'data:text/javascript,' +
    encodeURIComponent(
      'export async function load(url, ctx, next) { if (url.endsWith(".css")) return { format: "module", source: "export default {}", shortCircuit: true }; return next(url, ctx); }',
    ),
);
const storage = new Map<string, string>([
  [
    'hs-sa3Adapters',
    JSON.stringify([
      { name: 'legacy-disabled', enabled: false, scale: 1 },
      { name: 'legacy-first', enabled: true, scale: 0.7 },
      { name: 'legacy-second', enabled: true, scale: 1 },
    ]),
  ],
]);
Object.defineProperty(globalThis, 'localStorage', {
  configurable: true,
  value: {
    getItem: (key: string) => storage.get(key) ?? null,
    setItem: (key: string, value: string) => storage.set(key, value),
  },
});
const { useGlobalParamsStore } = await import('./globalParamsStore');
const { useBackendStore } = await import('./backendStore');

test('SA3 primary and StableStep refine keep independent adapter selections', () => {
  const store = useGlobalParamsStore.getState();
  useBackendStore.setState({ activeBackendId: 'sa3' });
  assert.deepEqual(store.getGlobalParams().sa3Adapters, [{ name: 'legacy-first', scale: 0.7 }]);
  const primary = [
    { name: 'primary', enabled: true, scale: 0.6 },
    { name: 'previously-stacked', enabled: true, scale: 1 },
    { name: 'disabled', enabled: false, scale: 1 },
    { name: 'zero', enabled: true, scale: 0 },
  ];
  const refine = [{ name: 'refine', enabled: true, scale: 0.5 }];
  store.setStableStepAdapters(refine);
  store.setSa3Adapters(primary);
  assert.equal(storage.get('hs-sa3Adapters'), JSON.stringify(primary.slice(0, 1)));
  useGlobalParamsStore.setState({ postProcessingEnabled: false, stableStepOn: false });
  assert.deepEqual(store.getGlobalParams().sa3Adapters, [{ name: 'primary', scale: 0.6 }]);
  assert.equal(store.getGlobalParams().stableStepAdapters, undefined);
  store.setSa3Adapters([{ name: 'primary', enabled: true, scale: 0 }]);
  assert.deepEqual(store.getGlobalParams().sa3Adapters, []);
  // Attention/MLP dials ride along only when off 1 (1/1 keeps the old payload).
  store.setSa3Adapters([{ name: 'primary', enabled: true, scale: 0.6, attn: 0, mlp: 1 }]);
  assert.deepEqual(store.getGlobalParams().sa3Adapters, [{ name: 'primary', scale: 0.6, attn: 0 }]);

  store.setSa3Adapters([]);
  assert.equal(storage.get('hs-sa3Adapters'), '[]');
  assert.deepEqual(JSON.parse(storage.get('hs-stableStepAdapters')!), refine);
  useGlobalParamsStore.setState({ postProcessingEnabled: true, stableStepOn: true });
  // An explicit empty list prevents the SA3 backend from using its legacy StableStep fallback.
  assert.deepEqual(store.getGlobalParams().sa3Adapters, []);

  useBackendStore.setState({ activeBackendId: 'ace' });
  assert.equal(store.getGlobalParams().sa3Adapters, undefined);
  assert.deepEqual(store.getGlobalParams().stableStepAdapters, [{ name: 'refine', scale: 0.5 }]);
});
