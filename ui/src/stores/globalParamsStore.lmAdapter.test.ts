import assert from 'node:assert/strict';
import test from 'node:test';
import { register } from 'node:module';
register(
  'data:text/javascript,' +
    encodeURIComponent(
      'export async function load(url, ctx, next) { if (url.endsWith(".css")) return { format: "module", source: "export default {}", shortCircuit: true }; return next(url, ctx); }',
    ),
);
Object.defineProperty(globalThis, 'localStorage', {
  configurable: true,
  value: { getItem: () => null, setItem: () => {} },
});
const { useGlobalParamsStore } = await import('./globalParamsStore');
const { useBackendStore } = await import('./backendStore');
test('LM adapter parameters follow the selected backend and selection', () => {
  useBackendStore.setState({ activeBackendId: 'minimax-m3' });
  const state = useGlobalParamsStore.getState();
  const build = (backendParams: Record<string, unknown>) =>
    JSON.parse(
      JSON.stringify(
        state.getGlobalParams({ lmAdapter: 'ace/path', lmAdapterScale: 0.7, backendParams }),
      ),
    );
  const off = build({ mm3LmAdapter: '', mm3LmAdapterScale: 0.5 });
  assert.equal('lmAdapter' in off, false);
  assert.equal('lmAdapterScale' in off, false);
  assert.equal('mm3LmAdapterScale' in off, false);
  const on = build({ mm3LmAdapter: 'run/adapter.safetensors', mm3LmAdapterScale: 0.5 });
  assert.equal(on.mm3LmAdapterScale, 0.5);
  useBackendStore.setState({ activeBackendId: 'yue2' });
  const switched = build({ mm3LmAdapter: 'run/adapter.safetensors', mm3LmAdapterScale: 0.5 });
  assert.equal('mm3LmAdapter' in switched, false);
  assert.equal('lmAdapter' in switched, false);
});
