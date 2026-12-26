import assert from 'node:assert/strict';
import test from 'node:test';
import { act, createElement } from 'react';
import { createRoot } from 'react-dom/client';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { parseHTML } from 'linkedom';

const { window, document } = parseHTML('<html><body><div id="root"></div></body></html>');
Object.assign(window, { location: new URL('http://localhost:3000/') });
Object.assign(globalThis, { window, document, IS_REACT_ACT_ENVIRONMENT: true });
const { BackendGenerationBadge } = await import('./BackendGenerationDropdown');
const { useGlobalParamsStore } = await import('@/stores/globalParamsStore');
const { useBackendStore } = await import('@/stores/backendStore');
const { pluginsOptions } = await import('@/queries/global-models/options');

test('badge names the active Flash solver and hides unused YuE2 settings', async () => {
  const client = new QueryClient({ defaultOptions: { queries: { staleTime: Infinity, retry: false } } });
  client.setQueryData(pluginsOptions().queryKey, { solvers: [{ name: 'custom', display: 'Custom solver' }], schedulers: [], guidance: [] });
  useBackendStore.setState({ activeBackendId: 'flash', capabilities: { flash: {
    backend: 'flash', up: true, core: {}, features: {}, extensions: [
      { key: 'flashSampler', type: 'select', label: 'Native solver', default: 'other' },
      { key: 'flashSteps', type: 'slider', label: 'Steps', default: 8 },
    ],
  } as any } });
  const root = createRoot(document.getElementById('root')!);
  try {
    await act(async () => {
      useGlobalParamsStore.setState({ randomSeed: true, inferMethod: 'custom', backendParams: { samplerPluginsEnabled: true, flashSampler: 'euler', flashSteps: 12 } });
      root.render(createElement(QueryClientProvider, { client }, createElement(BackendGenerationBadge)));
    });
    assert.match(document.body.textContent || '', /Solver: Custom solver/);
    assert.doesNotMatch(document.body.textContent || '', /Native solver/);
    await act(async () => useGlobalParamsStore.setState({ inferMethod: '' }));
    assert.match(document.body.textContent || '', /Native solver: euler/);
    assert.doesNotMatch(document.body.textContent || '', /Solver: Custom solver/);
    await act(async () => useGlobalParamsStore.setState({ inferMethod: 'custom', backendParams: { samplerPluginsEnabled: true, flashSampler: 'euler', flashSteps: 12, flashRenderer: 'yue2' } }));
    assert.doesNotMatch(document.body.textContent || '', /Native solver|Solver: Custom solver|Steps: 12/);
  } finally { await act(async () => root.unmount()); client.clear(); }
});
