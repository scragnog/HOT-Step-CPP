// From ui/, run node --import ../server/node_modules/tsx/dist/loader.mjs --test --test-force-exit src/components/create/flashCodes.test.ts
import assert from 'node:assert/strict';
import test from 'node:test';
import React, { act, createElement as h, StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { parseHTML } from 'linkedom';
import { registerCssStubLoader } from '@/stores/cssStubLoader.mjs';

registerCssStubLoader();
const { window, document } = parseHTML('<html><body><div id="root"></div></body></html>');
const stored = new Map<string, string>();
Object.assign(window, { location: new URL('http://localhost:3000/'),
  matchMedia: () => ({ matches: false, addEventListener() {}, removeEventListener() {} }) });

// Linkedom has no layout. Model the hidden ancestor used by App's Build tab.
Object.defineProperty(window.HTMLElement.prototype, 'offsetParent', {
  get() { return this.closest('.hidden') ? null : this.parentElement; },
});
const observers = new Set<() => void>();
class TestResizeObserver {
  constructor(private readonly notify: () => void) {}
  observe() { observers.add(this.notify); }
  disconnect() { observers.delete(this.notify); }
}
Object.assign(globalThis, {
  React, window, document, HTMLElement: window.HTMLElement, IS_REACT_ACT_ENVIRONMENT: true,
  ResizeObserver: TestResizeObserver, requestAnimationFrame: setTimeout, cancelAnimationFrame: clearTimeout,
  localStorage: {
    getItem: (key: string) => stored.get(key) ?? null,
    setItem: (key: string, value: string) => stored.set(key, value),
    removeItem: (key: string) => stored.delete(key),
  },
  fetch: async () => Response.json({ datasets: [], song: { title: 'Sample', generationParams: { flashCodeFrames: 50 } } }),
});
const { CreatePanel } = await import('@/components/create/CreatePanel');
const { BackendExtensionControls } = await import('@/components/global-bar/BackendExtensionControls');
const { useGlobalParamsStore } = await import('@/stores/globalParamsStore');
const { useBackendStore } = await import('@/stores/backendStore');
useBackendStore.setState({ activeBackendId: 'yue2', capabilities: { yue2: {
  backend: 'yue2', up: true, core: { duration: { max: 600 }, batch: { max: 1 } }, features: {},
  extensions: [{ key: 'yue2MaxMinutes', type: 'slider', label: 'Max song length', min: 1, max: 10, step: 1, default: 5 }],
} as never }, models: { yue2: { defaults: {}, buckets: {} } as never } });

async function open(t: import('node:test').TestContext) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, staleTime: Infinity } } });
  const root = createRoot(document.getElementById('root')!);
  t.after(async () => { await act(async () => root.unmount()); client.clear(); });
  const reuseData = { song: { id: 'source', title: 'Sample', lyrics: '', style: 'piano' } as never, flashCodes: true, timestamp: 1 };
  const paramsRef = { current: null as null | (() => Record<string, unknown>) };
  let sent: Record<string, unknown> | undefined;
  async function view(tab: 'oneshot' | 'build' | 'library') {
    await act(async () => root.render(h(StrictMode, null, h(QueryClientProvider, { client },
      h(BackendExtensionControls, { group: 'generation' }),
      tab !== 'library' && h('div', { className: tab === 'build' ? 'flex hidden' : 'flex' },
        h(CreatePanel, { reuseData, paramsRef, activeJobCount: 0, onGenerate: (_, intent) => { sent = intent?.params; } }))))));
    await act(async () => { for (const notify of observers) notify(); });
  }
  const chip = () => document.querySelector<HTMLButtonElement>('button[aria-label="Clear Flash codes"]');
  const locked = () => !!document.querySelector('fieldset[disabled]');
  const generate = async () => {
    sent = undefined;
    const button = [...document.querySelectorAll('button')].find(b => b.querySelector('svg.lucide-zap'));
    await act(async () => button!.click());
    assert.ok(sent);
    return (sent as Record<string, unknown>).yue2FlashCodes;
  };
  await view('oneshot');
  assert.ok(chip());
  assert.ok(locked());
  assert.equal(await generate(), 'source');
  return { view, chip, locked, generate, paramsRef };
}

test('Library preserves the same Flash draft, but clearing it drops the ID', async t => {
  const { view, chip, locked, generate } = await open(t);
  await view('library');
  assert.equal(locked(), false);
  assert.equal('yue2FlashCodes' in useGlobalParamsStore.getState().getGlobalParams(), false);
  await view('oneshot');
  assert.ok(chip());
  assert.equal(await generate(), 'source');
  await act(async () => chip()!.click());
  await view('library');
  await view('oneshot');
  assert.equal(chip(), null);
  assert.equal(await generate(), undefined);
});

test('Build hides the mounted chip and has neither a composer lock nor a song ID', async t => {
  const { view, chip, locked, generate, paramsRef } = await open(t);
  await view('build');
  assert.ok(chip());
  assert.equal(locked(), false);
  assert.equal(paramsRef.current!().yue2FlashCodes, undefined);
  await view('oneshot');
  assert.ok(locked());
  assert.equal(await generate(), 'source');
  await view('library');
  stored.set('hs-caption', JSON.stringify('new draft'));
  await view('oneshot');
  assert.equal(chip(), null);
  assert.equal(await generate(), undefined);
  assert.doesNotMatch(stored.get('hs-backendParams@yue2') ?? '', /yue2FlashCodes/);
});

