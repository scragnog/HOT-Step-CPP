// QueuePanel.test.ts — the bulk-operations panel's mode switch and empty state.
//
// The panel is the one place five different bulk runs start from, so what a
// test can pin down without the engine is which mode is showing and what it
// says when there is nothing to work on. Both are contracts the queue's callers
// rely on: the host opens the panel with a mode in mind and the panel has to
// land on it with an empty database without throwing.
//
//   (cd ui && node --import tsx --test src/components/lyric-studio/queue/QueuePanel.test.ts)
import assert from 'node:assert/strict';
import test from 'node:test';
import { registerHooks } from 'node:module';
import { parseHTML } from 'linkedom';
import { setTimeout as delay } from 'node:timers/promises';
import { act, createElement } from 'react';
import { createRoot } from 'react-dom/client';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';

// Two Vite-only imports sit under this panel: the audio engine's worklet (`?url`)
// and its queue database (IndexedDB). Neither runs here; the store swallows a
// missing IndexedDB already, and the worklet path only has to resolve.
registerHooks({
  resolve(specifier, context, next) {
    if (specifier.endsWith('?url')) {
      return { url: 'data:text/javascript,export default "asset"', shortCircuit: true };
    }
    return next(specifier, context);
  },
});

const { window, document } = parseHTML('<html><body></body></html>');
Object.assign(window, { location: new URL('http://localhost:3000/'), innerWidth: 1024, innerHeight: 768 });
Object.assign(globalThis, {
  window,
  document,
  IS_REACT_ACT_ENVIRONMENT: true,
  localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
  fetch: async () =>
    new Response('{}', { status: 200, headers: { 'Content-Type': 'application/json' } }),
});

const { QueuePanel } = await import('./QueuePanel');

const emptyProps: React.ComponentProps<typeof QueuePanel> = {
  open: true,
  onClose: () => {},
  artists: [],
  lyricsSets: [],
  profiles: [],
  profilingModel: { provider: 'stub' },
  generationModel: { provider: 'stub' },
  refinementModel: { provider: 'stub' },
};

async function mount() {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false, gcTime: 0 }, mutations: { retry: false } },
  });
  const host = document.createElement('div');
  document.body.appendChild(host);
  const root = createRoot(host);
  await act(async () => {
    root.render(
      createElement(
        QueryClientProvider,
        { client },
        createElement(QueuePanel, emptyProps),
      ),
    );
  });
  // The panel restores its queue from IndexedDB after mount; let that land so a
  // later update does not arrive outside an act() block.
  await act(async () => {
    await delay(20);
  });
  const tab = (label: string) =>
    [...host.querySelectorAll('button')].find((b) => (b.textContent ?? '').includes(label));
  const close = async () => {
    await act(async () => {
      root.unmount();
    });
    host.remove();
    client.clear();
  };
  return { host, tab, close };
}

test('an empty panel lands on Build Profiles and says so', async () => {
  const { host, tab, close } = await mount();
  try {
    assert.match(host.textContent ?? '', /No albums available/, 'the empty state is shown');
    const profiles = tab('Build Profiles');
    assert.ok(profiles, 'the mode row renders');
    assert.match(profiles.className, /bg-amber-500\/20/, 'Build Profiles is the default mode');
  } finally {
    await close();
  }
});

test('switching mode moves the highlight to that tab', async () => {
  const { tab, close } = await mount();
  try {
    const audio = tab('Generate Audio');
    assert.ok(audio, 'the Generate Audio tab renders');
    await act(async () => {
      audio.click();
    });
    assert.match(audio.className, /bg-purple-500\/20/, 'Generate Audio is now the active mode');
    const profiles = tab('Build Profiles');
    assert.ok(profiles);
    assert.doesNotMatch(profiles.className, /bg-amber-500\/20/, 'the old tab is no longer active');
  } finally {
    await close();
  }
});
