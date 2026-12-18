// CoverStudio.test.ts — the cover shell's own composition, not the studio's features.
//
// Two things are worth locking here because a refactor is what breaks them: the
// shell mounts both of its panels, and it picks its layout from the active
// backend's capabilities (an audio-transform backend has no score column at all).
// Everything else in the file is a panel this test deliberately does not drive.
//
// Three modules cannot load under `node --test` because they are Vite-only:
// `themes/registry.ts` and `app/shellRegistry.ts` call `import.meta.glob` at
// module scope, and every `.css`/image side-effect import needs a bundler. Each
// is answered with a stub below — no theme is applied and no shell is listed, so
// nothing about the shell's rendering depends on them.
//
//   (cd ui && node --import tsx --test src/components/cover-studio/CoverStudio.test.ts)
import assert from 'node:assert/strict';
import test from 'node:test';
import { registerHooks } from 'node:module';
import { parseHTML } from 'linkedom';
import React, { act } from 'react';
import type { QueryClient } from '@tanstack/react-query';
import type { Root } from 'react-dom/client';
import type { BackendCapabilities } from '@/stores/backendStore';

const stub = (body: string) => 'data:text/javascript,' + encodeURIComponent(body);

registerHooks({
  resolve(specifier, context, next) {
    if (/\.(css|svg|png|webp)$/.test(specifier) || specifier.endsWith('?url')) {
      return { url: stub('export default ""'), shortCircuit: true };
    }
    if (/(^|\/)themes\/registry$/.test(specifier)) {
      return {
        url: stub(`export const THEMES = [];
export const SKIN_KEY = 'hs-skin';
export const themesFor = () => [];
export const dropForeignSkin = () => {};
export const useSkin = () => ({ skin: null, setSkin: () => {} });`),
        shortCircuit: true,
      };
    }
    if (/(^|\/)shellRegistry$/.test(specifier)) {
      return {
        url: stub(`export const SHELLS = [];
export const isRegisteredShell = (id) => typeof id === 'string';
export const loadShell = async () => ({ default: () => null });`),
        shortCircuit: true,
      };
    }
    return next(specifier, context);
  },
});

const { window, document } = parseHTML('<html><body></body></html>');
Object.assign(window, { location: new URL('http://localhost:3000/') });
// linkedom has no layout: the resize handles measure boxes, and NaN widths would
// collapse the columns the test looks for.
Object.defineProperty(window.Element.prototype, 'getBoundingClientRect', {
  value: () => ({ top: 0, left: 0, right: 0, bottom: 0, width: 0, height: 0, x: 0, y: 0 }),
});

const ALL_FEATURES: BackendCapabilities['features'] = {
  models: true,
  lm: true,
  plugins: true,
  adapters: true,
  postProcess: true,
  stableStep: true,
  whisper: true,
  lyricTimestamps: true,
  forcedAlignment: true,
  cover: true,
  coverAudioTransform: false,
  repaint: true,
  lego: true,
  extract: true,
  streaming: true,
  training: true,
  midi: true,
  stems: true,
  understand: true,
  conceptSteering: true,
};

const capabilities = (audioTransform: boolean): BackendCapabilities => ({
  backend: 'ace',
  up: true,
  core: {},
  extensions: [],
  features: { ...ALL_FEATURES, coverAudioTransform: audioTransform },
});

let served: BackendCapabilities = capabilities(false);

// `midi-studio/soundFontPreference` opens a BroadcastChannel at module scope.
// A real one is a live handle, so the runner would never exit; the shell under
// test does not mirror anything between tabs.
class InertBroadcastChannel {
  onmessage: ((event: MessageEvent) => void) | null = null;
  postMessage(): void {}
  addEventListener(): void {}
  removeEventListener(): void {}
  close(): void {}
}

Object.assign(globalThis, {
  // tsx compiles the sources with the classic JSX runtime here, so components
  // that rely on the automatic one (`<div/>` with no `import React`) resolve
  // `React` from the global scope.
  React,
  window,
  document,
  IS_REACT_ACT_ENVIRONMENT: true,
  localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
  BroadcastChannel: InertBroadcastChannel,
  // The studio's panels fire their own reads; they are answered empty, except
  // for capabilities, which decides the layout the test asserts on.
  fetch: async (input: string | URL | Request) =>
    new Response(
      String(input).includes('/capabilities') ? JSON.stringify(served) : '[]',
      { status: 200, headers: { 'Content-Type': 'application/json' } },
    ),
});

const { createRoot } = await import('react-dom/client');
const { QueryClient, QueryClientProvider } = await import('@tanstack/react-query');
const { useBackendStore } = await import('@/stores/backendStore');
const { CoverStudio } = await import('@/components/cover-studio/CoverStudio');

/** Mount the shell against a backend with these capabilities. */
async function mount(
  audioTransform: boolean,
): Promise<{ host: HTMLElement; root: Root; client: QueryClient }> {
  served = capabilities(audioTransform);
  // The active backend's capabilities are set directly rather than waited for:
  // `useCapabilities` reads this projection first, so the layout the test asserts
  // on is decided before the first render.
  useBackendStore.setState({ activeBackendId: 'ace', capabilities: { ace: served } });
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false, gcTime: 0 }, mutations: { retry: false } },
  });
  const host = document.createElement('div');
  document.body.appendChild(host);
  const root = createRoot(host);
  await act(async () => {
    root.render(
      React.createElement(
        QueryClientProvider,
        { client },
        React.createElement(CoverStudio),
      ),
    );
  });
  // One more turn so the capabilities fetch lands and the layout settles.
  await act(async () => {
    await Promise.resolve();
  });
  return { host, root, client };
}

async function unmount({
  host,
  root,
  client,
}: {
  host: HTMLElement;
  root: Root;
  client: QueryClient;
}): Promise<void> {
  await act(async () => {
    root.unmount();
  });
  host.remove();
  client.clear();
}

const labels = (host: HTMLElement) =>
  [...host.querySelectorAll('[role="separator"]')].map((el) => el.getAttribute('aria-label'));

const button = (host: HTMLElement, text: string) =>
  [...host.querySelectorAll('button')].find((b) => (b.textContent ?? '').trim() === text);

test('the shell mounts the source panel and the artist panel', async () => {
  const mounted = await mount(false);
  const { host } = mounted;
  const text = (host.textContent ?? '').replace(/\s+/g, ' ');

  assert.ok(text.includes('Source'), 'the source column renders');
  assert.ok(text.includes('click to browse'), 'the source panel offers a drop zone');
  const generate = button(host, 'Generate Cover');
  assert.ok(generate, 'the artist panel renders its generate action');
  // Nothing is loaded yet, so the action must be inert rather than half-armed.
  assert.equal(generate.disabled, true, 'Generate Cover waits for a source');
  await unmount(mounted);
});

test('an audio-transform backend drops the score column', async () => {
  const score = await mount(false);
  assert.ok(
    labels(score.host).includes('Resize source column'),
    'a score-mode cover keeps the source/score split',
  );
  await unmount(score);

  const audio = await mount(true);
  assert.ok(
    !labels(audio.host).includes('Resize source column'),
    'audio transform has no score column to resize',
  );
  const text = (audio.host.textContent ?? '').replace(/\s+/g, ' ');
  assert.ok(text.includes('Audio transform'), 'the shell says which mode it is in');
  await unmount(audio);
});
