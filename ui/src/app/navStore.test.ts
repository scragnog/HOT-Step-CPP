// navStore.test.ts — the one navigator: state, URL push and deep-link carry.

import { test } from 'node:test';
import assert from 'node:assert/strict';

// The store reads the URL when it is created, so the browser stubs have to
// exist before it is imported.
const store = new Map<string, string>();
const location = { pathname: '/lyric-studio/artist/9/album/2' };
const pushed: string[] = [];
(globalThis as { localStorage?: unknown }).localStorage = {
  getItem: (k: string) => store.get(k) ?? null,
  setItem: (k: string, v: string) => void store.set(k, v),
  removeItem: (k: string) => void store.delete(k),
};
(globalThis as { window?: unknown }).window = {
  location,
  history: {
    pushState: (_state: unknown, _title: string, url: string) => {
      location.pathname = url;
      pushed.push(url);
    },
  },
};

const { useAppNav } = await import('./navStore');
const { urlForView, viewFromUrl } = await import('./viewRoutes');

const nav = () => useAppNav.getState();

test('the view starts from the URL', () => {
  assert.equal(nav().activeView, 'lyric-studio');
});

test('navigateTo switches the view, pushes the URL and keeps the deep link', () => {
  pushed.length = 0;
  store.clear();
  nav().navigateTo('create');
  assert.equal(nav().activeView, 'create');
  assert.deepEqual(pushed, ['/']);
  // Leaving the lyric studio remembers where the user was, under the router's
  // own key — not one the caller recomputed.
  assert.equal(store.get('hs-lastLyricStudioUrl'), '/lyric-studio/artist/9/album/2');
  // ...and coming back restores it.
  nav().navigateTo('lyric-studio');
  assert.equal(location.pathname, '/lyric-studio/artist/9/album/2');
  assert.equal(urlForView('lyric-studio'), '/lyric-studio/artist/9/album/2');
});

test('a same-view navigate does not overwrite the deep link', () => {
  store.clear();
  nav().navigateTo('lyric-studio');
  assert.equal(store.get('hs-lastLyricStudioUrl'), undefined);
});

test('syncFromUrl picks up browser back/forward', () => {
  location.pathname = '/library';
  nav().syncFromUrl();
  assert.equal(nav().activeView, 'library');
  assert.equal(viewFromUrl('/library'), 'library');
});
