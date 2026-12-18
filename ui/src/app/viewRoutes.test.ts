// viewRoutes.test.ts — the route table is the only source of view <-> URL.

import { test } from 'node:test';
import assert from 'node:assert/strict';

// `urlForView` reads the saved deep link through localStorage; a small map is
// enough and keeps this test independent of a browser.
const store = new Map<string, string>();
(globalThis as { localStorage?: unknown }).localStorage = {
  getItem: (k: string) => store.get(k) ?? null,
  setItem: (k: string, v: string) => void store.set(k, v),
  removeItem: (k: string) => void store.delete(k),
};

const { VIEW_ROUTES, deepLinkKeyFor, urlForView, viewFromUrl } = await import('./viewRoutes');

test('the table has no duplicate view or URL', () => {
  const views = VIEW_ROUTES.map((r) => r.view);
  const urls = VIEW_ROUTES.map((r) => r.url);
  assert.equal(new Set(views).size, views.length);
  assert.equal(new Set(urls).size, urls.length);
});

// Driven by the table, so a route added there is covered without touching this
// test — the point of having one location.
test('every view has a URL and every URL maps back to it', () => {
  for (const { view } of VIEW_ROUTES) {
    store.clear();
    assert.equal(viewFromUrl(urlForView(view)), view, view);
  }
});

test('a path below a route belongs to that route', () => {
  assert.equal(viewFromUrl('/lyric-studio/artist/42/album/7/tab/prompts'), 'lyric-studio');
  assert.equal(viewFromUrl('/training-studio/dataset/ds-1/train'), 'training-studio');
  assert.equal(viewFromUrl('/library?sort=new'), 'library');
});

test('unknown paths fall back to create', () => {
  assert.equal(viewFromUrl('/nope'), 'create');
  assert.equal(viewFromUrl('/'), 'create');
});

test('a saved deep link is restored for the view that declares the key', () => {
  assert.equal(deepLinkKeyFor('lyric-studio'), 'hs-lastLyricStudioUrl');
  assert.equal(deepLinkKeyFor('training-studio'), 'hs-lastTrainingStudioUrl');
  assert.equal(deepLinkKeyFor('library'), undefined);

  store.clear();
  store.set('hs-lastLyricStudioUrl', '/lyric-studio/artist/42/album/7');
  assert.equal(urlForView('lyric-studio'), '/lyric-studio/artist/42/album/7');
  store.set('hs-lastTrainingStudioUrl', '/training-studio/dataset/ds-1/train');
  assert.equal(urlForView('training-studio'), '/training-studio/dataset/ds-1/train');
});

test('a deep link that belongs to another view is ignored', () => {
  // Pushing a cover-studio URL while the shell shows the lyric studio would
  // desync the URL from the view, and a reload would land in the wrong place.
  store.clear();
  store.set('hs-lastLyricStudioUrl', '/cover-studio');
  assert.equal(urlForView('lyric-studio'), '/lyric-studio');
  store.set('hs-lastTrainingStudioUrl', '/settings');
  assert.equal(urlForView('training-studio'), '/training-studio');
});

test('an empty value under a deep-link key falls back to the bare URL', () => {
  store.clear();
  store.set('hs-lastLyricStudioUrl', '');
  assert.equal(urlForView('lyric-studio'), '/lyric-studio');
});
