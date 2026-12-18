import assert from 'node:assert/strict';
import { test } from 'node:test';
import { buildUrl, LS_BASE, parseUrl } from './studioUrl';

test('the bare path is the studio', () => {
  assert.equal(buildUrl(), LS_BASE);
  assert.deepEqual(parseUrl(LS_BASE), {});
});

test('every level round trips', () => {
  assert.deepEqual(parseUrl(buildUrl(4)), { artistId: 4, albumId: undefined, tab: undefined });
  assert.deepEqual(parseUrl(buildUrl(4, 9)), { artistId: 4, albumId: 9, tab: undefined });
  assert.deepEqual(parseUrl(buildUrl(4, 9, 'write-lyrics')), {
    artistId: 4,
    albumId: 9,
    tab: 'write-lyrics',
  });
});

test('a tab without an album is not a route, so it is dropped', () => {
  assert.equal(buildUrl(4, undefined, 'profiles'), `${LS_BASE}/artist/4`);
});

test('an unknown tab name is not parsed as a tab', () => {
  assert.deepEqual(parseUrl(`${LS_BASE}/artist/4/album/9/nope`), {
    artistId: 4,
    albumId: 9,
    tab: undefined,
  });
});

test('another studio path reads as no selection', () => {
  assert.deepEqual(parseUrl('/library'), {});
});
