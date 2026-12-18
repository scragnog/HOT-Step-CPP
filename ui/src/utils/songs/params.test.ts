// songParams() owns the rule that `songs.generation_params` is a JSON string in
// the DB while normalizeSong() hands components a parsed object. A reader that
// forgot this used to spread the string into a preset file (numeric keys) or
// read `.source` off it and silently get nothing, so the fallbacks are pinned.

import assert from 'node:assert/strict';
import test from 'node:test';
import { songParams } from './params';

test('the camelCase object wins when both spellings are present', () => {
  const params = songParams({
    generationParams: { source: 'cover-studio' },
    generation_params: '{"source":"create"}',
  });
  assert.equal(params.source, 'cover-studio');
});

test('a raw JSON string is parsed when the API layer did not', () => {
  const params = songParams({ generation_params: '{"source":"stem-builder","trackName":"bass"}' });
  assert.equal(params.source, 'stem-builder');
  assert.equal(params.trackName, 'bass');
});

test('an unparsed object column is used as-is', () => {
  assert.equal(songParams({ generation_params: { source: 'yue2' } }).source, 'yue2');
});

test('a corrupt column degrades to empty instead of throwing', () => {
  assert.deepEqual(songParams({ generation_params: 'not json' }), {});
  assert.deepEqual(songParams({}), {});
});
