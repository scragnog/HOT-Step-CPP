import assert from 'node:assert/strict';
import test from 'node:test';
import { savedArtistFor } from './download.js';

const song = {
  title: 'Ambient instrumental',
  generation_params: JSON.stringify({ artist: 'Ambient instrumental', artistName: 'Band' }),
};

test('audio and LRC downloads prefer the edited artist after a title swap', () => {
  assert.equal(savedArtistFor({ ...song, metadata_overrides: '{"artist":" Cover "}' }), 'Cover');
});

test('missing, cleared or malformed metadata keeps the generated artist', () => {
  for (const metadata_overrides of [undefined, '', '{}', '{"artist":"  "}', '{', 'null', '{"artist":42}']) {
    assert.equal(savedArtistFor({ ...song, metadata_overrides }), 'Ambient instrumental');
  }
});

test('download names still fall back to a covering band or row artist', () => {
  assert.equal(savedArtistFor({ generation_params: '{"artistName":"Band"}' }), 'Band');
  assert.equal(savedArtistFor({ generation_params: '{', artist: 'STD - Original' }), 'Original');
  assert.equal(savedArtistFor(null), '');
});
