import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { parseSongsColumn } from './songsColumn';
import type { SongLyric } from '@/services/lireekApi';

const song = (title: string): SongLyric => ({ title, lyrics: '' }) as SongLyric;

describe('parseSongsColumn', () => {
  it('returns an already-parsed array unchanged', () => {
    const songs = [song('One')];
    assert.equal(parseSongsColumn(songs), songs);
  });

  it('parses the JSON text the column stores', () => {
    assert.deepEqual(parseSongsColumn(JSON.stringify([song('One'), song('Two')])), [
      song('One'),
      song('Two'),
    ]);
  });

  it('reads a missing or empty column as no songs', () => {
    assert.deepEqual(parseSongsColumn(null), []);
    assert.deepEqual(parseSongsColumn(undefined), []);
    assert.deepEqual(parseSongsColumn(''), []);
  });

  it('reads corrupt JSON and JSON that is not an array as no songs', () => {
    assert.deepEqual(parseSongsColumn('{not json'), []);
    assert.deepEqual(parseSongsColumn('{"title":"One"}'), []);
    assert.deepEqual(parseSongsColumn('null'), []);
  });
});
