import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { parseLyricSections } from './lyricSections';

describe('parseLyricSections', () => {
  it('splits on bracketed headers before blank lines', () => {
    const lyrics = '[Verse]\none\ntwo\n\n[Chorus]\nthree four';
    assert.deepEqual(parseLyricSections(lyrics), ['[Verse]\none\ntwo', '[Chorus]\nthree four']);
  });

  it('falls back to blank lines when there are no headers', () => {
    assert.deepEqual(parseLyricSections('one line\n\ntwo line\n\nthree'), [
      'one line',
      'two line',
      'three',
    ]);
  });

  it('keeps an unsplit block whole and drops empty input', () => {
    assert.deepEqual(parseLyricSections('just one verse\nwith two lines'), [
      'just one verse\nwith two lines',
    ]);
    assert.deepEqual(parseLyricSections('   '), []);
  });
});
