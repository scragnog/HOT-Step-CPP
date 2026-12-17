import test from 'node:test';
import assert from 'node:assert/strict';
import { cumulativeLyricSheet, fmtBlock } from './lyricsSheet';

const timeline = [
  { label: 'Verse', lyrics: 'first line\nsecond line' },
  { label: 'Chorus', lyrics: '' },
];

test('a block keeps its tag and trim, an instrumental block is the tag alone', () => {
  assert.equal(fmtBlock('Verse', '  two lines  \n'), '[Verse]\ntwo lines');
  assert.equal(fmtBlock('Chorus', '   '), '[Chorus]');
  assert.equal(fmtBlock('', 'no tag'), 'no tag');
});

test('append puts the pending section last, prepend puts it first', () => {
  assert.equal(
    cumulativeLyricSheet(timeline, 'append', 'Outro', 'end line'),
    '[Verse]\nfirst line\nsecond line\n\n[Chorus]\n\n[Outro]\nend line',
  );
  assert.equal(
    cumulativeLyricSheet(timeline, 'prepend', 'Intro', ''),
    '[Intro]\n\n[Verse]\nfirst line\nsecond line\n\n[Chorus]',
  );
});

test('an empty draft and an empty timeline still produce a sheet', () => {
  assert.equal(cumulativeLyricSheet([], 'first', '', ''), '[Instrumental]');
  assert.equal(cumulativeLyricSheet([], 'first', 'Intro', ''), '[Intro]');
});
