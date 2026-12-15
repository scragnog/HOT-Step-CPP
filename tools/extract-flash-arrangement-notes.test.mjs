import { test } from 'node:test';
import { deepStrictEqual } from 'node:assert';
import { extractSections } from './extract-flash-arrangement-notes.mjs';

test('counts distinct section and note pairs across lyric tags', () => {
  deepStrictEqual(extractSections([
    { lyrics: '[Chorus - Full Band, Stacked Harmonies]\n[Chorus - Full Band]\n[Verse 1 - Full Band]' },
    { lyrics: '[Chorus - Full Band, , Stacked Harmonies]\n[Plain]' },
    {},
  ]), [
    { section: 'Chorus', part: 'Full Band', count: 3 },
    { section: 'Chorus', part: 'Stacked Harmonies', count: 2 },
    { section: 'Verse 1', part: 'Full Band', count: 1 },
  ]);
});
