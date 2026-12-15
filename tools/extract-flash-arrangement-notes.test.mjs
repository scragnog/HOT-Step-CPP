import { test } from 'node:test';
import { deepStrictEqual, strictEqual, throws } from 'node:assert';
import { extractSections, updateEmbeddedNotes } from './extract-flash-arrangement-notes.mjs';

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

test('regenerates the embedded copy and preserves surrounding source', () => {
  const source = 'before\r\n// BEGIN ARRANGEMENT NOTES\r\nold\r\n// END ARRANGEMENT NOTES\r\nafter';
  const out = updateEmbeddedNotes(source, [{ section: 'Verse 2', part: 'Piano', count: 3 }]);
  strictEqual(out, 'before\n// BEGIN ARRANGEMENT NOTES\nconst arrangementNotes: [string, string, number][] = [["Verse","Piano",3]];\n// END ARRANGEMENT NOTES\nafter');
  throws(() => updateEmbeddedNotes('no markers', []), /markers missing/);
});
