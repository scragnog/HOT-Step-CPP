import assert from 'node:assert/strict';
import test from 'node:test';
import { replaceSection, splitSections } from './lyricSections';

const SONG = '[Verse 1]\nline a\nline b\n\n[Chorus]\nla la\nla la\n\n[Bridge]\nend here';

test('splits at tag lines', () => {
  const s = splitSections(SONG);
  assert.deepEqual(s.map(x => x.tag), ['[Verse 1]', '[Chorus]', '[Bridge]']);
  assert.equal(s[1].body, 'la la\nla la\n\n');
});

test('replacing one section leaves the others byte-identical', () => {
  const out = replaceSection(SONG, 1, { tag: '[Chorus - big]', body: 'new one\nnew two' });
  assert.equal(out, '[Verse 1]\nline a\nline b\n\n[Chorus - big]\nnew one\nnew two\n\n[Bridge]\nend here');
  const [a, b] = [splitSections(SONG), splitSections(out)];
  for (const i of [0, 2]) assert.equal(SONG.slice(a[i].start, a[i].end), out.slice(b[i].start, b[i].end));
});

test('last section and untagged text', () => {
  assert.equal(replaceSection(SONG, 2, { tag: '[Bridge]', body: 'x' }), SONG.replace('end here', 'x'));
  assert.equal(replaceSection('just words', 0, { tag: '', body: 'other' }), 'other');
});
