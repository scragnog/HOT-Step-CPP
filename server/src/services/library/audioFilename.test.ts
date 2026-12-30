import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { captionTitle, libraryAudioFilename, titleSlug } from './audioFilename.js';
import { resolveSongAudioPath } from '../downloadSave.js';
import { sidecarPath } from '../lrcExport.js';

const ID = '0f8fad5b-d9cb-469f-a165-70867728950e';

test('slug folds accents and replaces unsafe characters', () => {
  assert.equal(titleSlug('Café: Night/Day <Remix> "v2"?'), 'cafe-night-day-remix-v2');
  assert.equal(titleSlug('  ..CON..  '), 'con');
});

test('slug is length-capped without a trailing dash', () => {
  const s = titleSlug('a'.repeat(47) + ' b' + 'c'.repeat(100));
  assert.ok(s.length <= 48);
  assert.ok(!s.endsWith('-'));
});

test('filename is slug_id.ext', () => {
  assert.equal(libraryAudioFilename('My Song', 'wav', ID), `my-song_${ID}.wav`);
  assert.equal(libraryAudioFilename('My Song', '.mp3', ID), `my-song_${ID}.mp3`);
});

test('empty or non-Latin title falls back to the id alone', () => {
  assert.equal(libraryAudioFilename('', 'wav', ID), `${ID}.wav`);
  assert.equal(libraryAudioFilename(null, 'wav', ID), `${ID}.wav`);
  assert.equal(libraryAudioFilename('夜の歌', 'wav', ID), `${ID}.wav`);
});

test('every generated name is a safe single path segment', () => {
  for (const t of ['../../etc/passwd', 'C:\\x', 'nul', 'a\u0000b', '—', 'Tab\tName']) {
    const f = libraryAudioFilename(t, 'wav', ID);
    assert.match(f, /^[a-z0-9][a-z0-9-]*_[0-9a-f-]{36}\.wav$|^[0-9a-f-]{36}\.wav$/, f);
  }
});

test('captionTitle takes the explicit title, else the first caption line', () => {
  const caption = '\n  warm nylon guitars and percussion  \nsecond line\n';
  assert.equal(captionTitle('Samba', caption), 'Samba');
  assert.equal(captionTitle('', caption), 'warm nylon guitars and percussion');
  assert.equal(captionTitle(undefined, 'x'.repeat(80)), 'x'.repeat(60));
  assert.equal(captionTitle('', '\n \n'), 'Untitled');
  assert.equal(libraryAudioFilename(captionTitle('Samba', caption), 'wav', ID), `samba_${ID}.wav`);
});

test('numbered takes and tracks keep their number in the filename', () => {
  assert.equal(libraryAudioFilename('Samba (take 2)', 'wav', ID), `samba-take-2_${ID}.wav`);
  assert.equal(libraryAudioFilename('Samba (1.3)', 'wav', ID), `samba-1-3_${ID}.wav`);
  assert.equal(libraryAudioFilename('Samba — 2026-12-07 10:18', 'wav', ID), `samba-2026-12-07-10-18_${ID}.wav`);
});

test('long titles keep take and track numbers inside the cap', () => {
  const long = captionTitle('', 'Warm nylon guitars and percussion for a small jazz ensemble');
  // MiniMax takes: `${baseTitle} (take N)`.
  const takes = [1, 2, 12].map(n => titleSlug(`${long} (take ${n})`));
  assert.deepEqual(takes.map(s => s.match(/take-\d+$/)?.[0]), ['take-1', 'take-2', 'take-12']);
  // YuE2 tracks: `${title} (song.variation)`.
  const tracks = ['1.1', '1.2', '2.10'].map(v => titleSlug(`${long} (${v})`));
  assert.deepEqual(tracks.map(s => s.match(/\d+-\d+$/)?.[0]), ['1-1', '1-2', '2-10']);
  for (const s of [...takes, ...tracks]) {
    assert.ok(s.length <= 48, s);
    assert.ok(s.startsWith('warm-nylon-guitars'), s);
    assert.doesNotMatch(s, /--/, s);
  }
  assert.equal(new Set(takes).size, 3);
  assert.equal(new Set(tracks).size, 3);
  // A whole-title paren group and an empty one.
  assert.equal(titleSlug('(take 2)'), 'take-2');
  assert.equal(titleSlug('Song ()'), 'song');
});

test('huge request titles slug in linear time', () => {
  const n = 200_000;
  for (const t of [' '.repeat(n) + '(', '('.repeat(n) + ')', 'a ('.repeat(n) + ')', 'x'.repeat(n) + ' (take 2)', `a${' '.repeat(n)}a)`]) {
    const start = performance.now();
    const s = titleSlug(t);
    assert.ok(performance.now() - start < 200, `${t.slice(0, 8)}… took too long`);
    assert.ok(s.length <= 48, s);
  }
  assert.ok(titleSlug('x'.repeat(n) + ' (take 2)').endsWith('-take-2'));
});

test('default id is a fresh uuid', () => {
  assert.notEqual(libraryAudioFilename('x', 'wav'), libraryAudioFilename('x', 'wav'));
});

// Readers go through the stored URL, so old `<id>.wav` and new `<slug>_<id>.wav` must both resolve.
test('readers resolve both old and new library names', t => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'hs-audioname-'));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  for (const name of [`${ID}.wav`, libraryAudioFilename('My Song', 'wav', ID)]) {
    const stem = name.replace(/\.wav$/, '');
    fs.writeFileSync(path.join(root, name), 'x');
    fs.writeFileSync(path.join(root, `${stem}_mastered.wav`), 'x');
    assert.equal(resolveSongAudioPath(root, `/audio/${name}`), fs.realpathSync(path.join(root, name)));
    assert.equal(resolveSongAudioPath(root, `/audio/${stem}_mastered.wav`), fs.realpathSync(path.join(root, `${stem}_mastered.wav`)));
    for (const suffix of ['_mastered', '_mastered_0a1b2c3d']) {
      assert.equal(sidecarPath(root, `/audio/${stem}${suffix}.wav`, '.lrc'), path.join(root, `${stem}.lrc`));
    }
  }
});
