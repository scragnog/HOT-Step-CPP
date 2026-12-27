import assert from 'node:assert/strict';
import test from 'node:test';
import type { Song } from '../types';
import { displayTitle, songArtist } from './songDisplay';
import { downloadLyricsLrc, downloadTrack } from './audio/downloadTrack';

const song: Song = {
  id: 'test', title: 'Ambient instrumental', caption: 'Ambient instrumental',
  style: '', lyrics: '', tags: [], duration: 1, audioUrl: '/audio/test.wav',
  generationParams: { artist: 'Ambient instrumental' },
  metadata_overrides: '{"artist":" Cover "}',
};

test('swapping the title and artist in Edit Metadata updates the Library title', () => {
  assert.equal(songArtist(song), 'Cover');
  assert.equal(displayTitle(song), 'Cover - Ambient instrumental');
  assert.equal(displayTitle({ ...song, title: 'Cover - Track' }), 'Cover - Track');
});

test('absent, cleared and malformed edits retain the generated artist or row name', () => {
  for (const metadata_overrides of [undefined, '', '{}', '{"artist":"  "}', '{', 'null', '{"artist":42}']) {
    assert.equal(songArtist({ ...song, metadata_overrides }), 'Ambient instrumental');
    assert.equal(songArtist({ ...song, metadata_overrides, generationParams: {}, artistName: 'Band' }), 'Band');
  }
});

test('audio and lyrics requests both send the edited artist', async t => {
  const urls: URL[] = [];
  t.mock.method(globalThis, 'fetch', async (url: string) => {
    urls.push(new URL(url, 'http://localhost'));
    return Response.json({});
  });
  const previous = globalThis.window;
  Object.assign(globalThis, { window: new EventTarget() });
  t.after(() => { Object.assign(globalThis, { window: previous }); });
  await downloadTrack(song);
  await downloadLyricsLrc(song);
  assert.deepEqual(urls.map(url => url.searchParams.get('artist')), ['Cover', 'Cover']);
});
