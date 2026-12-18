// What this guards: the Curated Profile build (services/lireek/curatedProfile.ts)
// — which songs come out of a multi-album selection, what it refuses, and where
// a rebuild writes. The LLM step is injected, so no provider is called.
// Run: npx tsx --test src/services/lireek/curatedProfile.test.ts
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

process.env.DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), 'curated-profile-'));
const database = await import('../../db/database.js');
database.initDb();
const db = await import('../../db/lireekDb.js');
const { buildCuratedProfile, curatedSongs, curatedProfileRequest, CURATED_ALBUM, CuratedSelectionError } =
  await import('./curatedProfile.js');

const artist = db.getOrCreateArtist('Test Artist');
const other = db.getOrCreateArtist('Someone Else');
const albumA = db.saveLyricsSet(artist.id, 'First', 3, [
  { title: 'one', lyrics: 'line one' },
  { title: 'two', lyrics: 'line two' },
  { title: 'skit', lyrics: '', instrumental: true },
]);
const albumB = db.saveLyricsSet(artist.id, 'Second', 2, [
  { title: 'three', lyrics: 'line three' },
  { title: 'four', lyrics: '   ' },
]);
const foreign = db.saveLyricsSet(other.id, 'Foreign', 1, [{ title: 'x', lyrics: 'line x' }]);

const built = () => ({
  build: async (name: string, album: string | null, songs: any[]) => ({
    artist: name,
    album,
    song_count: songs.length,
  }),
});

test('selection takes the named lyric songs across albums, in order', () => {
  const songs = curatedSongs(artist.id, [
    { lyrics_set_id: albumB.id, song_indices: [0, 1] },
    { lyrics_set_id: albumA.id, song_indices: [2, 0, 99, 0] },
  ]);
  assert.deepEqual(songs.map((s) => s.title), ['three', 'one']);
  assert.equal(songs[0].curated, true);
  assert.deepEqual(songs[1].curated_from, { lyrics_set_id: albumA.id, album: 'First', index: 0 });
});

test('a selection with nothing to profile is refused', () => {
  assert.throws(
    () => curatedSongs(artist.id, [{ lyrics_set_id: albumB.id, song_indices: [1] }]),
    (err: any) => err instanceof CuratedSelectionError && err.status === 400,
  );
  assert.throws(() => curatedSongs(artist.id, []), CuratedSelectionError);
});

test("another artist's album is refused, not copied", () => {
  assert.throws(
    () => curatedSongs(artist.id, [{ lyrics_set_id: foreign.id, song_indices: [0] }]),
    (err: any) => err instanceof CuratedSelectionError && /another artist/.test(err.message),
  );
});

test('the build creates one curated album and a rebuild replaces its songs', async () => {
  const first = await buildCuratedProfile(
    artist.id,
    [{ lyrics_set_id: albumA.id, song_indices: [0] }],
    'test-provider',
    'test-model',
    built().build,
  );
  assert.equal(first.lyrics_set.album, CURATED_ALBUM);
  assert.equal(first.profile.lyrics_set_id, first.lyrics_set.id);
  assert.equal(first.lyrics_set.total_songs, 1);

  const second = await buildCuratedProfile(
    artist.id,
    [
      { lyrics_set_id: albumA.id, song_indices: [0, 1] },
      { lyrics_set_id: albumB.id, song_indices: [0] },
    ],
    'test-provider',
    'test-model',
    built().build,
  );
  assert.equal(second.lyrics_set.id, first.lyrics_set.id, 'a rebuild reuses the curated album');
  assert.equal(second.lyrics_set.total_songs, 3);

  const curated = db.getLyricsSets(artist.id).filter((set) => set.album === CURATED_ALBUM);
  assert.equal(curated.length, 1);
});

test("a user album with the curated name but no marker is left alone", async () => {
  const theirs = db.saveLyricsSet(artist.id, CURATED_ALBUM, 1, [{ title: 'mine', lyrics: 'keep me' }]);
  const result = await buildCuratedProfile(
    artist.id,
    [{ lyrics_set_id: albumA.id, song_indices: [1] }],
    'test-provider',
    undefined,
    built().build,
  );
  assert.notEqual(result.lyrics_set.id, theirs.id);
  const untouched = db.getLyricsSet(theirs.id);
  assert.equal(untouched?.songs[0].title, 'mine');
});

test('the request body maps both provider keys', () => {
  assert.deepEqual(curatedProfileRequest({ selections: [], provider: 'p', model: 'm' }), {
    selections: [],
    provider: 'p',
    model: 'm',
  });
  assert.equal(curatedProfileRequest({ selections: [], provider_name: 'old' }).provider, 'old');
  assert.equal(curatedProfileRequest(undefined).provider, undefined);
});

test('a request without a provider is refused before any album is touched', async () => {
  await assert.rejects(
    buildCuratedProfile(artist.id, [{ lyrics_set_id: albumA.id, song_indices: [0] }], '', undefined, built().build),
    (err: any) => err instanceof CuratedSelectionError && err.status === 400 && /provider/.test(err.message),
  );
});

test('an unknown artist is a 404', async () => {
  await assert.rejects(
    buildCuratedProfile(999_999, [{ lyrics_set_id: albumA.id, song_indices: [0] }], 'p', undefined, built().build),
    (err: any) => err instanceof CuratedSelectionError && err.status === 404,
  );
});
