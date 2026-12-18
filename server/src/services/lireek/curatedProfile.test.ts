import assert from 'node:assert/strict';
import { once } from 'node:events';
import fs from 'node:fs';
import type { AddressInfo } from 'node:net';
import path from 'node:path';
import { after, test } from 'node:test';
import express from 'express';

const directory = fs.mkdtempSync(path.resolve('.test-curated-profile-'));
process.env.DATA_DIR = directory;
const database = await import('../../db/database.js');
const db = await import('../../db/lireekDb.js');
const { buildCuratedProfile, curatedSongs, curatedProfileRequest, CURATED_ALBUM, CuratedSelectionError } =
  await import('./curatedProfile.js');
database.initDb();
after(() => {
  database.closeDb();
  fs.rmSync(directory, { recursive: true, force: true });
});

const artist = db.getOrCreateArtist('Fixture A');
const other = db.getOrCreateArtist('Fixture B');
const firstAlbum = db.saveLyricsSet(artist.id, 'First', 3, [
  { title: 'One', lyrics: 'I walk along the road' },
  { title: 'Two', lyrics: 'I watch the evening light' },
  { title: 'Instrumental', lyrics: '', instrumental: true },
]);
const secondAlbum = db.saveLyricsSet(artist.id, 'Second', 2, [
  { title: 'Three', lyrics: 'The street is quiet now' },
  { title: 'Blank', lyrics: '  ' },
]);
const foreign = db.saveLyricsSet(other.id, 'Foreign', 1, [{ title: 'Four', lyrics: 'I cross the square' }]);
const first = [{ lyrics_set_id: firstAlbum.id, song_indices: [0] }];
const second = [{ lyrics_set_id: secondAlbum.id, song_indices: [0] }];
const build = async (name: string) => ({ artist: name });

test('selects distinct vocal songs across albums in request order and marks their origin', () => {
  const songs = curatedSongs(artist.id, [
    { lyrics_set_id: secondAlbum.id, song_indices: [0, 1] },
    { lyrics_set_id: String(firstAlbum.id), song_indices: [2, '0', 99, 0, null] },
  ]);
  assert.deepEqual(songs.map(song => song.title), ['Three', 'One']);
  assert.ok(songs.every(song => song.curated === true));
  assert.deepEqual(songs[1].curated_from, { lyrics_set_id: firstAlbum.id, album: 'First', index: 0 });
});

test('refuses empty, lyricless, foreign and missing inputs', async () => {
  const hasStatus = (status: number) => (error: unknown) =>
    error instanceof CuratedSelectionError && error.status === status;
  assert.throws(() => curatedSongs(artist.id, []), hasStatus(400));
  assert.throws(() => curatedSongs(artist.id, [{ lyrics_set_id: secondAlbum.id, song_indices: [1] }]), hasStatus(400));
  assert.throws(() => curatedSongs(artist.id, [...first, { lyrics_set_id: foreign.id, song_indices: [0] }]), hasStatus(400));
  assert.throws(() => curatedSongs(artist.id, [{ lyrics_set_id: 999999, song_indices: [0] }]), hasStatus(404));
  await assert.rejects(buildCuratedProfile(999999, first, 'ollama', undefined, build), hasStatus(404));
  await assert.rejects(buildCuratedProfile(artist.id, first, '', undefined, build), hasStatus(400));
  await assert.rejects(buildCuratedProfile(artist.id, first, 'unknown', undefined, build), hasStatus(400));
  assert.equal(db.getLyricsSets(artist.id).filter(set => set.album === CURATED_ALBUM).length, 0);
});

test('reuses one dedicated album through overlapping rebuilds and leaves a same-name user album alone', async () => {
  const userAlbum = db.saveLyricsSet(artist.id, CURATED_ALBUM, 0, []);
  const [initial, overlap] = await Promise.all([
    buildCuratedProfile(artist.id, first, 'ollama', undefined, build),
    buildCuratedProfile(artist.id, second, 'ollama', undefined, build),
  ]);
  assert.notEqual(initial.lyrics_set.id, userAlbum.id);
  assert.equal(initial.lyrics_set.id, overlap.lyrics_set.id);
  assert.deepEqual(db.getLyricsSet(userAlbum.id)?.songs, []);
  assert.equal(db.getLyricsSets(artist.id).filter(set => set.album === CURATED_ALBUM).length, 2);

  const rebuilt = await buildCuratedProfile(artist.id, [...second, ...first], 'ollama', undefined, build);
  assert.equal(rebuilt.lyrics_set.id, initial.lyrics_set.id);
  assert.equal(rebuilt.profile.lyrics_set_id, rebuilt.lyrics_set.id);
  assert.equal(rebuilt.lyrics_set.total_songs, 2);
  assert.deepEqual(rebuilt.lyrics_set.songs.map((song: { title: string }) => song.title), ['Three', 'One']);
});

test('leaves the previous selection intact when the build or profile write fails', async t => {
  const existing = await buildCuratedProfile(artist.id, first, 'ollama', undefined, build);
  await assert.rejects(buildCuratedProfile(artist.id, second, 'ollama', undefined, async () => {
    throw new Error('fixture build failed');
  }), /fixture build failed/);
  const conn = database.getDb();
  conn.exec("CREATE TEMP TRIGGER refuse_profile BEFORE INSERT ON profiles BEGIN SELECT RAISE(ABORT, 'fixture save failed'); END");
  t.after(() => conn.exec('DROP TRIGGER refuse_profile'));
  await assert.rejects(buildCuratedProfile(artist.id, second, 'ollama', undefined, build), /fixture save failed/);
  assert.deepEqual(db.getLyricsSet(existing.lyrics_set.id)?.songs, existing.lyrics_set.songs);
});

test('accepts both provider keys and prefers the current key', () => {
  assert.deepEqual(curatedProfileRequest({ selections: first, provider: 'ollama', provider_name: 'old', model: 'model' }), {
    selections: first, provider: 'ollama', model: 'model',
  });
  assert.equal(curatedProfileRequest({ provider_name: 'old' }).provider, 'old');
});

test('serves the app JSON and SSE routes with the profiler and database', async t => {
  const { default: lireek } = await import('../../routes/lireek.js');
  const { getProvider } = await import('./llm/registry.js');
  const call = t.mock.method(getProvider('ollama'), 'call', async () => '{}');
  const app = express();
  app.use(express.json());
  app.use('/api/lireek', lireek);
  const server = app.listen(0, '127.0.0.1');
  t.after(() => new Promise<void>(resolve => { server.close(() => resolve()); }));
  await once(server, 'listening');
  const { port } = server.address() as AddressInfo;
  const url = 'http://127.0.0.1:' + port + '/api/lireek/artists/' + artist.id + '/curated-profile';
  const post = (suffix: string, body: object) => fetch(url + suffix, {
    method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body),
  });

  const invalid = await post('-stream', { selections: [], provider: 'ollama' });
  assert.equal(invalid.status, 400);
  assert.match((await invalid.json()).error, /Select at least one song/);
  assert.equal(call.mock.callCount(), 0);

  const json = await post('', { selections: first, provider_name: 'ollama', model: 'fixture' });
  assert.equal(json.status, 200);
  const saved = await json.json();
  assert.equal(saved.profile.lyrics_set_id, saved.lyrics_set.id);
  assert.equal(saved.profile.model, 'fixture');
  const stream = await post('-stream', { selections: second, provider: 'ollama' });
  assert.equal(stream.status, 200);
  assert.match(stream.headers.get('content-type') ?? '', /text\/event-stream/);
  const events = await stream.text();
  assert.match(events, /event: phase/);
  const completion = events.match(/event: complete\ndata: (.+)/);
  assert.ok(completion);
  const rebuilt = JSON.parse(completion[1]);
  assert.equal(rebuilt.lyrics_set.id, saved.lyrics_set.id);
  assert.deepEqual(rebuilt.lyrics_set.songs.map((song: { title: string }) => song.title), ['Three']);
});
