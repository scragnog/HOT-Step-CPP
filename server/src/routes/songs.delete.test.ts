import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

const directory = fs.mkdtempSync(path.resolve('.test-songs-delete-'));
process.env.DATA_DIR = directory;
const express = (await import('express')).default;
const { config } = await import('../config.js');
const database = await import('../db/database.js');
const auth = (await import('./auth.js')).default;
const songs = (await import('./songs.js')).default;

const columns = ['audio_url', 'mastered_audio_url', 'noadapter_audio_url', 'latent_url',
  'kick_stem_url', 'snare_stem_url', 'hihat_stem_url', 'disco_data_url'];
const suffixes = ['.wav', '_mastered.wav', '_noadapter.wav', '.latent', '_kick.wav', '_snare.wav', '_hihat.wav', '_disco.json'];
const sidecars = ['.lrc', '.lyrics.json', '.flash-codes.json', '.score.abc', '.semantic.json', '.yue2-request.json'];

test('every delete route removes all of a song\'s files and no other song\'s', async () => {
  // Never touch a real library.
  assert.equal(config.data.audioDir, path.join(directory, 'audio'));
  database.initDb();
  const db = database.getDb();
  fs.mkdirSync(config.data.audioDir, { recursive: true });
  const app = express();
  app.use(express.json());
  app.use('/auth', auth);
  app.use('/songs', songs);
  const server = app.listen(0, '127.0.0.1');
  await new Promise<void>(resolve => server.once('listening', resolve));
  const address = server.address();
  assert.ok(address && typeof address !== 'string');
  const base = `http://127.0.0.1:${address.port}`;
  try {
    const { token, user } = await (await fetch(`${base}/auth/auto`)).json() as { token: string; user: { id: string } };
    db.prepare("INSERT INTO users (id, username) VALUES ('other', 'other')").run();

    const addSong = (id: string, userId: string) => {
      const files = [...suffixes, ...sidecars].map(s => id + s);
      files.push(...suffixes.filter(s => s.endsWith('.wav')).map(s => id + s + '.engine.wav'));
      for (const file of files) fs.writeFileSync(path.join(config.data.audioDir, file), 'x');
      db.prepare(`INSERT INTO songs (id, user_id, title, ${columns}) VALUES (?, ?, 'fixture', ${columns.map(() => '?')})`)
        .run(id, userId, ...suffixes.map(s => `/audio/${id}${s}`));
      return files;
    };
    // The survivor's name starts with the deleted song's name, and belongs to
    // another user so that "delete all" must leave it alone too.
    const kept = addSong('take-2', 'other');

    const routes: [string, string, unknown?][] = [
      ['DELETE', '/songs/take'],
      ['POST', '/songs/bulk-delete', { ids: ['take'] }],
      ['DELETE', '/songs'],
    ];
    const setCover = (url: string, ...ids: string[]) => {
      for (const id of ids) db.prepare('UPDATE songs SET cover_url = ? WHERE id = ?').run(url, id);
    };
    const exists = (file: string) => fs.existsSync(path.join(config.data.audioDir, file));
    for (const [method, url, body] of routes) {
      addSong('take', user.id);
      fs.writeFileSync(path.join(config.data.audioDir, 'own-cover.png'), 'x');
      setCover('/audio/own-cover.png', 'take');
      // A sidecar that cannot be unlinked must not fail the delete.
      const stuck = path.join(config.data.audioDir, 'take.score.abc');
      fs.rmSync(stuck);
      fs.mkdirSync(stuck);
      const response = await fetch(base + url, { method, body: body ? JSON.stringify(body) : undefined,
        headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${token}` } });
      assert.equal(response.status, 200, `${method} ${url}`);
      fs.rmdirSync(stuck);
      assert.deepEqual(fs.readdirSync(config.data.audioDir).sort(), [...kept].sort(), `${method} ${url}`);
      assert.equal(db.prepare("SELECT 1 FROM songs WHERE id = 'take'").get(), undefined, `${method} ${url}`);
    }

    // An in-progress stem marker is not a file name.
    addSong('take', user.id);
    db.prepare("UPDATE songs SET kick_stem_url = 'extracting:job' WHERE id = 'take'").run();
    fs.rmSync(path.join(config.data.audioDir, 'take_kick.wav'));
    fs.rmSync(path.join(config.data.audioDir, 'take_kick.wav.engine.wav'));
    const response = await fetch(`${base}/songs/take`, { method: 'DELETE', headers: { Authorization: `Bearer ${token}` } });
    assert.equal(response.status, 200);
    assert.deepEqual(fs.readdirSync(config.data.audioDir).sort(), [...kept].sort());

    const call = async (method: string, url: string, body?: unknown) => {
      const res = await fetch(base + url, { method, body: body ? JSON.stringify(body) : undefined,
        headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${token}` } });
      assert.equal(res.status, 200, `${method} ${url}`);
    };
    const cover = path.join(config.data.audioDir, 'batch-cover.png');

    // A batch of takes shares one cover: it goes with the last song using it.
    addSong('one', user.id);
    addSong('two', user.id);
    fs.writeFileSync(cover, 'x');
    setCover('/audio/batch-cover.png', 'one', 'two');
    await call('DELETE', '/songs/one');
    assert.ok(exists('batch-cover.png'));
    await call('POST', '/songs/bulk-delete', { ids: ['two'] });
    assert.ok(!exists('batch-cover.png'));

    // Delete-all leaves a cover another user's song still shows.
    addSong('one', user.id);
    fs.writeFileSync(cover, 'x');
    setCover('/audio/batch-cover.png', 'one', 'take-2');
    await call('DELETE', '/songs');
    assert.ok(exists('batch-cover.png'));

    // A remote cover is not a local file, whatever its last segment says.
    addSong('one', user.id);
    setCover('https://example.invalid/take-2.wav', 'one');
    await call('DELETE', '/songs/one');
    assert.ok(exists('take-2.wav'));

    // A cover that cannot be unlinked must not fail the delete.
    addSong('one', user.id);
    fs.mkdirSync(path.join(config.data.audioDir, 'stuck-cover.png'));
    setCover('/audio/stuck-cover.png', 'one');
    await call('DELETE', '/songs/one');
  } finally {
    await new Promise(resolve => server.close(resolve));
    database.closeDb();
    fs.rmSync(directory, { recursive: true, force: true });
  }
});
