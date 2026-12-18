import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import type { AddressInfo } from 'node:net';

const dataDir = fs.mkdtempSync(path.resolve('.test-mastering-'));
process.env.DATA_DIR = dataDir;
const express = (await import('express')).default;
const { initDb, closeDb } = await import('../db/database.js');
const { default: authRoutes } = await import('./auth.js');
const { default: masteringRoutes, referenceFile } = await import('./mastering.js');
const refsDir = path.join(dataDir, 'references');

test('referenceFile resolves a single filename directly inside the references folder', () => {
  assert.equal(referenceFile('mix.wav'), path.join(refsDir, 'mix.wav'));
  for (const input of [null, 1, '', '.', '..', ' mix.wav ', 'folder/mix.wav', 'folder\\mix.wav', 'mix.wav\0']) {
    assert.equal(referenceFile(input), null);
  }
});

test('mastering screens reference uploads before writing to disk', async (t) => {
  initDb();
  t.after(closeDb);
  const app = express();
  app.use('/api/auth', authRoutes);
  app.use('/api/mastering', masteringRoutes);
  const server = app.listen(0, '127.0.0.1');
  t.after(() => new Promise<void>((resolve, reject) => server.close(err => err ? reject(err) : resolve())));
  await new Promise<void>(resolve => server.once('listening', resolve));
  const base = 'http://127.0.0.1:' + (server.address() as AddressInfo).port + '/api';
  const { token } = await (await fetch(base + '/auth/auto')).json();
  const upload = (file: string, auth?: string) => {
    const body = new FormData();
    body.append('file', new Blob(['fixture'], { type: 'application/octet-stream' }), file);
    return fetch(base + '/mastering/upload-reference', {
      method: 'POST', body, headers: auth ? { Authorization: 'Bearer ' + auth } : {},
    });
  };
  assert.equal((await upload('mix.WAV')).status, 401);
  assert.equal((await upload('notes.txt', token)).status, 400);
  assert.deepEqual(fs.readdirSync(refsDir), []);
  assert.equal((await upload('mix.WAV', token)).status, 200);
  assert.deepEqual(fs.readdirSync(refsDir), ['mix.WAV']);
});

test.after(() => fs.rmSync(dataDir, { recursive: true, force: true }));
