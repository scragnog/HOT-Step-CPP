import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import type { AddressInfo } from 'node:net';
import express from 'express';
import { config } from '../config.js';
import { apiErrorHandler } from './apiErrorHandler.js';
import seedsRouter, { resolveSeedFile, resolveSeedsDir } from './seeds.js';

test('seed paths support relative packs and reject absolute subfolders and reserved names', () => {
  const root = path.resolve('seeds-fixture');
  assert.equal(resolveSeedsDir(root, 'packs/takes'), path.join(root, 'packs', 'takes'));
  assert.equal(resolveSeedFile(root, 'take 3', 'packs'), path.join(root, 'packs', 'take 3.json'));
  assert.throws(() => resolveSeedsDir(root, path.resolve('other-fixture')), { status: 400 });
  assert.throws(() => resolveSeedFile(root, '_favorites'), { status: 400 });
});

test('seed routes validate values and keep older seed files readable', async (t) => {
  const dir = fs.mkdtempSync(path.resolve('.test-seeds-'));
  const original = config.data.dir;
  config.data.dir = dir;
  const app = express();
  app.use(express.json());
  app.use('/api/seeds', seedsRouter);
  app.use('/api', apiErrorHandler);
  const server = app.listen(0, '127.0.0.1');
  t.after(async () => {
    config.data.dir = original;
    await new Promise<void>((resolve, reject) => server.close(err => err ? reject(err) : resolve()));
    fs.rmSync(dir, { recursive: true, force: true });
  });
  await new Promise<void>(resolve => server.once('listening', resolve));
  const base = 'http://127.0.0.1:' + (server.address() as AddressInfo).port + '/api/seeds';
  const save = (body: unknown) => fetch(base, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });

  for (const seed of ['', true, [], 'Infinity', 'abc']) {
    assert.equal((await save({ name: 'bad', seed })).status, 400, JSON.stringify(seed));
  }
  const saved = await save({ name: 'take 3', seed: '7.9', subdir: 'packs' });
  assert.equal(saved.status, 200);
  assert.equal((await saved.json()).seed, 7);
  const nested = await fetch(base + '?subdir=packs');
  assert.deepEqual((await nested.json()).seeds.map((seed: { name: string }) => seed.name), ['take 3']);

  assert.equal((await save({ name: '_favorites', seed: 1 })).status, 400);
  const seedsDir = path.join(dir, 'seeds');
  fs.writeFileSync(path.join(seedsDir, 'old.json'), '{"seed":"42","metadata":[]}');
  fs.writeFileSync(path.join(seedsDir, 'bad.json'), '{"seed":"abc"}');
  fs.writeFileSync(path.join(seedsDir, '_favorites.json'), '["old",null,"_favorites"]');
  const old = await fetch(base + '/old');
  assert.equal((await old.json()).seed, 42);
  assert.equal((await fetch(base + '/bad')).status, 404);
  assert.equal((await fetch(base + '/_favorites')).status, 400);
  const favorites = await fetch(base + '/favorites');
  assert.deepEqual((await favorites.json()).seeds.map((seed: { name: string }) => seed.name), ['old']);
});
