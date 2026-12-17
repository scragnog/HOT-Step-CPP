// seeds.test.ts — a request's subdir and seed name stay inside the seeds
// folder. Both reach the route from the browser, and the route used to join
// them straight onto the data root: `?subdir=../..` read and deleted anywhere
// the server could reach, and a seed named `_favorites` addressed the favorites
// index.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type { AddressInfo } from 'node:net';
import express from 'express';
import { config } from '../config.js';
import { apiErrorHandler } from './apiErrorHandler.js';
import seedsRouter, { resolveSeedFile, resolveSeedsDir } from './seeds.js';

const root = path.resolve('seeds-root');

/** True when `target` is `root` or below it. */
const inside = (target: string) => {
  const rel = path.relative(root, target);
  return rel === '' || (!rel.startsWith('..') && !path.isAbsolute(rel));
};

/** The refusal the API error handler turns into a 400. */
const refused = (err: unknown) => (err as { status?: number }).status === 400;

test('a subdir resolves inside the seeds folder', () => {
  assert.equal(resolveSeedsDir(root, ''), root);
  assert.equal(resolveSeedsDir(root, '.'), root);
  assert.equal(resolveSeedsDir(root, 'packs/2026'), path.join(root, 'packs', '2026'));
  assert.equal(resolveSeedsDir(root, './/packs'), path.join(root, 'packs'));
});

test('a subdir that climbs out is refused with 400', () => {
  for (const subdir of ['..', '../outside', 'packs/../../outside', '/etc', path.sep]) {
    assert.throws(() => resolveSeedsDir(root, subdir), refused, subdir);
  }
});

test('a seed name stays a file in its own folder', () => {
  const file = resolveSeedFile(root, '../../etc/passwd');
  assert.equal(path.dirname(file), root, file);
  assert.ok(file.endsWith('.json'), file);
  assert.ok(inside(resolveSeedFile(root, 'take 3', 'packs')), 'a subdir is honoured');
});

test('a seed name cannot choose the folder', () => {
  assert.throws(() => resolveSeedFile(root, 'fine', '../..'), refused);
});

test('reserved _ names cannot address the favorites index', () => {
  for (const name of ['_favorites', '_', '_anything']) {
    assert.throws(() => resolveSeedFile(root, name), refused, name);
  }
});

test('the route refuses a bad subdir or name and keeps the favorites index', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hotstep-seeds-'));
  const original = config.data.dir;
  config.data.dir = dir;
  const app = express();
  app.use(express.json());
  app.use('/api/seeds', seedsRouter);
  app.use('/api', apiErrorHandler);
  const server = app.listen(0, '127.0.0.1');
  await new Promise<void>((resolve) => server.once('listening', resolve));
  const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}/api/seeds`;
  const send = async (url: string, method = 'GET', body?: unknown) => {
    const res = await fetch(url, {
      method,
      headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    return { status: res.status, body: await res.json() };
  };
  const seedsDir = path.join(dir, 'seeds');
  try {
    // A save and a list still work, in the root and in a subfolder.
    assert.equal((await send(base, 'POST', { name: 'hook 1', seed: 42 })).status, 200);
    assert.equal((await send(base, 'POST', { name: 'take 3', seed: 7, subdir: 'packs' })).status, 200);
    const list = await send(base);
    assert.deepEqual(list.body.seeds.map((s: { name: string; seed: number }) => [s.name, s.seed]), [['hook 1', 42]]);
    const nested = await send(`${base}?subdir=packs`);
    assert.deepEqual(nested.body.seeds.map((s: { name: string }) => s.name), ['take 3']);

    // `..` is refused before it reads or writes anything.
    assert.equal((await send(`${base}?subdir=${encodeURIComponent('../..')}`)).status, 400);
    assert.equal((await send(base, 'POST', { name: 'x', seed: 1, subdir: '../..' })).status, 400);

    // A string seed is refused rather than written against `seed: number`.
    assert.equal((await send(base, 'POST', { name: 'bad', seed: 'abc' })).status, 400);

    // The favorites index is not addressable as a seed, even by delete.
    assert.equal((await send(`${base}/${encodeURIComponent('hook 1')}/favorite`, 'POST')).status, 200);
    assert.ok(fs.existsSync(path.join(seedsDir, '_favorites.json')), 'the index is written');
    assert.equal((await send(`${base}/_favorites`, 'DELETE')).status, 400);
    assert.ok(fs.existsSync(path.join(seedsDir, '_favorites.json')), 'the index survives the delete');
    assert.equal((await send(`${base}/_favorites`)).status, 400);
  } finally {
    config.data.dir = original;
    await new Promise<void>((resolve, reject) => server.close((err) => (err ? reject(err) : resolve())));
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
