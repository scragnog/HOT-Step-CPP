// logger.test.ts — retention: `logs/` keeps the newest session folders.
//
// Each server start makes a `YYYY-MM-DD_HH-MM-SS` folder, so an install that is
// restarted daily accumulates them forever. `pruneSessions` is the whole rule
// (sort by name, which is the timestamp, drop the oldest); it runs on startup
// and must never throw.

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pruneSessions } from './logger.js';

const makeRoot = (names: string[]): string => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'hot-logs-'));
  for (const name of names) fs.mkdirSync(path.join(root, name));
  return root;
};

test('keeps the newest sessions and deletes the rest', () => {
  const root = makeRoot([
    '2026-01-01_10-00-00',
    '2026-01-02_10-00-00',
    '2026-01-03_10-00-00',
    '2026-01-04_10-00-00',
  ]);
  const removed = pruneSessions(root, 2);
  assert.deepEqual(removed, ['2026-01-01_10-00-00', '2026-01-02_10-00-00']);
  assert.deepEqual(fs.readdirSync(root).sort(), ['2026-01-03_10-00-00', '2026-01-04_10-00-00']);
  fs.rmSync(root, { recursive: true, force: true });
});

test('leaves folders that are not session stamps alone', () => {
  const root = makeRoot(['2026-01-01_10-00-00', '2026-01-02_10-00-00', 'notes', 'gen_old']);
  // `notes` and `gen_old` are not session names; only the stamp is over the cap.
  const removed = pruneSessions(root, 1);
  assert.deepEqual(removed, ['2026-01-01_10-00-00']);
  assert.ok(fs.existsSync(path.join(root, 'notes')));
  assert.ok(fs.existsSync(path.join(root, 'gen_old')));
  fs.rmSync(root, { recursive: true, force: true });
});

test('a missing root is a no-op, not a throw', () => {
  assert.deepEqual(pruneSessions(path.join(os.tmpdir(), 'hot-logs-does-not-exist')), []);
});
