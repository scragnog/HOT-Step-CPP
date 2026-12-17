// Unit coverage for the reference-name confinement shared by
// DELETE /api/mastering/references/:name and POST /api/mastering/run. Both
// take a name from the client and turn it into a path inside data/references.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), 'mastering-paths-'));
process.env.DATA_DIR = DATA_DIR;

const { referenceFile } = await import('./mastering.js');

test.after(() => fs.rmSync(DATA_DIR, { recursive: true, force: true }));

test('referenceFile accepts one plain segment directly inside the references folder', () => {
  const file = referenceFile('mix.wav');
  assert.ok(file);
  assert.equal(path.dirname(file), path.join(DATA_DIR, 'references'));
  assert.equal(path.basename(file), 'mix.wav');
});

test('referenceFile refuses traversal, separators, dot names and non-strings', () => {
  const bad: unknown[] = [
    '../outside.wav', '..\\outside.wav', 'a/b.wav', 'a\\b.wav', '/etc/passwd',
    '..', '.', '', ' ', 'C:\\outside.wav', 0, null, undefined, {}, ['a'],
  ];
  for (const name of bad) assert.equal(referenceFile(name), null, JSON.stringify(name));
});
