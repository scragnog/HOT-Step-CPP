import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

process.env.DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), 'yue2-cover-resubmit-'));
const database = await import('../../../db/database.js');
database.initDb();
const { yue2Backend } = await import('./index.js');

test('a resubmitted Free cover recomputes clockScore instead of keeping the stale one', () => {
  const abc = 'X:1\nM:4/4\nL:1/4\nQ:1/4=120\nK:C\nV:Vocal\n% verse\nC4|C4|\n% chorus\nQ:1/4=60\nD4|D4|\n';
  const resolved: any = yue2Backend.resolveRequest({ caption: 'c', lyrics: '[Verse]\none\n[Chorus]\ntwo', yue2Abc: abc,
    yue2Cover: { sourceId: 's', tempo: 'free', clockScore: 'X:1\nQ:1/4=30\nK:C\n' } });
  const cover = resolved.options?.yue2Cover ?? resolved.options?.yue2?.yue2Cover;
  assert.ok(cover, `no captured cover in ${Object.keys(resolved)}`);
  assert.match(cover.clockScore, /Q:1\/4=120/);
  assert.doesNotMatch(cover.clockScore, /=30/);
});
