// The re-post-process job TTL counts from when the job finished, not when it
// was created, so a job that queued for a long time is still readable.
// Run: npx tsx --test src/services/generation/rePostProcessTtl.test.ts

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { pruneJobs, JOB_TTL_MS, type RePostProcessJob } from './rePostProcess.js';

test('TTL runs from finishedAt; running jobs and fresh finishes survive', () => {
  const now = 10 * JOB_TTL_MS;
  const job = (id: string, finishedAt?: number): RePostProcessJob =>
    ({ id, songId: 's', status: finishedAt ? 'succeeded' : 'running', stage: '', createdAt: 0, finishedAt });
  const map = new Map([
    ['old', job('old', now - JOB_TTL_MS - 1)],
    ['fresh', job('fresh', now - 1000)], // created ages ago, finished just now
    ['running', job('running')],
  ]);
  pruneJobs(map, now);
  assert.deepEqual([...map.keys()].sort(), ['fresh', 'running']);
});

test('revert removes mastered quality while preserving raw quality', async t => {
  const fs = await import('node:fs');
  const path = await import('node:path');
  const { config } = await import('../../config.js');
  const { initDb, closeDb, getDb } = await import('../../db/database.js');
  const { revertPostProcessing } = await import('./rePostProcess.js');
  const dir = fs.mkdtempSync(path.resolve('.tmp-revert-quality-'));
  const previous = config.data.dir;
  config.data.dir = dir;
  t.after(() => { closeDb(); config.data.dir = previous; fs.rmSync(dir, { recursive: true, force: true }); });
  initDb();
  getDb().prepare('INSERT INTO users (id, username) VALUES (?, ?)').run('test-user', 'test-user');
  const quality = JSON.stringify({ unmastered: { score: 0.7 }, mastered: { score: 0.9 } });
  getDb().prepare('INSERT INTO songs (id, user_id, mastered_audio_url, quality_scores) VALUES (?, ?, ?, ?)')
    .run('test-song', 'test-user', '/audio/nonexistent-master.wav', quality);
  const song = getDb().prepare('SELECT * FROM songs WHERE id = ?').get('test-song');
  assert.equal(revertPostProcessing(song), true);
  const row = getDb().prepare('SELECT mastered_audio_url, quality_scores FROM songs WHERE id = ?').get('test-song') as any;
  assert.equal(row.mastered_audio_url, '');
  assert.deepEqual(JSON.parse(row.quality_scores), { unmastered: { score: 0.7 } });
});
