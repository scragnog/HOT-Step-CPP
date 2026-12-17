// audioQueueDb.test.ts — the pure half of the read-only legacy queue module.
//
// The IndexedDB plumbing cannot run in the test harness (no indexedDB), but the
// restore sanitiser is pure and is what turns a queue persisted mid-render into
// a queue that does not start renders on a page load. Tech-debt 191: every
// module that moved out of the store brings its test.
import assert from 'node:assert/strict';
import test from 'node:test';
import type { AudioQueueItem } from '@/types/audioQueue';
import { sanitizeRestoredItems } from './db';

const item = (over: Partial<AudioQueueItem> = {}): AudioQueueItem => ({
  id: 'q1',
  generation: {
    id: 1,
    profile_id: 0,
    provider: 'create',
    model: '',
    title: 'Track',
    caption: '',
    lyrics: '',
    created_at: '2026-01-01T00:00:00.000Z',
  },
  artistId: 0,
  artistName: '',
  preset: null,
  profileId: 0,
  lyricsSetId: 0,
  globalParams: {},
  status: 'pending',
  ...over,
});

test('a row stored mid-render reconnects as pending instead of resuming', () => {
  for (const status of ['generating', 'loading-adapter'] as const) {
    const [restored] = sanitizeRestoredItems([
      item({ id: status, status, progress: 42, elapsed: 9, stage: 'Working' }),
    ]);
    assert.equal(restored.status, 'pending', status);
    assert.equal(restored.stage, 'Reconnecting…', status);
    assert.equal(restored.progress, undefined, status);
    assert.equal(restored.elapsed, undefined, status);
  }
});

test('settled and waiting rows are left exactly as stored', () => {
  const waiting = item({ id: 'waiting', status: 'pending' });
  const done = item({ id: 'done', status: 'succeeded', progress: 100, audioUrl: '/a' });
  const failed = item({ id: 'failed', status: 'failed', error: 'why' });
  const restored = sanitizeRestoredItems([waiting, done, failed]);
  assert.equal(restored[0], waiting);
  assert.equal(restored[1], done);
  assert.equal(restored[2], failed);
});

test('the stored queue itself is not mutated', () => {
  const stored = item({ status: 'generating', progress: 10, elapsed: 2, stage: 'Working' });
  sanitizeRestoredItems([stored]);
  assert.equal(stored.status, 'generating');
  assert.equal(stored.progress, 10);
  assert.equal(stored.stage, 'Working');
});
