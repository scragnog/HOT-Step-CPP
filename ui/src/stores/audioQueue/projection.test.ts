// audioQueueProjection.test.ts — the pure queue projection, without the store.
//
// The projection moved out of audioGenQueueStore so it could
// be tested with no window, IndexedDB or Query cache. These cases pin the parts
// the store's own tests only reach through a full apply: status mapping,
// per-take rows, and the failed-render rows that never got a queue item.
import assert from 'node:assert/strict';
import test from 'node:test';
import { failedRenderRows, projectServerItem, projectTakeSiblings } from './projection';
import type { AudioQueueItem } from '@/types/audioQueue';
import type { AudioIntentItem } from '../../../../server/src/contracts/audioQueue';
import type { WorkflowJob } from '../../../../server/src/contracts/workflow';

const intent = (over: Partial<AudioIntentItem> = {}): AudioIntentItem => ({
  id: 'srv-1',
  idempotencyKey: 'key-1',
  status: 'succeeded',
  engine: 'ace',
  request: { title: 'Request title' },
  meta: null,
  jobId: 'job-1',
  attempt: 1,
  previousJobIds: [],
  waiting: null,
  cancelRequested: false,
  error: null,
  result: null,
  createdAt: 1_700_000_000_000,
  updatedAt: 1_700_000_000_000,
  elapsedSeconds: 12,
  ...over,
});

const view = (over: Partial<AudioQueueItem> = {}): Record<string, unknown> =>
  ({
    id: 'row-1',
    generation: {
      id: 1,
      profile_id: 0,
      provider: 'lyric-studio',
      model: '',
      title: 'Submitted title',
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
    ...over,
  }) as Record<string, unknown>;

test('server status maps onto the queue status, with the terminal flags set', () => {
  const succeeded = projectServerItem(
    intent({ result: { audioUrls: ['/a'], songIds: ['song-a'], duration: 41 } }),
  );
  assert.equal(succeeded.status, 'succeeded');
  assert.equal(succeeded.progress, 100);
  assert.equal(succeeded.stage, 'Complete!');
  assert.equal(succeeded.audioUrl, '/a');
  assert.equal(succeeded.songId, 'song-a');
  assert.equal(succeeded.audioDuration, 41);
  assert.equal(succeeded.elapsed, 12);
  assert.equal(succeeded.serverQueueId, 'srv-1');

  for (const status of ['failed', 'cancelled', 'interrupted'] as const) {
    const failed = projectServerItem(intent({ status, error: 'why' }));
    assert.equal(failed.status, 'failed', status);
    assert.equal(failed.error, 'why', status);
  }

  const held = projectServerItem(intent({ status: 'held', waiting: null }));
  assert.equal(held.status, 'pending');
  assert.equal(held.stage, 'Waiting for resume');

  const pending = projectServerItem(intent({ status: 'pending', waiting: 'Paused' }));
  assert.equal(pending.status, 'pending');
  assert.equal(pending.stage, 'Paused');

  for (const status of ['submitting', 'submitted'] as const) {
    assert.equal(projectServerItem(intent({ status })).status, 'generating', status);
  }
});

test('a previous row keeps the fields only this browser knows', () => {
  const previous: AudioQueueItem = {
    id: 'row-1',
    generation: {
      id: 1,
      profile_id: 0,
      provider: 'lyric-studio',
      model: '',
      title: 'Renamed locally',
      caption: '',
      lyrics: '',
      created_at: '2026-01-01T00:00:00.000Z',
    },
    artistId: 7,
    artistName: 'Artist',
    preset: null,
    profileId: 0,
    lyricsSetId: 0,
    globalParams: { steps: 8 },
    status: 'generating',
    progress: 42,
    mm3Take: 0,
    coverUrl: '/cover.jpg',
  };
  const item = projectServerItem(
    intent({
      status: 'submitted',
      meta: { view: view({ globalParams: { steps: 8 } }) },
      result: { audioUrls: ['/new'] },
    }),
    previous,
  );
  assert.equal(item.artistId, 7);
  assert.equal(item.coverUrl, '/cover.jpg', 'a browser-only field survives the refresh');
  assert.deepEqual(item.globalParams, { steps: 8 });
  assert.equal(item.progress, 42, 'a live row keeps its progress until the server says done');
  assert.equal(item.generation.title, 'Submitted title', 'the server title wins');
});

test('a multi-song render fans out into one row per song, siblings marked', () => {
  const server = intent({
    id: 'srv-takes',
    jobId: 'job-takes',
    meta: { view: view({ id: 'row-takes' }) },
    result: { songIds: ['a', 'b', 'c'], audioUrls: ['/a', '/b', '/c'], durations: [10, 20, 30] },
    songTitles: ['One', 'Two', null],
  });
  const item = projectServerItem(server);
  const siblings = projectTakeSiblings(item, server, new Map());
  assert.equal(item.mm3TakeCount, 3);
  assert.equal(item.batchId, 'job-takes');
  assert.equal(siblings.length, 2, 'the enqueued row is take 0');
  assert.deepEqual(
    siblings.map((s) => s.id),
    ['row-takes:take1', 'row-takes:take2'],
  );
  assert.equal(siblings[0].mm3TakeOf, item.id);
  assert.equal(siblings[0].songId, 'b');
  assert.equal(siblings[0].audioDuration, 20);
  assert.equal(siblings[0].generation.title, 'Two');
  assert.equal(siblings[1].generation.title, 'Submitted title', 'a missing title falls back');
});

test('a take that produced no song is the dropped-candidate failure', () => {
  const server = intent({
    id: 'srv-drop',
    meta: { view: view({ id: 'row-drop' }) },
    result: { songIds: ['a'], audioUrls: ['/a'] },
  });
  const item = projectServerItem(server);
  item.mm3TakeCount = 2;
  const [sibling] = projectTakeSiblings(item, server, new Map());
  assert.equal(sibling.status, 'failed');
  assert.equal(sibling.stage, 'No natural ending');
  assert.match(String(sibling.error), /Require Natural Ending/);
});

const job = (over: Partial<WorkflowJob> = {}): WorkflowJob => ({
  id: 'wf-1',
  kind: 'lyric-render',
  idempotencyKey: 'wf-key',
  status: 'succeeded',
  input: { items: [] },
  attempt: 1,
  cancelRequested: false,
  audioIntentIds: [],
  result: null,
  error: null,
  lastSeq: 1,
  createdAt: 1_700_000_000_000,
  startedAt: 1_700_000_000_001,
  finishedAt: 1_700_000_000_002,
  updatedAt: 1_700_000_000_002,
  ...over,
});

test('failed renders: unqueued errors of a succeeded job become retryable rows', () => {
  const failedJob = job({
    input: {
      items: [
        { type: 'song', view: view({ id: 'unused' }) },
        { type: 'song', view: view({ id: 'unused-2' }) },
      ],
    },
    result: {
      results: [
        { index: 1, status: 'error', unqueued: true, error: 'preset missing' },
        { index: 0, status: 'ok' },
      ],
    },
  });
  const rows = failedRenderRows(failedJob, new Set());
  assert.equal(rows.length, 1);
  assert.equal(rows[0].id, 'failed-render:wf-1:1');
  assert.equal(rows[0].status, 'failed');
  assert.equal(rows[0].error, 'preset missing');
  assert.deepEqual(rows[0].failedRender, { key: 'wf-1:1', intent: undefined });
  assert.equal(failedRenderRows(failedJob, new Set(['wf-1:1'])).length, 0, 'dismissed');
});

test('failed renders: a job that queued nothing names every item it had', () => {
  const interrupted = job({
    status: 'failed',
    error: 'engine crashed',
    input: {
      items: [
        { type: 'song', intent: { kind: 'written-song' } },
        { type: 'song' },
        { type: 'song', intent: { kind: 'written-song' } },
      ],
    },
  });
  const rows = failedRenderRows(interrupted, new Set());
  assert.deepEqual(
    rows.map((row) => row.id),
    ['failed-render:wf-1:0', 'failed-render:wf-1:2'],
  );
  assert.equal(rows[0].error, 'engine crashed');
  assert.equal(rows[0].generation.provider, 'lyric-studio');
});

test('failed renders: a job that queued something has no job-level rows', () => {
  const partial = job({
    status: 'failed',
    audioIntentIds: ['srv-1'],
    input: { items: [{ type: 'song', intent: { kind: 'written-song' } }] },
  });
  assert.deepEqual(failedRenderRows(partial, new Set()), []);
});
