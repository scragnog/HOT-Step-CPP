import test from 'node:test';
import assert from 'node:assert/strict';
import Database from 'better-sqlite3';
import express from 'express';
import type { Server } from 'node:http';
import { AudioIntentQueue, AudioQueueError, MAX_IN_FLIGHT, type AudioQueueDeps } from './intentQueue.js';
import { createAudioQueueRouter } from '../../routes/audioQueue.js';

type Job = { status: string; error?: string; result?: unknown };

/** A fake generation queue: records submits, holds jobs, can hold a submit open. */
function harness(db = new Database(':memory:')) {
  db.exec('CREATE TABLE IF NOT EXISTS songs (id TEXT PRIMARY KEY, user_id TEXT, title TEXT)');
  const submits: Array<{ body: Record<string, unknown>; userId: string }> = [];
  const cancels: string[] = [];
  const switches: string[] = [];
  const jobs = new Map<string, Job>();
  let active = 'yue2';
  let next = 0;
  let gate: Promise<void> | null = null;
  let reply: ((body: Record<string, unknown>) => { ok: true; jobId: string } | { ok: false; status: number; body: Record<string, unknown> }) | null = null;
  const deps: AudioQueueDeps = {
    db,
    submit: async (body, userId) => {
      submits.push({ body, userId });
      if (gate) await gate;
      if (reply) return reply(body);
      const jobId = `job-${++next}`;
      jobs.set(jobId, { status: 'pending' });
      return { ok: true, jobId };
    },
    getJob: id => jobs.get(id),
    cancelJob: id => { cancels.push(id); const j = jobs.get(id); if (!j) return false; j.status = 'cancelled'; return true; },
    activeEngine: () => active,
    switchEngine: id => { switches.push(id); active = id; return true; },
    isEngine: id => ['ace', 'minimax-m3', 'yue2'].includes(id),
    now: () => 1000 + submits.length,
  };
  return {
    db, deps, submits, cancels, jobs, switches,
    queue: new AudioIntentQueue(deps),
    setActive: (id: string) => { active = id; },
    hold: () => { let open!: () => void; gate = new Promise(r => { open = r; }); return () => { gate = null; open(); }; },
    setReply: (fn: typeof reply) => { reply = fn; },
  };
}

const req = (extra: Record<string, unknown> = {}) => ({ caption: 'c', lyrics: 'l', seed: 1, expectedBackend: 'yue2', ...extra });

test('queue reads use current per-take song titles without changing the captured intent', () => {
  const h = harness();
  try {
    const input = { idempotencyKey: 'rename', request: req({ title: 'Submitted' }),
      meta: { view: { generation: { title: 'Submitted' } } } };
    const { item } = h.queue.enqueue(input, 'u');
    h.db.prepare('UPDATE audio_intents SET status = ?, result = ? WHERE id = ?')
      .run('succeeded', JSON.stringify({ songIds: ['first', 'missing', 'third', 'foreign'] }), item.id);
    h.db.prepare('INSERT INTO songs (id, user_id, title) VALUES (?, ?, ?)').run('first', 'u', 'Original');
    h.db.prepare('INSERT INTO songs (id, user_id, title) VALUES (?, ?, ?)').run('third', 'u', 'Third take');
    h.db.prepare('INSERT INTO songs (id, user_id, title) VALUES (?, ?, ?)').run('foreign', 'other', 'Private');
    const captured = h.db.prepare('SELECT request, request_hash, meta, result FROM audio_intents WHERE id = ?').get(item.id);
    h.db.prepare('UPDATE songs SET title = ? WHERE id = ?').run('Renamed', 'first');
    const reloaded = new AudioIntentQueue(h.deps);
    for (const read of [reloaded.get(item.id), reloaded.list()[0], reloaded.list('succeeded')[0], reloaded.enqueue(input, 'u').item]) {
      assert.deepEqual(read.songTitles, ['Renamed', null, 'Third take', null]);
      assert.equal(read.request.title, 'Submitted');
      assert.deepEqual(read.meta, input.meta);
    }
    h.db.prepare('DELETE FROM songs WHERE id = ?').run('first');
    assert.deepEqual(reloaded.get(item.id).songTitles, [null, null, 'Third take', null]);
    assert.deepEqual(h.db.prepare('SELECT request, request_hash, meta, result FROM audio_intents WHERE id = ?').get(item.id), captured);
  } finally { h.db.close(); }
});

test('browser import is atomic, idempotent, validates items, and resumes only chosen pending work', async () => {
  const h = harness();
  const input = { backupId: 'e5726199-d56b-4528-87de-37af04662579', choice: 'hold' as const, items: [
    { legacyId: 'pending-1', status: 'pending' as const, request: req(), meta: {} },
    { legacyId: 'sent-1', status: 'generating' as const, jobId: 'old-job', meta: {} },
  ] };
  const first = h.queue.importLegacy(input, 'u');
  assert.equal(first.imported, 2);
  assert.deepEqual(h.queue.importLegacy(input, 'u'), first);
  assert.equal(h.queue.list().length, 2);
  assert.equal(h.queue.get(first.items[0].itemId).status, 'held');
  assert.equal(h.queue.get(first.items[1].itemId).status, 'interrupted');
  await h.queue.tick();
  assert.equal(h.submits.length, 0);
  h.queue.resumeHeld([first.items[0].itemId]);
  await h.queue.tick();
  assert.equal(h.submits.length, 1);
  assert.deepEqual(h.submits[0].body, req());
  assert.throws(() => h.queue.importLegacy({ ...input, backupId: 'e5726199-d56b-4528-87de-37af04662580', items: [
    { legacyId: 'bad', status: 'pending', meta: {} },
  ] }, 'u'), /needs a resolved request/);
  assert.equal(h.queue.list().length, 2);
  h.queue.setPaused(true);
  const sent = h.queue.get(first.items[0].itemId);
  assert.equal(sent.status, 'submitted');
  assert.equal(sent.jobId, 'job-1');
  await h.queue.tick();
  assert.equal(h.submits.length, 1);
});

test('rollback pause preserves submitted job ids and never replays them', async () => {
  const h = harness();
  const receipt = h.queue.importLegacy({
    backupId: 'e5726199-d56b-4528-87de-37af04662581', choice: 'resume',
    items: [{ legacyId: 'pending', status: 'pending', request: req(), meta: {} }],
  }, 'u');
  await h.queue.tick();
  const id = receipt.items[0].itemId;
  const jobId = h.queue.get(id).jobId;
  assert.equal(jobId, 'job-1');
  h.queue.setPaused(true);
  const exported = h.queue.list();
  assert.equal(exported[0].status, 'submitted');
  assert.equal(exported[0].jobId, jobId);
  await h.queue.tick();
  assert.equal(h.submits.length, 1);
});

test('double submit with one key queues and renders once; another request under it is refused', async () => {
  const h = harness();
  const a = h.queue.enqueue({ idempotencyKey: 'song-1', request: req() }, 'u1');
  const b = h.queue.enqueue({ idempotencyKey: 'song-1', request: req() }, 'u2');
  assert.equal(a.created, true);
  assert.equal(b.created, false);
  assert.equal(b.item.id, a.item.id);
  assert.throws(() => h.queue.enqueue({ idempotencyKey: 'song-1', request: req({ caption: 'other' }) }, 'u1'),
    (e: unknown) => e instanceof AudioQueueError && e.status === 409);
  await h.queue.tick();
  await h.queue.tick();
  assert.equal(h.submits.length, 1);
  assert.equal(h.queue.list().length, 1);
});

test('two executors on one database never submit the same item twice', async () => {
  const db = new Database(':memory:');
  const one = harness(db);
  const two = harness(db);
  for (let i = 0; i < 3; i++) one.queue.enqueue({ idempotencyKey: `k${i}`, request: req({ seed: i }) }, 'u');
  const release = one.hold();
  const release2 = two.hold();
  const p = Promise.all([one.queue.tick(), two.queue.tick()]);
  release(); release2();
  await p;
  const seeds = [...one.submits, ...two.submits].map(s => s.body.seed).sort();
  assert.deepEqual(seeds, [0, 1, 2]);
});

test('restart: pending stays pending, submitting and submitted become interrupted, terminal untouched, nothing resubmitted', async () => {
  const db = new Database(':memory:');
  const before = harness(db);
  const ids = ['pending', 'submitting', 'submitted', 'succeeded', 'failed', 'cancelled'].map((s, i) => {
    const { item } = before.queue.enqueue({ idempotencyKey: s, request: req({ seed: i }) }, 'u');
    if (s !== 'pending') db.prepare('UPDATE audio_intents SET status = ?, job_id = ? WHERE id = ?').run(s, s === 'submitting' ? null : `old-${s}`, item.id);
    return [s, item.id] as const;
  });
  // New process: the old jobs map is gone.
  const after = harness(db);
  assert.equal(after.queue.reconcileAfterRestart(), 2);
  const status = Object.fromEntries(ids.map(([s, id]) => [s, after.queue.get(id).status]));
  assert.deepEqual(status, { pending: 'pending', submitting: 'interrupted', submitted: 'interrupted', succeeded: 'succeeded', failed: 'failed', cancelled: 'cancelled' });
  assert.match(after.queue.get(ids[2][1]).error!, /old-submitted/);
  assert.match(after.queue.get(ids[1][1]).error!, /may or may not have reached/);
  await after.queue.tick();
  await after.queue.tick();
  assert.deepEqual(after.submits.map(s => s.body.seed), [0]);   // only the never-sent item
});

test('cancel during submit: the job is cancelled as soon as the submit returns', async () => {
  const h = harness();
  const { item } = h.queue.enqueue({ idempotencyKey: 'k', request: req() }, 'u');
  const release = h.hold();
  const pass = h.queue.tick();
  await new Promise(r => setImmediate(r));
  assert.equal(h.queue.get(item.id).status, 'submitting');
  assert.equal(h.queue.cancel(item.id).cancelRequested, true);
  release();
  await pass;
  const done = h.queue.get(item.id);
  assert.equal(done.status, 'cancelled');
  assert.equal(done.jobId, 'job-1');
  assert.deepEqual(h.cancels, ['job-1']);
});

test('cancel during a submit that fails ends cancelled, not failed', async () => {
  const h = harness();
  const { item } = h.queue.enqueue({ idempotencyKey: 'k', request: req() }, 'u');
  h.setReply(() => ({ ok: false, status: 400, body: { error: 'bad' } }));
  const release = h.hold();
  const pass = h.queue.tick();
  await new Promise(r => setImmediate(r));
  h.queue.cancel(item.id);
  release();
  await pass;
  assert.equal(h.queue.get(item.id).status, 'cancelled');
});

test('cancel: pending stops at once; submitted cancels its job; terminal is refused', async () => {
  const h = harness();
  const p = h.queue.enqueue({ idempotencyKey: 'p', request: req() }, 'u').item;
  assert.equal(h.queue.cancel(p.id).status, 'cancelled');
  const s = h.queue.enqueue({ idempotencyKey: 's', request: req() }, 'u').item;
  await h.queue.tick();
  assert.equal(h.queue.get(s.id).status, 'submitted');
  assert.equal(h.queue.cancel(s.id).status, 'cancelled');
  assert.deepEqual(h.cancels, ['job-1']);
  assert.throws(() => h.queue.cancel(s.id), (e: unknown) => e instanceof AudioQueueError && e.status === 409);
  assert.equal(h.submits.length, 1);
});

test('retry renders a failed item again as a new attempt and keeps the old job id', async () => {
  const h = harness();
  const { item } = h.queue.enqueue({ idempotencyKey: 'k', request: req() }, 'u');
  await h.queue.tick();
  h.jobs.get('job-1')!.status = 'failed';
  h.jobs.get('job-1')!.error = 'engine crashed';
  await h.queue.tick();
  assert.equal(h.queue.get(item.id).status, 'failed');
  assert.equal(h.queue.get(item.id).error, 'engine crashed');
  const again = h.queue.retry(item.id);
  assert.equal(again.status, 'pending');
  assert.equal(again.attempt, 2);
  assert.deepEqual(again.previousJobIds, ['job-1']);
  await h.queue.tick();
  assert.equal(h.queue.get(item.id).jobId, 'job-2');
  assert.equal(h.submits.length, 2);
  assert.throws(() => h.queue.retry(item.id), (e: unknown) => e instanceof AudioQueueError && e.status === 409);
});

test('retry is also how an interrupted item renders again, and only then', async () => {
  const db = new Database(':memory:');
  const first = harness(db);
  const { item } = first.queue.enqueue({ idempotencyKey: 'k', request: req() }, 'u');
  await first.queue.tick();
  const second = harness(db);
  second.queue.reconcileAfterRestart();
  await second.queue.tick();
  assert.equal(second.submits.length, 0);
  second.queue.retry(item.id);
  await second.queue.tick();
  assert.equal(second.submits.length, 1);
  assert.deepEqual(second.queue.get(item.id).previousJobIds, ['job-1']);
});

test('backend switch between enqueue and run: the item waits for its engine and runs its snapshot unchanged', async () => {
  const h = harness();
  const request = req({ caption: 'resolved for yue2' });
  const { item } = h.queue.enqueue({ idempotencyKey: 'k', request }, 'u');
  h.setActive('ace');
  await h.queue.tick();
  assert.equal(h.submits.length, 0);
  assert.match(h.queue.get(item.id).waiting!, /yue2 engine; ace is active/);
  h.setActive('yue2');
  await h.queue.tick();
  assert.deepEqual(h.submits[0].body, request);
  assert.equal(h.queue.get(item.id).waiting, null);
});

test('a wrong-engine 409 fails once with its visible reason', async () => {
  const h = harness();
  const { item } = h.queue.enqueue({ idempotencyKey: 'k', request: req() }, 'u');
  const error = "Expected backend 'yue2' but the active backend is 'ace'";
  h.setReply(() => ({ ok: false, status: 409, body: { error, expectedBackend: 'yue2', activeBackend: 'ace' } }));
  await h.queue.tick();
  await h.queue.tick();
  const it = h.queue.get(item.id);
  assert.equal(it.status, 'failed');
  assert.equal(it.error, error);
  assert.equal(it.jobId, null);
  assert.equal(h.submits.length, 1);
});

test('a batch across engines drains with no further enqueue, whatever way each job ends (GH #414)', async () => {
  const h = harness();
  const engines = ['yue2', 'yue2', 'yue2', 'minimax-m3', 'yue2', 'yue2', 'minimax-m3', 'minimax-m3', 'ace', 'minimax-m3'];
  assert.ok(engines.length > MAX_IN_FLIGHT);
  engines.forEach((engine, i) => h.queue.enqueue({ idempotencyKey: `k${i}`, request: req({ seed: i, expectedBackend: engine }) }, 'u'));
  const ends = ['succeeded', 'failed', 'cancel'];
  let n = 0;
  for (let pass = 0; pass < 20; pass++) {
    await h.queue.tick();
    for (const it of h.queue.list('submitted')) {
      const end = ends[n++ % ends.length];
      if (end === 'cancel') h.queue.cancel(it.id); else h.jobs.get(it.jobId!)!.status = end;
    }
  }
  assert.deepEqual(h.queue.list().filter(it => !['succeeded', 'failed', 'cancelled'].includes(it.status)), []);
  assert.deepEqual(h.switches, ['minimax-m3', 'ace']);
  assert.deepEqual(h.submits.map(s => s.body.expectedBackend), [
    'yue2', 'yue2', 'yue2', 'yue2', 'yue2', 'minimax-m3', 'minimax-m3', 'minimax-m3', 'minimax-m3', 'ace']);
});

test('the queue never switches away from an engine the user picked', async () => {
  const h = harness();
  const a = h.queue.enqueue({ idempotencyKey: 'a', request: req() }, 'u').item;
  const b = h.queue.enqueue({ idempotencyKey: 'b', request: req({ expectedBackend: 'minimax-m3' }) }, 'u').item;
  await h.queue.tick();
  h.setActive('ace');                                  // by hand, while yue2 renders
  h.jobs.get(h.queue.get(a.id).jobId!)!.status = 'succeeded';
  await h.queue.tick();
  await h.queue.tick();
  assert.deepEqual(h.switches, []);
  assert.match(h.queue.get(b.id).waiting!, /minimax-m3 engine; ace is active/);
});

test('a request with no engine is pinned to the one active at enqueue', () => {
  const h = harness();
  h.setActive('minimax-m3');
  const { item } = h.queue.enqueue({ idempotencyKey: 'k', request: { caption: 'c' } }, 'u');
  assert.equal(item.engine, 'minimax-m3');
  assert.equal(item.request.expectedBackend, 'minimax-m3');
  assert.throws(() => h.queue.enqueue({ idempotencyKey: 'x', request: { expectedBackend: 'nope' } }, 'u'),
    (e: unknown) => e instanceof AudioQueueError && e.status === 400);
});

test('submitted items follow their jobs: success with result, failure with error, a lost job surfaces', async () => {
  const h = harness();
  const a = h.queue.enqueue({ idempotencyKey: 'a', request: req({ seed: 1 }) }, 'u').item;
  const b = h.queue.enqueue({ idempotencyKey: 'b', request: req({ seed: 2 }) }, 'u').item;
  const c = h.queue.enqueue({ idempotencyKey: 'c', request: req({ seed: 3 }) }, 'u').item;
  await h.queue.tick();
  h.jobs.set('job-1', { status: 'succeeded', result: { audioUrls: ['/audio/x.wav'], songIds: ['s'] } });
  h.jobs.set('job-2', { status: 'running' });
  h.jobs.delete('job-3');
  await h.queue.tick();
  assert.equal(h.queue.get(a.id).status, 'succeeded');
  assert.deepEqual(h.queue.get(a.id).result, { audioUrls: ['/audio/x.wav'], songIds: ['s'] });
  assert.equal(h.queue.get(b.id).status, 'submitted');
  assert.equal(h.queue.get(c.id).status, 'interrupted');
  assert.equal(h.submits.length, 3);
});

test('pause stops submissions but keeps following; resume continues; state persists', async () => {
  const h = harness();
  const a = h.queue.enqueue({ idempotencyKey: 'a', request: req({ seed: 1 }) }, 'u').item;
  await h.queue.tick();
  h.queue.setPaused(true);
  h.queue.enqueue({ idempotencyKey: 'b', request: req({ seed: 2 }) }, 'u');
  h.jobs.get('job-1')!.status = 'succeeded';
  await h.queue.tick();
  assert.equal(h.submits.length, 1);
  assert.equal(h.queue.get(a.id).status, 'succeeded');
  assert.equal(new AudioIntentQueue(h.deps).state().paused, true);
  h.queue.setPaused(false);
  await h.queue.tick();
  assert.equal(h.submits.length, 2);
});

test('a pause that lands while a submit is held open stops the rest of that pass', async () => {
  const h = harness();
  const items = [1, 2, 3].map(seed => h.queue.enqueue({ idempotencyKey: `k${seed}`, request: req({ seed }) }, 'u').item);
  const release = h.hold();
  const pass = h.queue.tick();
  await new Promise(r => setImmediate(r));
  assert.equal(h.submits.length, 1);           // the first submit is in flight
  h.queue.setPaused(true);                     // /pause completes now
  release();
  await pass;
  assert.deepEqual(h.submits.map(s => s.body.seed), [1]);
  assert.equal(h.queue.get(items[0].id).status, 'submitted');
  assert.deepEqual([items[1], items[2]].map(i => h.queue.get(i.id).status), ['pending', 'pending']);
  await h.queue.tick();
  assert.equal(h.submits.length, 1);           // still paused
  h.queue.setPaused(false);
  await h.queue.tick();
  assert.deepEqual(h.submits.map(s => s.body.seed), [1, 2, 3]);
});

test('at most MAX_IN_FLIGHT are submitted at once; engine not ready stops the pass', async () => {
  const h = harness();
  for (let i = 0; i < MAX_IN_FLIGHT + 2; i++) h.queue.enqueue({ idempotencyKey: `k${i}`, request: req({ seed: i }) }, 'u');
  await h.queue.tick();
  assert.equal(h.submits.length, MAX_IN_FLIGHT);
  for (const id of h.jobs.keys()) h.jobs.get(id)!.status = 'succeeded';
  h.setReply(() => ({ ok: false, status: 503, body: { error: 'Engine not ready' } }));
  await h.queue.tick();
  assert.equal(h.submits.length, MAX_IN_FLIGHT + 1);    // one try, then the pass stops
  assert.equal(h.queue.state().counts.pending, 2);
});

test('route: auth, validation, created vs existing, unknown item', async () => {
  const h = harness();
  const app = express();
  app.use(express.json());
  app.use('/api/audio-queue', createAudioQueueRouter(h.queue, r => (r.headers.authorization === 'Bearer good' ? 'u' : null)));
  const server: Server = await new Promise(resolve => { const s = app.listen(0, '127.0.0.1', () => resolve(s)); });
  const base = `http://127.0.0.1:${(server.address() as { port: number }).port}/api/audio-queue`;
  const call = (method: string, path: string, body?: unknown, token = 'good') => fetch(base + path, {
    method, headers: { 'content-type': 'application/json', authorization: `Bearer ${token}` }, body: body ? JSON.stringify(body) : undefined });
  try {
    assert.equal((await call('GET', '/state', undefined, 'stale')).status, 401);
    assert.equal((await call('POST', '/items', { request: {} })).status, 400);
    const first = await call('POST', '/items', { idempotencyKey: 'r1', request: req() });
    assert.equal(first.status, 201);
    const again = await call('POST', '/items', { idempotencyKey: 'r1', request: req() });
    assert.equal(again.status, 200);
    assert.equal(((await again.json()) as { created: boolean }).created, false);
    assert.equal((await call('GET', '/items/nope')).status, 404);
    assert.equal((await call('GET', '/items?status=bogus')).status, 400);
    assert.equal(((await (await call('POST', '/pause')).json()) as { paused: boolean }).paused, true);
  } finally {
    await new Promise(resolve => server.close(resolve));
  }
});

test('re-import after a rollback pause runs new work; held items stay held (any choice)', async () => {
  for (const choice of ['hold', 'discard', 'resume'] as const) {
    const h = harness();
    h.queue.setPaused(true);                     // what /migration/rollback-export leaves behind
    const receipt = h.queue.importLegacy({ backupId: `e5726199-d56b-4528-87de-37af0466259${choice.length}`, choice,
      items: [{ legacyId: 'old', status: 'pending', request: req({ seed: 9 }), meta: {} }] }, 'u');
    assert.equal(h.queue.state().paused, false, choice);
    h.queue.enqueue({ idempotencyKey: 'new', request: req({ seed: 1 }) }, 'u');
    await h.queue.tick();
    const old = h.queue.get(receipt.items[0].itemId).status;
    assert.deepEqual(h.submits.map(s => s.body.seed), choice === 'resume' ? [9, 1] : [1], choice);
    assert.equal(old, choice === 'hold' ? 'held' : choice === 'discard' ? 'cancelled' : 'submitted', choice);
    // Replaying the same import (a reload mid-handoff) also leaves the queue running.
    h.queue.setPaused(true);
    h.queue.importLegacy({ backupId: receipt.backupId, choice, items: [] }, 'u');
    assert.equal(h.queue.state().paused, false, `${choice} replay`);
  }
});

test('ACE songs that go up together tell the generation queue how many are coming', async () => {
  const h = harness();
  try {
    h.setActive('ace');
    for (const k of ['a', 'b', 'c']) h.queue.enqueue({ idempotencyKey: k, request: req({ expectedBackend: 'ace' }), meta: {} }, 'u');
    await h.queue.tick();
    assert.deepEqual(h.submits.map(s => s.body.lmBatchWave), [3, 3, 3]);
    // The captured request itself is untouched.
    assert.ok(!('lmBatchWave' in h.queue.list()[0].request));
  } finally { h.db.close(); }
});

test('a lone ACE song and other engines carry no wave hint', async () => {
  const h = harness();
  try {
    h.setActive('ace');
    h.queue.enqueue({ idempotencyKey: 'solo', request: req({ expectedBackend: 'ace' }), meta: {} }, 'u');
    await h.queue.tick();
    h.setActive('yue2');
    for (const k of ['y1', 'y2']) h.queue.enqueue({ idempotencyKey: k, request: req(), meta: {} }, 'u');
    await h.queue.tick();
    assert.deepEqual(h.submits.map(s => s.body.lmBatchWave), [undefined, undefined, undefined]);
  } finally { h.db.close(); }
});
