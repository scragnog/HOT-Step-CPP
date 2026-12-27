// workflowApi.test.ts — followJob against the real /api/workflows router: a
// stream that drops mid-job resumes from the last event, with nothing lost or
// repeated. No UI test runner is wired up; run with the server's tsx:
//   (cd server && node --import tsx --test ../ui/src/services/workflowApi.test.ts)
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { startWorkflowTestServer, z } from '../../../server/src/services/workflows/testServer';
import type { WorkflowEvent } from '../../../server/src/contracts/workflow';
import { followJob, revisionedRequest, workflowApi } from './workflowApi';
// Stale-revision 409s now surface as the shared ApiError (status +
// currentRevision + reason), not a workflow-local error class.
import { ApiError } from './apiError';
import { setAuthToken } from './axiosClient';

test('eight unfinished jobs hold no render streams and at most two live streams per tab', async t => {
  const streams = new Set<string>();
  const polls = new Set<string>();
  t.mock.method(globalThis, 'fetch', async (url: string, init: RequestInit) => {
    if (url.includes('/events?')) {
      streams.add(url);
      return new Promise<Response>((_, reject) => {
        init.signal!.addEventListener('abort', () => { streams.delete(url); reject(init.signal!.reason); });
      });
    }
    polls.add(url);
    return Response.json({ job: { status: 'running', lastSeq: 0 }, events: [], gap: false });
  });

  // Run the live case twice to check that abort releases both slots.
  for (const mode of ['poll', undefined, undefined] as const) {
    polls.clear();
    const controller = new AbortController();
    const jobs = Array.from({ length: 8 }, (_, i) =>
      followJob(String(i), { onEvent: () => {} }, { mode, signal: controller.signal }));
    try {
      await new Promise(resolve => setImmediate(resolve));
      assert.equal(streams.size, mode === 'poll' ? 0 : 2);
      assert.equal(polls.size, 8 - streams.size);
    } finally {
      controller.abort();
      assert.deepEqual(await Promise.all(jobs), Array(8).fill(null));
      assert.equal(streams.size, 0);
    }
  }
});

test('polls resume after a drop, skip duplicates and finish on the current attempt', async t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const urls: string[] = [];
  const failure = { seq: 4, type: 'item-error', data: { error: 'first try' } };
  t.mock.method(globalThis, 'fetch', async (url: string) => {
    urls.push(url);
    switch (urls.length) {
      case 1: return Response.json({ job: { status: 'running', lastSeq: 4 }, events: [failure], gap: true });
      case 2: return Response.json({ job: { status: 'running', lastSeq: 4 }, events: [], gap: false });
      case 3: return Response.json({ error: 'offline' }, { status: 503 });
      default: return Response.json({
        job: { status: 'succeeded', lastSeq: 7 }, gap: false,
        events: [failure, ...['failed', 'running', 'succeeded'].map((status, i) =>
          ({ seq: i + 5, type: 'status', data: { status } }))],
      });
    }
  });
  const events: number[] = [], snapshots: boolean[] = [], errors: unknown[] = [];
  const done = followJob('render', {
    onEvent: e => events.push(e.seq),
    onSnapshot: (_, gap) => snapshots.push(gap),
    onError: e => errors.push(e),
  }, { mode: 'poll', after: 1 });
  for (const ms of [2500, 2500, 5000]) {
    await new Promise(resolve => setImmediate(resolve));
    t.mock.timers.tick(ms);
  }
  assert.equal(await done, 'succeeded');
  assert.deepEqual(urls, [1, 4, 4, 4].map(n => `/api/workflows/jobs/render?after=${n}`));
  assert.deepEqual(events, [4, 5, 6, 7]);
  assert.deepEqual(snapshots, [true, false]);
  assert.equal(errors.length, 1);
});

test('both job transports reject permanent request errors without retrying', async t => {
  for (const status of [400, 401, 404]) {
    const request = t.mock.method(globalThis, 'fetch', async () => Response.json({}, { status }));
    for (const mode of ['poll', 'stream'] as const) {
      await assert.rejects(followJob('invalid', { onEvent: () => {} }, { mode }),
        (e: unknown) => e instanceof ApiError && e.status === status);
    }
    assert.equal(request.mock.callCount(), 2);
    request.mock.restore();
  }
});

test('followJob resumes after a dropped stream without losing or repeating events', async () => {
  const http = await startWorkflowTestServer();
  const { jobs } = http;
  let release!: () => void;
  const step = new Promise<void>(r => { release = r; });
  jobs.register({
    kind: 'count', input: z.object({ n: z.number() }),
    run: async ctx => {
      ctx.emit('progress', { i: 1 });
      await step;
      for (let i = 2; i <= ctx.input.n; i++) ctx.emit('progress', { i });
      return 'done';
    },
  });
  const base = http.origin;

  // Relative URLs go to the test server; the first stream is cut after its first event.
  const realFetch = globalThis.fetch;
  let streams = 0;
  globalThis.fetch = (async (url: string, init?: RequestInit) => {
    const response = await realFetch(base + url, init);
    if (!url.includes('/events') || streams++ > 0) return response;
    const reader = response.body!.getReader();
    let seen = '';
    const cut = new ReadableStream<Uint8Array>({
      async pull(controller) {
        const { value, done } = await reader.read();
        if (done) { controller.close(); return; }
        controller.enqueue(value);
        seen += new TextDecoder().decode(value);
        if (seen.includes('"progress"')) { void reader.cancel(); controller.error(new Error('network dropped')); }
      },
    });
    return new Response(cut, { status: response.status, headers: response.headers });
  }) as typeof fetch;

  try {
    setAuthToken('t');  // the session accessor is the bearer's source of truth now
    const { job } = await workflowApi.submit('count', 'k', { n: 5 });
    const events: WorkflowEvent[] = [];
    const errors: unknown[] = [];
    const snapshots: boolean[] = [];
    const done = followJob(job.id, {
      onEvent: e => { events.push(e); if (e.type === 'progress' && (e.data as { i: number }).i === 1) setTimeout(release, 20); },
      onSnapshot: (_, gap) => snapshots.push(gap),
      onError: e => errors.push(e),
    }, { retryMs: 10 });
    assert.equal(await done, 'succeeded');
    assert.equal(errors.length, 1, 'one drop');
    assert.deepEqual(snapshots, [false, false]);
    const total = jobs.get(job.id).lastSeq;
    assert.deepEqual(events.map(e => e.seq), Array.from({ length: total }, (_, i) => i + 1));

    // A stale document write surfaces the current revision.
    const { document } = await workflowApi.createDocument('draft', { a: 1 });
    await workflowApi.updateDocument(document.id, 1, { a: 2 });
    await assert.rejects(workflowApi.updateDocument(document.id, 1, { a: 3 }),
      (e: unknown) => e instanceof ApiError && e.status === 409 && e.currentRevision === 2);
    await assert.rejects(followJob('missing', { onEvent: () => {} }),
      (e: unknown) => e instanceof ApiError && e.status === 404);
  } finally {
    setAuthToken(null);
    globalThis.fetch = realFetch;
    await http.close();
  }
});

test('followJob on a retried job ends at the current attempt, not the first failure', async () => {
  const http = await startWorkflowTestServer();
  http.jobs.register({
    kind: 'flaky', input: z.object({}),
    run: async ctx => { if (ctx.attempt === 1) throw new Error('first try fails'); return 'ok'; },
  });
  const realFetch = globalThis.fetch;
  globalThis.fetch = ((url: string, init?: RequestInit) => realFetch(http.origin + url, init)) as typeof fetch;
  try {
    setAuthToken('t');
    const { job } = await workflowApi.submit('flaky', 'k', {});
    await http.jobs.settled();
    await workflowApi.retry(job.id);
    await http.jobs.settled();
    for (const mode of ['stream', 'poll'] as const) {
      const seen: string[] = [];
      const status = await followJob(job.id, {
        onEvent: e => { if (e.type === 'status') seen.push((e.data as { status: string }).status); },
      }, { mode });
      assert.equal(status, 'succeeded');
      assert.deepEqual(seen, ['pending', 'running', 'failed', 'pending', 'running', 'succeeded']);
    }
  } finally {
    setAuthToken(null);
    globalThis.fetch = realFetch;
    await http.close();
  }
});

test('revisionedRequest carries the stale revision and the unsupported-version reason', async () => {
  const realFetch = globalThis.fetch;
  const replies: Array<[number, unknown]> = [
    [409, { error: 'Stale revision', currentRevision: 4 }],
    [409, { error: 'Saved as version 3', reason: 'unsupported-version', schemaVersion: 3, supportedVersion: 2 }],
    [200, { ok: true }],
  ];
  const seen: Array<{ url: string; init?: RequestInit }> = [];
  globalThis.fetch = (async (url: string, init?: RequestInit) => {
    seen.push({ url, init });
    const [status, body] = replies.shift()!;
    return new Response(JSON.stringify(body), { status });
  }) as typeof fetch;
  try {
    // The bearer no longer travels per call — the request interceptor injects
    // it from the session accessor, so the test sets the session.
    setAuthToken('tok');
    const stale = await revisionedRequest('/api/presets/x', 'PUT', { expectedRevision: 3 }).catch(e => e);
    assert.ok(stale instanceof ApiError);
    assert.equal(stale.status, 409);
    assert.equal(stale.currentRevision, 4);
    const newer = await revisionedRequest('/api/presets/y').catch(e => e);
    assert.equal(newer.reason, 'unsupported-version');
    assert.equal(newer.message, 'Saved as version 3');
    assert.deepEqual(await revisionedRequest('/api/presets/z'), { ok: true });
    assert.equal((seen[0].init?.headers as Record<string, string>).Authorization, 'Bearer tok');
    assert.equal(seen[0].init?.body, JSON.stringify({ expectedRevision: 3 }));
  } finally {
    setAuthToken(null);
    globalThis.fetch = realFetch;
  }
});
