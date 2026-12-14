// What this guards: the download progress path cannot grow the heap without
// bound. A bulk Model Manager session on a fast link used to emit 'progress'
// on every network chunk (thousands a second) and the SSE route wrote the whole
// job list to every stream on each one, ignoring backpressure; a client that was
// not reading (a stalled tunnel) accumulated those frames in memory until node
// died with "JavaScript heap out of memory". Three guards: emission is
// coalesced, the stream respects write backpressure, and finished jobs leave
// the list.

import assert from 'node:assert/strict';
import { once } from 'node:events';
import http from 'node:http';
import net from 'node:net';
import { setTimeout as sleep } from 'node:timers/promises';
import test from 'node:test';
import express from 'express';
import { modelDownloadService } from '../services/modelDownloadService.js';
import router from './modelManager.js';

const svc = modelDownloadService as any;

function fakeJob(id: string, status: string, extra: Record<string, unknown> = {}) {
  return { jobId: id, fileId: id, filename: `${id}.gguf`, status, bytesDownloaded: 0, totalBytes: 100, speed: 0, ...extra };
}

test.afterEach(() => { svc.jobs.clear(); svc._progress(true); });

test('byte-count progress is coalesced to a few events a second; state changes go out at once', async () => {
  let events = 0;
  const count = () => { events++; };
  modelDownloadService.on('progress', count);
  try {
    for (let i = 0; i < 5000; i++) svc._progress();
    assert.equal(events, 0, 'a throttled update does not emit synchronously');
    await sleep(400);
    assert.equal(events, 1, '5000 chunk updates in one window collapse to one event');
    svc._progress(true);
    assert.equal(events, 2, 'a state change emits immediately');
    svc._progress();
    svc._progress(true);
    assert.equal(events, 3, 'an immediate emit cancels the pending throttled one');
    await sleep(400);
    assert.equal(events, 3);
  } finally {
    modelDownloadService.off('progress', count);
  }
});

test('finished jobs leave the list after the grace period and beyond the cap; paused and failed stay', () => {
  const now = Date.now();
  svc.jobs.set('old', fakeJob('old', 'completed', { finishedAt: now - 120_000 }));
  svc.jobs.set('fresh', fakeJob('fresh', 'completed', { finishedAt: now - 1_000 }));
  svc.jobs.set('gone', fakeJob('gone', 'cancelled', { finishedAt: now - 120_000 }));
  svc.jobs.set('paused', fakeJob('paused', 'paused'));
  svc.jobs.set('failed', fakeJob('failed', 'failed', { finishedAt: now - 120_000 }));
  svc.jobs.set('live', fakeJob('live', 'downloading'));
  for (let i = 0; i < 80; i++) svc.jobs.set(`c${i}`, fakeJob(`c${i}`, 'completed', { finishedAt: now - 10_000 + i }));
  const ids = modelDownloadService.getJobs().map(j => j.jobId);
  assert.ok(!ids.includes('old') && !ids.includes('gone'), 'expired finished jobs are pruned');
  assert.ok(ids.includes('fresh'), 'a just-finished job is still reported');
  assert.ok(ids.includes('paused') && ids.includes('failed') && ids.includes('live'), 'resumable and active jobs stay');
  const completed = ids.filter(id => id.startsWith('c') || id === 'fresh');
  assert.equal(completed.length, 50, 'finished jobs are capped');
  assert.ok(ids.includes('c79') && !ids.includes('c0'), 'the oldest go first');
});

test('the SSE stream never queues more than one frame behind a client that is not reading', async () => {
  // Enough finished jobs that one frame is several KB, like a bulk session.
  for (let i = 0; i < 40; i++) svc.jobs.set(`d${i}`, fakeJob(`d${i}`, 'completed', { finishedAt: Date.now() }));
  const responses: http.ServerResponse[] = [];
  const app = express();
  app.use((_req, res, next) => { responses.push(res); next(); });
  app.use('/api/model-manager', router);
  const server = app.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const port = (server.address() as net.AddressInfo).port;

  const stalled = net.connect(port, '127.0.0.1');
  await once(stalled, 'connect');
  stalled.write('GET /api/model-manager/downloads HTTP/1.1\r\nHost: x\r\nAccept: text/event-stream\r\n\r\n');
  stalled.pause();
  await sleep(100);
  const res = responses[0];
  assert.ok(res, 'the stream handler ran');
  const frameBytes = Buffer.byteLength(`data: ${JSON.stringify({ jobs: modelDownloadService.getJobs() })}\n\n`);

  // Push far more state changes than the socket can absorb.
  for (let i = 0; i < 2000; i++) svc._progress(true);
  await sleep(50);
  // Whatever the kernel socket buffer took is gone from the process; what remains
  // in node's write queue must be bounded by the high-water mark plus one frame,
  // not grow with the number of events.
  assert.ok(res.writableLength <= res.writableHighWaterMark + frameBytes,
    `buffered ${res.writableLength} bytes for ${frameBytes}-byte frames (hwm ${res.writableHighWaterMark})`);
  const before = res.writableLength;
  for (let i = 0; i < 2000; i++) svc._progress(true);
  await sleep(50);
  assert.equal(res.writableLength, before, 'further events add nothing while the socket is full');

  // A client that reads gets the latest state, and the comment keep-alive is not a data frame.
  const reader = net.connect(port, '127.0.0.1');
  await once(reader, 'connect');
  reader.write('GET /api/model-manager/downloads HTTP/1.1\r\nHost: x\r\nAccept: text/event-stream\r\n\r\n');
  let got = '';
  reader.on('data', (b) => { got += b.toString(); });
  await sleep(1300);
  assert.match(got, /data: \{"jobs":\[/);
  assert.match(got, /: keep-alive\n\n/, 'an unchanged state ticks as a comment, not a copy of the list');

  stalled.destroy(); reader.destroy();
  server.close();
  await once(server, 'close');
});
