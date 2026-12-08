import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { config } from '../../config.js';
import { runOnGpuLane, resetGpuLane } from './gpuLane.js';
import { startRePostProcess, getRePostProcessJob, findRePostProcessJobBySong } from './rePostProcess.js';

test('post-processing reports its changing place, excluding later jobs', async t => {
  const dir = fs.mkdtempSync(path.resolve('.tmp-pp-queue-'));
  const previous = config.data.dir;
  config.data.dir = dir;
  fs.mkdirSync(path.join(dir, 'audio'));
  fs.writeFileSync(path.join(dir, 'audio', 'input.wav'), 'test');
  let releaseFirst!: () => void;
  let releaseSecond!: () => void;
  const first = runOnGpuLane(() => new Promise<void>(r => { releaseFirst = r; }));
  await new Promise<void>(r => setImmediate(r));
  config.data.dir = dir;
  const second = runOnGpuLane(() => new Promise<void>(r => { releaseSecond = r; }));
  const job = startRePostProcess({ id: 'queue-test', audio_url: '/audio/input.wav' }, { spectralLifterEnabled: true });
  const later = runOnGpuLane(async () => {}).catch(() => {});
  t.after(async () => {
    resetGpuLane();
    releaseFirst?.(); releaseSecond?.();
    await Promise.allSettled([first, second, later]);
    config.data.dir = previous;
    fs.rmSync(dir, { recursive: true, force: true });
  });
  assert.equal(getRePostProcessJob(job.id)?.stage, 'Queued (2 ahead)');
  releaseFirst();
  await first;
  await new Promise<void>(r => setImmediate(r));
  assert.equal(findRePostProcessJobBySong('queue-test')?.stage, 'Queued (1 ahead)');
});

test('an idle lane starts without claiming another job is ahead', async t => {
  const dir = fs.mkdtempSync(path.resolve('.tmp-pp-queue-'));
  const previous = config.data.dir;
  config.data.dir = dir;
  fs.mkdirSync(path.join(dir, 'audio'));
  fs.writeFileSync(path.join(dir, 'audio', 'input.wav'), 'test');
  t.after(() => { config.data.dir = previous; fs.rmSync(dir, { recursive: true, force: true }); });
  const job = startRePostProcess({ id: 'idle-test', audio_url: '/audio/input.wav' }, { spectralLifterEnabled: true });
  assert.equal(getRePostProcessJob(job.id)?.stage, 'Queued');
  resetGpuLane();
  await new Promise<void>(r => setImmediate(r));
  assert.equal(getRePostProcessJob(job.id)?.stage, 'Failed');
});
