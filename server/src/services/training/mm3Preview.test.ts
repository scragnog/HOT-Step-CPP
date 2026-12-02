import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { test, type TestContext } from 'node:test';
import { renderMm3Preview } from './mm3Preview.js';

function preview(t: TestContext, advancing: boolean) {
  const dir = fs.mkdtempSync(path.join(process.cwd(), '.test-mm3-preview-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  let polls = 0;
  let now = Date.now();
  const cancelled: string[] = [];
  t.mock.method(Date, 'now', () => now);
  t.mock.method(globalThis, 'fetch', async (url: string) => {
    const target = new URL(url);
    if (target.pathname.endsWith('/mm3/synth')) return Response.json({ job_id: 'preview-test' });
    if (target.pathname.endsWith('/mm3/job')) {
      polls += 1;
      now += 5 * 60_000;
      const status = advancing && polls === 5 ? 'done' : 'running';
      return Response.json({ status, stage: 'ar', window: 0, step: advancing ? polls : 1 });
    }
    if (target.searchParams.get('cancel')) {
      cancelled.push(target.searchParams.get('id')!);
      return Response.json({ ok: true });
    }
    if (target.searchParams.get('result')) return new Response(Buffer.alloc(2048));
    throw new Error(`Unexpected engine request ${url}`);
  });
  const result = renderMm3Preview({
    dir, spec: { kind: 'artist', caption: 'a test song', lyrics: '' },
    seconds: 50, seed: 1, adapterPath: '', step: 0, totalSteps: 0,
  });
  return { dir, result, cancelled };
}

test('a slow MM3 preview saves audio when its engine steps keep advancing', async t => {
  const { dir, result, cancelled } = preview(t, true);
  const take = await result;
  assert.equal(fs.statSync(path.join(dir, take.file)).size, 2048);
  assert.deepEqual(cancelled, []);
});

test('an MM3 preview with unchanged progress is cancelled and reports why', async t => {
  const { result, cancelled } = preview(t, false);
  await assert.rejects(result, /no engine progress for 15 min/);
  assert.deepEqual(cancelled, ['preview-test']);
});
