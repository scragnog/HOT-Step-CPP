// GET /scan scans each module in its own vst-host, so one crashing module fails
// alone (#429), and objc noise stays out of every log and the error text.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire, syncBuiltinESMExports } from 'node:module';
import { promisify } from 'node:util';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const noise = 'objc[1]: Class X is implemented in both /a and /b. One of the two will be used.';
const plugin = (p: string) => JSON.stringify([{ name: p, vendor: 'V', uid: p, path: p, subcategories: '' }]);
const fail = (msg: string, extra: object) => Object.assign(new Error(msg), extra);

test('one crashing module fails alone; objc noise never reaches logs or errors', async () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), 'hs-vst-scan-'));
  for (const d of ['install', 'data']) fs.mkdirSync(path.join(base, d), { recursive: true });
  process.env.HOT_STEP_ROOT = path.join(base, 'install');
  process.env.HOT_STEP_DATA_ROOT = path.join(base, 'data');
  process.env.HOT_STEP_PROFILE_DIR = path.join(base, 'profile');

  const cp = createRequire(import.meta.url)('node:child_process');
  const original = cp.execFile;
  let listFails = false;
  const seen: any[] = [];
  const stub: any = () => { throw new Error('callback form unused'); };
  stub[promisify.custom] = async (_exe: string, args: string[], opts: any) => {
    if (args[0]?.startsWith('--')) seen.push(opts); // skip unrelated git calls at import
    if (args[0] === '--list-modules') {
      if (listFails) throw fail(`Command failed: vst-host --list-modules\n${noise}\nreal reason`, { code: 1 });
      return { stdout: JSON.stringify(['a.vst3', 'crash.vst3', 'teardown.vst3', 'hang.vst3', 'bad.vst3']), stderr: '' };
    }
    const p = args[2];
    if (p === 'a.vst3') return { stdout: plugin(p), stderr: `${noise}\n`.repeat(50_000) };
    if (p === 'crash.vst3') throw fail('Command failed', { signal: 'SIGSEGV', stdout: '', stderr: `${noise}\n` });
    if (p === 'teardown.vst3') throw fail('Command failed', { signal: 'SIGSEGV', stdout: plugin(p), stderr: '' });
    if (p === 'hang.vst3') throw fail('Command failed', { killed: true, signal: 'SIGTERM', stdout: '', stderr: '' });
    throw fail('Command failed', { code: 1, stdout: '[]', stderr: `[lifecycle] start\nFailed to load bad.vst3: no bundleEntry\n` });
  };
  cp.execFile = stub;
  syncBuiltinESMExports();
  try {
    const { config } = await import('../config.js');
    Object.defineProperty(config.vst, 'exe', { get: () => process.execPath });
    const { default: router, cleanStderr } = await import('./vst.js');
    const scan = (router.stack.find((l: any) => l.route?.path === '/scan') as any).route.stack[0].handle;
    let reply: any;
    const res = { json(v: any) { reply = v; }, status() { return this; } };

    await scan({}, res);
    assert.deepEqual(reply.plugins.map((p: any) => p.path), ['a.vst3', 'teardown.vst3']);
    assert.deepEqual(reply.failed, [
      { path: 'crash.vst3', error: 'crashed (SIGSEGV)' },
      { path: 'hang.vst3', error: 'timed out after 60 s' },
      { path: 'bad.vst3', error: 'Failed to load bad.vst3: no bundleEntry' },
    ]);
    assert.ok(seen.every(o => o.maxBuffer >= 64 * 1024 * 1024), 'maxBuffer must hold a stderr flood (1 MB killed it)');
    assert.ok(seen.every(o => o.timeout > 0), 'a hung module must time out');
    assert.deepEqual(cleanStderr(`${noise}\r\nreal line\r\n\r\n`), ['real line']);

    listFails = true;
    await scan({}, res);
    assert.equal(reply.error, 'Command failed: vst-host --list-modules\nreal reason');
  } finally {
    cp.execFile = original;
    syncBuiltinESMExports();
  }
});
