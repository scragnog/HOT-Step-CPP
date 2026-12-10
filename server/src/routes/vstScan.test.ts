// GET /scan must survive a stderr flood and a slow scan, and keep objc noise out of every log.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire, syncBuiltinESMExports } from 'node:module';
import { promisify } from 'node:util';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

test('scan passes limits that fit a flood, and objc noise is filtered', async () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), 'hs-vst-scan-'));
  for (const d of ['install', 'data']) fs.mkdirSync(path.join(base, d), { recursive: true });
  process.env.HOT_STEP_ROOT = path.join(base, 'install');
  process.env.HOT_STEP_DATA_ROOT = path.join(base, 'data');
  process.env.HOT_STEP_PROFILE_DIR = path.join(base, 'profile');

  const noise = 'objc[1]: Class X is implemented in both /a and /b. One of the two will be used.';
  const cp = createRequire(import.meta.url)('node:child_process');
  const original = cp.execFile;
  let seen: any;
  const stub: any = () => { throw new Error('callback form unused'); };
  stub[promisify.custom] = async (_exe: string, _args: string[], opts: any) => {
    seen = opts;
    return { stdout: '[{"name":"P","vendor":"V","uid":"u","path":"p.vst3","subcategories":""}]', stderr: `${noise}\n`.repeat(50_000) + 'real line\n' };
  };
  cp.execFile = stub;
  syncBuiltinESMExports();
  try {
    const { config } = await import('../config.js');
    Object.defineProperty(config.vst, 'exe', { get: () => process.execPath });
    const { default: router, cleanStderr } = await import('./vst.js');
    const scan = (router.stack.find((l: any) => l.route?.path === '/scan') as any).route.stack[0].handle;
    let reply: any;
    await scan({}, { json(v: any) { reply = v; }, status() { return this; } });
    assert.equal(reply.plugins.length, 1);
    assert.ok(seen.maxBuffer >= 64 * 1024 * 1024, 'maxBuffer must hold a stderr flood (1 MB killed it)');
    assert.ok(seen.timeout >= 120_000, 'timeout must fit 100+ bundles (30 s killed it)');
    assert.deepEqual(cleanStderr(`${noise}\r\nreal line\r\n\r\n`), ['real line']);
  } finally {
    cp.execFile = original;
    syncBuiltinESMExports();
  }
});
