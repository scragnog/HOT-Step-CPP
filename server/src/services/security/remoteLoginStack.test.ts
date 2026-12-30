// Boots the real index.ts in a throwaway data folder, with the engine stubbed, and asks it things as
// a remote caller. Everything arrives over loopback, so "remote" is what the proxies say:
// X-Forwarded-For as Vite sends it, or a pod's Host.
import test, { type TestContext } from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import fs from 'node:fs';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import os from 'node:os';
import path from 'node:path';
import Database from 'better-sqlite3';

const LAN = { 'x-forwarded-for': '192.168.1.20' };
const POD_HOST = 'pod-3001.proxy.runpod.net';
const POD = { host: POD_HOST };
const ORIGIN = `https://${POD_HOST}`;
const LAN_ORIGIN = 'http://192.168.1.5:3000';
const KEY = 'a-setup-key-of-thirty-characters';
const WORKER = { 'x-hotstep-worker-token': 'worker-secret' };

type Reply = { status: number; headers: http.IncomingHttpHeaders; text: string; json: any };
type Ask = (method: string, url: string, headers?: Record<string, string>, body?: unknown) => Promise<Reply>;

/** http.request, because fetch cannot set Host. Resolves at the headers for an event stream. */
const asker = (port: number): Ask => (method, url, headers = {}, body) => new Promise((resolve, reject) => {
  const data = body === undefined ? undefined : JSON.stringify(body);
  const r = http.request({ host: '127.0.0.1', port, path: url, method, timeout: 10_000,
    headers: { host: `127.0.0.1:${port}`, ...(data ? { 'content-type': 'application/json' } : {}), ...headers } }, res => {
    let text = '';
    const done = () => {
      let json: any = null;
      try { json = JSON.parse(text); } catch { /* not JSON */ }
      resolve({ status: res.statusCode!, headers: res.headers, text, json });
    };
    if (res.headers['content-type']?.includes('event-stream')) { res.destroy(); done(); return; }
    res.setEncoding('utf8').on('data', c => { text += c; }).on('end', done).on('error', reject);
  });
  r.on('timeout', () => r.destroy(new Error(`${method} ${url} timed out`))).on('error', reject);
  r.end(data);
});

async function freePort(): Promise<number> {
  const s = http.createServer().listen(0, '127.0.0.1');
  await once(s, 'listening');
  const { port } = s.address() as AddressInfo;
  await new Promise(r => s.close(r));
  return port;
}

async function boot(root: string, env: Record<string, string> = {}) {
  const port = await freePort();
  const child = spawn(process.execPath, ['--import', 'tsx', '--input-type=module', '-e', `
    const { testHooks } = await import('./src/services/aceEngineProcess.ts');
    testHooks.listGpus = () => [];
    testHooks.spawn = () => { throw new Error('no engine in this test'); };
    await import('./src/index.ts');
  `], {
    stdio: ['ignore', 'pipe', 'pipe', 'ipc'],
    env: {
      ...process.env, HOT_STEP_ROOT: '', HOT_STEP_DEV: '', HOT_STEP_INSTALL_ROOT: root, HOT_STEP_PROFILE_DIR: root, HOT_STEP_DATA_ROOT: root,
      HOT_STEP_LAUNCHER_PROTOCOL: '1', DATA_DIR: '', TRAINING_DIR: '', SERVER_HOST: '127.0.0.1', SERVER_PORT: String(port),
      ACESTEPCPP_EXE: process.execPath, ACESTEPCPP_PORT: String(await freePort()), ALLOWED_HOSTS: '', HOTSTEP_DAW_KEY: '',
      CORS_ORIGINS: `${ORIGIN},${LAN_ORIGIN}`, WORKER_TOKEN: 'worker-secret', TRAINING_WORKERS: '', TRAINING_WORKER_TOKEN: '',
      HOTSTEP_REMOTE_LOGIN: '', HOTSTEP_SETUP_KEY: KEY, ...env,
    },
  });
  let output = '';
  child.stdout!.on('data', c => { output += c; });
  child.stderr!.on('data', c => { output += c; });
  const closed = once(child, 'close');
  await Promise.race([
    new Promise<void>(r => child.on('message', (m: any) => { if (m?.type === 'listening') r(); })),
    closed.then(() => { throw new Error(`The server did not start:\n${output}`); }),
  ]);
  /** Lines printed just after "listening" can still be on their way. */
  const logged = async (re: RegExp) => {
    for (let i = 0; i < 50 && !re.test(output); i++) await new Promise(r => setTimeout(r, 100));
    assert.match(output, re);
  };
  return { port, ask: asker(port), output: () => output, logged, stop: async () => { if (child.exitCode === null) child.kill(); await closed; } };
}

/** A data folder for one test. Hooks run in the order they were added, so one hook stops the server and then deletes it. */
function dataRoot(t: TestContext, server: () => { stop(): Promise<void> } | undefined): string {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'hs-stack-'));
  t.after(async () => {
    await server()?.stop();
    fs.rmSync(root, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
  });
  return root;
}
const cookieOf = (r: Reply) => String(r.headers['set-cookie']?.[0]).split(';')[0];
const FULL_HEALTH = /"aceServer"/;

test('the real server: remote callers, logins, tokens, a restart', { timeout: 60_000 }, async t => {
  let s!: Awaited<ReturnType<typeof boot>>;
  const root = dataRoot(t, () => s);
  // Stands in for a training worker, and records what reaches it.
  const seen: Array<{ url: string; headers: http.IncomingHttpHeaders }> = [];
  const worker = http.createServer((req, res) => {
    seen.push({ url: req.url!, headers: req.headers });
    res.writeHead(200, { 'content-type': 'application/json', 'set-cookie': 'planted=1', 'x-kept': 'yes' }).end('{"ok":true}');
  }).listen(0, '127.0.0.1');
  await once(worker, 'listening');
  t.after(() => new Promise(r => worker.close(r)));
  const env = { TRAINING_WORKERS: `Den=http://127.0.0.1:${(worker.address() as AddressInfo).port}`, TRAINING_WORKER_TOKEN: 'den-token' };
  s = await boot(root, env);
  fs.writeFileSync(path.join(root, 'library', 'audio', 'x.wav'), 'RIFFdata');
  fs.writeFileSync(path.join(root, 'library', 'references', 'r.wav'), 'RIFFdata');

  const ROUTES: Array<[string, string]> = [
    ['GET', '/api/songs'], ['GET', '/API/songs'], ['POST', '/api/songs'], ['GET', '/api/auth/auto'], ['GET', '/audio/x.wav'],
    ['GET', '/references/r.wav'], ['GET', '/listening/study/index.html'], ['GET', '/api/logs'], ['GET', '/api/health/presence'],
    ['GET', '/api/training/datasets'], ['GET', '/api/training/worker/status'], ['GET', '/api/workers'], ['GET', '/api/settings/env'],
    ['GET', '/api/maintenance/status'], ['GET', '/api/remote-access'], ['POST', '/api/remote-access/code'], ['POST', '/api/remote-access/tokens'],
    ['POST', '/anything'],
    // Last: were it let through, it would take this test's process tree with it.
    ['POST', '/api/shutdown'],
  ];
  const refusedEverywhere = async (who: Record<string, string>, label: string) => {
    for (const [method, url] of ROUTES) {
      const r = await s.ask(method, url, who, method === 'POST' ? {} : undefined);
      assert.equal(r.status, 401, `${label}: ${method} ${url} -> ${r.status} ${r.text.slice(0, 200)}`);
      assert.equal(r.json.code, 'login_required');
    }
    const health = await s.ask('GET', '/api/health', who);
    assert.equal(health.text, '{"status":"ok"}', label);
    assert.deepEqual((await s.ask('GET', '/api/remote-access/session', who)).json, { enabled: true, loginNeeded: true });
  };

  await t.test('with no login a remote caller is refused everywhere', async () => {
    await refusedEverywhere(LAN, 'a LAN browser through Vite');
    await refusedEverywhere({ ...POD, origin: ORIGIN }, 'a pod Host on loopback');
    await refusedEverywhere({ 'x-forwarded-for': '127.0.0.1, 192.168.1.20' }, 'a spoofed X-Forwarded-For');
    await refusedEverywhere({ ...LAN, cookie: 'hotstep_session=guess', 'x-hotstep-token': 'guess', 'x-hotstep-worker-token': 'guess' }, 'wrong secrets');
    // A stranger's large body is refused, not buffered; the login route stops at 4 KB.
    assert.equal((await s.ask('POST', '/api/remote-access/login', LAN, { secret: 'x'.repeat(5000) })).status, 413);
    const daw = await s.ask('GET', '/api/v1/daw/status', POD);
    assert.equal(daw.status, 401, 'the DAW rule sees the Host too');
    assert.match(daw.text, /HOTSTEP_DAW_KEY/);
  });

  await t.test('this PC works as before, with no login', async () => {
    assert.match((await s.ask('GET', '/api/health')).text, FULL_HEALTH);
    const { token } = (await s.ask('GET', '/api/auth/auto')).json;
    const auth = { authorization: `Bearer ${token}` };
    assert.equal((await s.ask('GET', '/api/auth/me', auth)).status, 200);
    assert.equal((await s.ask('PATCH', '/api/auth/username', auth, { username: 'Someone' })).status, 200, 'a write with no Origin (MCP, scripts)');
    const vite = { 'x-forwarded-for': '::1', 'x-forwarded-host': 'localhost:3000', origin: 'http://localhost:3000' };
    assert.equal((await s.ask('GET', '/api/songs', { ...vite, ...auth })).status, 200);
    assert.equal((await s.ask('GET', '/audio/x.wav', vite)).text, 'RIFFdata');
    assert.equal((await s.ask('GET', '/api/training/datasets')).status, 200);
    assert.notEqual((await s.ask('GET', '/api/v1/daw/status')).status, 401);
    assert.deepEqual((await s.ask('GET', '/api/remote-access/session')).json, { enabled: true, loginNeeded: false });
  });

  let cookie = '';
  await t.test('code, approval, cookie', async () => {
    const lan = { ...LAN, origin: LAN_ORIGIN };
    const { code } = (await s.ask('POST', '/api/remote-access/code')).json;
    assert.match(code, /^\d{8}$/);
    const asked = await s.ask('POST', '/api/remote-access/login', lan, { secret: code, name: 'My\u202e phone\n' });
    assert.equal(asked.status, 202);
    assert.equal(asked.headers['set-cookie'], undefined);
    assert.equal((await s.ask('POST', '/api/remote-access/login', lan, { secret: code })).json.code, 'code_expired');
    const poll = () => s.ask('POST', '/api/remote-access/login/poll', lan, asked.json);
    assert.equal((await poll()).status, 202);
    const { requests } = (await s.ask('GET', '/api/remote-access')).json;
    assert.deepEqual([requests.length, requests[0].name, requests[0].address], [1, 'My phone', '192.168.1.20']);
    assert.equal((await s.ask('POST', `/api/remote-access/requests/${requests[0].id}/allow`, LAN)).status, 401, 'a stranger cannot allow itself');
    assert.equal((await s.ask('POST', `/api/remote-access/requests/${requests[0].id}/allow`)).status, 200);
    const ok = await poll();
    assert.deepEqual([ok.status, ok.text], [200, '{"status":"ok"}']);
    assert.match(String(ok.headers['set-cookie']), /^hotstep_session=[\w-]{43}; Max-Age=2592000; Path=\/; Expires=[^;]+; HttpOnly; SameSite=Strict$/);
    cookie = cookieOf(ok);

    const me = { ...lan, cookie };
    assert.equal((await s.ask('GET', '/audio/x.wav', me)).text, 'RIFFdata');
    assert.equal((await s.ask('GET', '/references/r.wav', me)).text, 'RIFFdata');
    assert.match(String((await s.ask('GET', '/api/logs', me)).headers['content-type']), /event-stream/);
    assert.match((await s.ask('GET', '/api/health', me)).text, FULL_HEALTH);
    assert.equal((await s.ask('GET', '/api/training/datasets', me)).status, 200);
    const { devices } = (await s.ask('GET', '/api/remote-access', me)).json;
    assert.deepEqual(devices.map((d: any) => [d.name, d.kind, d.current]), [['My phone', 'browser', true]]);
  });

  await t.test('a cookie write needs an Origin, and a sibling site cannot use the cookie', async () => {
    const write = (h: Record<string, string>) => s.ask('POST', '/api/remote-access/code', { ...LAN, cookie, ...h });
    assert.equal((await write({ origin: LAN_ORIGIN })).status, 201);
    const bare = await write({});
    assert.deepEqual([bare.status, bare.json.code], [403, 'origin_required']);
    assert.equal((await write({ origin: 'https://other-3001.proxy.runpod.net' })).status, 403);
    assert.equal((await s.ask('GET', '/api/songs', { ...LAN, cookie, 'sec-fetch-site': 'same-site' })).status, 401);
  });

  await t.test('setup key over https: a Secure __Host- cookie, no approval', async () => {
    const pod = { ...POD, origin: ORIGIN };
    assert.equal((await s.ask('POST', '/api/remote-access/login', pod, { secret: `${KEY}x` })).json.code, 'wrong_key');
    const ok = await s.ask('POST', '/api/remote-access/login', pod, { secret: KEY, name: 'Pod browser' });
    assert.equal(ok.status, 200);
    assert.match(String(ok.headers['set-cookie']), /^__Host-hotstep_session=.*; Path=\/;.*HttpOnly; Secure; SameSite=Strict$/);
    const me = { ...pod, cookie: `hotstep_session=planted; ${cookieOf(ok)}` };
    assert.equal((await s.ask('POST', '/api/remote-access/code', me)).status, 201, 'a logged-in owner can let others in');
    assert.equal((await s.ask('POST', '/api/remote-access/logout', me)).status, 200);
    assert.equal((await s.ask('GET', '/api/songs', me)).status, 401);
  });

  await t.test('a tool token: header only, no Origin needed, revocable', async () => {
    const made = (await s.ask('POST', '/api/remote-access/tokens', {}, { name: 'MCP' })).json;
    assert.equal(made.device.expiresAt - made.device.createdAt, 90 * 86_400_000);
    const tool = { ...LAN, 'x-hotstep-token': made.token };
    assert.equal((await s.ask('GET', '/api/training/datasets', tool)).status, 200);
    assert.equal((await s.ask('POST', '/api/remote-access/code', tool)).status, 201);
    assert.equal((await s.ask('GET', '/api/training/datasets', { ...LAN, cookie: `hotstep_session=${made.token}` })).status, 401);
    assert.equal((await s.ask('GET', '/api/training/datasets', { ...LAN, authorization: `Bearer ${made.token}` })).status, 401);
    const list = await s.ask('GET', '/api/remote-access');
    assert.ok(list.text.includes('"MCP"') && !list.text.includes(made.token), 'shown once');
    assert.equal((await s.ask('DELETE', `/api/remote-access/devices/${made.device.id}`)).status, 200);
    assert.equal((await s.ask('GET', '/api/training/datasets', tool)).status, 401);
  });

  await t.test('the worker token opens training routes and the full health answer, nothing else', async () => {
    const who = { ...LAN, ...WORKER };
    assert.equal((await s.ask('GET', '/api/training/datasets', who)).status, 200);
    assert.match((await s.ask('GET', '/api/health', who)).text, FULL_HEALTH);
    for (const [method, url] of [['GET', '/api/songs'], ['GET', '/audio/x.wav'], ['GET', '/api/remote-access'],
      ['POST', '/api/remote-access/code'], ['POST', '/api/remote-access/tokens'], ['POST', '/api/shutdown']]) {
      assert.equal((await s.ask(method, url, who)).status, 403, `${method} ${url}`);
    }
    // Express takes the path as sent, so nothing matches: a 404, or the UI's page where ui/dist is built.
    const songs = (await s.ask('GET', '/api/songs')).text;
    assert.match(songs, /^\{/);
    assert.notEqual((await s.ask('GET', '/api/training/../songs', who)).text, songs);
  });

  await t.test('the worker proxy passes no login on, brings no cookie back and stays in the training routes', async () => {
    const r = await s.ask('GET', '/api/workers/Den/api/training/datasets?x=1',
      { ...LAN, cookie, authorization: 'Bearer local', 'x-hotstep-token': 'tool', 'x-other': 'kept' });
    assert.deepEqual([r.status, r.headers['x-kept'], r.headers['set-cookie']], [200, 'yes', undefined]);
    const got = seen.find(x => x.url === '/api/training/datasets?x=1')!;
    assert.deepEqual([got.headers.cookie, got.headers.authorization, got.headers['x-hotstep-token']], [undefined, undefined, undefined]);
    assert.deepEqual([got.headers['x-hotstep-worker-token'], got.headers['x-other']], ['den-token', 'kept']);
    for (const url of ['/training/../songs', '/training/%2e%2e/songs', '/training/x/../ops', '/songs', '//[']) {
      assert.equal((await s.ask('GET', `/api/workers/Den/api${url}`)).status, 403, url);
    }
    assert.ok(seen.every(x => x.url.startsWith('/api/training/')));
  });

  await t.test('settings: no save or backup turns the login off or brings one back', async () => {
    const save = (values: object) => s.ask('POST', '/api/settings/env', {}, { values });
    assert.deepEqual((await save({ HOTSTEP_REMOTE_LOGIN: 'off', HOTSTEP_SETUP_KEY: 'x' })).json.updated, []);
    assert.equal((await save({ GEMINI_MODEL: 'x\nHOTSTEP_REMOTE_LOGIN=off\ny' })).status, 500);
    const envFile = path.join(root, 'settings', '.env');
    assert.ok(!fs.existsSync(envFile) || !/^HOTSTEP_/m.test(fs.readFileSync(envFile, 'utf8')));

    const auth = { authorization: `Bearer ${(await s.ask('GET', '/api/auth/auto')).json.token}` };
    const extra = await s.ask('POST', '/api/remote-access/login', { ...POD, origin: ORIGIN }, { secret: KEY, name: 'Backup' });
    const app = {
      coResident: false, cacheLmCodes: false, speculativeDecoding: false, downloadFormat: 'wav', downloadMp3Bitrate: 192, downloadOpusBitrate: 128,
      downloadVersion: 'original', downloadIncludeLatent: false, triggerUseFilename: false, triggerPlacement: 'prepend', discoKickExtract: false,
      parallelWhisper: false, parallelQualityEval: false, parallelCoverArt: false, generationTimeoutMinutes: 10,
    };
    const backup = await s.ask('POST', '/api/settings/backup/export', auth, { app });
    assert.equal(backup.status, 200, backup.text);
    assert.ok(!/auth_sessions|token_hash/.test(backup.text));
    const { devices } = (await s.ask('GET', '/api/remote-access')).json;
    await s.ask('DELETE', `/api/remote-access/devices/${devices.find((d: any) => d.name === 'Backup').id}`);
    assert.equal((await s.ask('POST', '/api/settings/backup/import', auth, { confirmed: true, backup: backup.json })).status, 200);
    assert.equal((await s.ask('GET', '/api/songs', { ...POD, cookie: cookieOf(extra) })).status, 401);
  });

  await t.test('a restart keeps logins; only hashes are stored; expiry is read from the row', async () => {
    await s.stop();
    s = await boot(root, env);
    const me = { ...LAN, cookie };
    assert.equal((await s.ask('GET', '/api/training/datasets', me)).status, 200);
    const db = new Database(path.join(root, 'library', 'hotstep.db'));
    try {
      const rows = JSON.stringify(db.prepare('SELECT * FROM auth_sessions').all());
      assert.ok(!rows.includes(cookie.split('=')[1]));
      db.prepare('UPDATE auth_sessions SET expires_at = ?').run(Date.now() - 1);
    } finally { db.close(); }
    assert.equal((await s.ask('GET', '/api/training/datasets', me)).status, 401);
    assert.ok(!s.output().includes(KEY) && !s.output().includes(cookie.split('=')[1]), 'no secret in the log');
  });
});

test('no setup key, or a short one: a pod has no way in', { timeout: 60_000 }, async t => {
  let s!: Awaited<ReturnType<typeof boot>>;
  s = await boot(dataRoot(t, () => s), { HOTSTEP_SETUP_KEY: 'too-short' });
  const r = await s.ask('POST', '/api/remote-access/login', { ...POD, origin: ORIGIN }, { secret: 'too-short' });
  assert.deepEqual([r.status, r.json.code], [403, 'no_setup_key']);
  await s.logged(/HOTSTEP_SETUP_KEY is ignored/);
});

test('off: the rules from before, worker token included, and nothing can plant a login', { timeout: 60_000 }, async t => {
  let s!: Awaited<ReturnType<typeof boot>>;
  s = await boot(dataRoot(t, () => s), { HOTSTEP_REMOTE_LOGIN: 'off', SERVER_HOST: '0.0.0.0' });
  await s.logged(/WARNING: HOTSTEP_REMOTE_LOGIN=off/);
  assert.equal((await s.ask('GET', '/api/training/datasets', LAN)).status, 401, 'WORKER_TOKEN is set');
  assert.equal((await s.ask('GET', '/api/training/datasets', { ...LAN, ...WORKER })).status, 200);
  assert.match((await s.ask('GET', '/api/health', { ...LAN, ...WORKER })).text, FULL_HEALTH);
  assert.equal((await s.ask('GET', '/api/auth/auto', { ...LAN, ...WORKER })).status, 200, 'and it still opens everything');
  assert.deepEqual((await s.ask('GET', '/api/remote-access/session')).json, { enabled: false, loginNeeded: false });
  assert.deepEqual((await s.ask('GET', '/api/remote-access')).json, { enabled: false, code: null, requests: [], devices: [] });
  for (const url of ['code', 'tokens', 'login']) assert.equal((await s.ask('POST', `/api/remote-access/${url}`, {}, { secret: KEY })).status, 409);
});
