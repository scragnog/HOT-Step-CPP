// What this guards: the default network posture. Default bind is 127.0.0.1; a browser origin that is
// not loopback is refused (403, and no CORS headers on the preflight); a caller that is not local
// needs HOTSTEP_REMOTE_KEY (or a worker token); the DAW facade keeps its own key rule; index.ts
// actually mounts the policy instead of the old open cors().
// Run: npx tsx --test src/services/netPolicy.test.ts
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import { fileURLToPath } from 'node:url';
import express from 'express';
import cors from 'cors';

process.env.DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), 'net-policy-'));
delete process.env.SERVER_HOST;
const { config } = await import('../config.js');
const { corsOptions, netGate, originAllowed, parseExtraOrigins, exposureWarning, isLoopbackHost, hostAllowed, parseAllowedHosts, cookieValue } = await import('./netPolicy.js');

let key = '';
let workerToken = '';
let extra: string[] = [];
let bind = '127.0.0.1';
let hosts: string[] = [];
const app = express();
app.use(cors(corsOptions(() => extra)));
app.use(netGate({ remoteKey: () => key, workerToken: () => workerToken, extraOrigins: () => extra, bindHost: () => bind, allowedHosts: () => hosts }));
app.all('/api/ping', (_req, res) => { res.json({ ok: true }); });
app.all('/api/v1/daw/ping', (_req, res) => { res.json({ ok: true, daw: true }); });
// Stand-ins for what index.ts serves outside /api: the UI shell (static files + SPA fallback) and the data mounts.
app.all(['/', '/assets/app.js', '/some/spa/route'], (_req, res) => { res.json({ shell: true }); });
app.all(['/audio/a.flac', '/listening/x', '/references/r.wav'], (_req, res) => { res.json({ data: true }); });
const server = http.createServer(app);
await new Promise<void>((r) => server.listen(0, '127.0.0.1', r));
const port = (server.address() as AddressInfo).port;
test.after(() => { server.close(); });

interface Res { status: number; headers: http.IncomingHttpHeaders; body: any }
function call(method: string, p: string, headers: Record<string, string> = {}): Promise<Res> {
  return new Promise((resolve, reject) => {
    const req = http.request({ host: '127.0.0.1', port, method, path: p, headers }, (res) => {
      let data = '';
      res.on('data', (c) => { data += c; });
      res.on('end', () => { let body: any = data; try { body = JSON.parse(data); } catch { /* keep text */ } resolve({ status: res.statusCode ?? 0, headers: res.headers, body }); });
    });
    req.on('error', reject);
    req.end();
  });
}
const REMOTE = { 'X-Forwarded-For': '192.168.1.50' };
const reset = () => { key = ''; workerToken = ''; extra = []; bind = '127.0.0.1'; hosts = []; };

test('default bind host is loopback', () => {
  console.log('config.server.host =', config.server.host);
  assert.equal(config.server.host, '127.0.0.1');
});

test('origin policy: loopback and no-origin allowed, foreign, null and junk refused', () => {
  const r = {
    localhost: originAllowed('http://localhost:3000'), v4: originAllowed('http://127.0.0.1:5173'),
    v6: originAllowed('http://[::1]:3000'), none: originAllowed(undefined),
    evil: originAllowed('https://evil.example'), lan: originAllowed('http://192.168.1.5:3000'),
    nullOrigin: originAllowed('null'), junk: originAllowed('not a url'), file: originAllowed('file:///x'),
    listed: originAllowed('http://192.168.1.5:3000', ['http://192.168.1.5:3000']),
    lookalike: originAllowed('http://localhost.evil.example'),
  };
  console.log('origins:', JSON.stringify(r));
  assert.deepEqual(r, {
    localhost: true, v4: true, v6: true, none: true, evil: false, lan: false, nullOrigin: false,
    junk: false, file: false, listed: true, lookalike: false,
  });
  assert.deepEqual(parseExtraOrigins(' HTTP://A.example:3000/ , ,http://b.example'), ['http://a.example:3000', 'http://b.example']);
});

test('non-loopback origin is refused by default (403), loopback origin passes with CORS header', async () => {
  reset();
  const evil = await call('GET', '/api/ping', { Origin: 'https://evil.example' });
  const lan = await call('GET', '/api/ping', { Origin: 'http://192.168.1.5:3000' });
  const ok = await call('GET', '/api/ping', { Origin: 'http://localhost:3000' });
  const none = await call('GET', '/api/ping');
  console.log('evil', evil.status, 'lan', lan.status, 'localhost', ok.status, ok.headers['access-control-allow-origin'], 'no-origin', none.status);
  assert.equal(evil.status, 403);
  assert.equal(lan.status, 403);
  assert.equal(evil.headers['access-control-allow-origin'], undefined);
  assert.equal(ok.status, 200);
  assert.equal(ok.headers['access-control-allow-origin'], 'http://localhost:3000');
  assert.equal(none.status, 200);
});

test('preflight from a foreign origin gets no CORS grant; from loopback it does', async () => {
  reset();
  const h = (o: string) => ({ Origin: o, 'Access-Control-Request-Method': 'POST' });
  const bad = await call('OPTIONS', '/api/ping', h('https://evil.example'));
  const good = await call('OPTIONS', '/api/ping', h('http://127.0.0.1:3000'));
  console.log('preflight evil', bad.status, bad.headers['access-control-allow-origin'], 'loopback', good.status, good.headers['access-control-allow-origin']);
  assert.equal(bad.headers['access-control-allow-origin'], undefined);
  assert.equal(good.headers['access-control-allow-origin'], 'http://127.0.0.1:3000');
});

test('an origin in HOTSTEP_CORS_ORIGINS is admitted; a valid key admits a foreign origin', async () => {
  reset();
  extra = ['http://192.168.1.5:3000'];
  const listed = await call('GET', '/api/ping', { Origin: 'http://192.168.1.5:3000' });
  extra = []; key = 'k1';
  const withKey = await call('GET', '/api/ping', { Origin: 'https://evil.example', 'X-HotStep-Key': 'k1' });
  const badKey = await call('GET', '/api/ping', { Origin: 'https://evil.example', 'X-HotStep-Key': 'nope' });
  console.log('listed', listed.status, 'foreign+key', withKey.status, 'foreign+badkey', badKey.status);
  assert.equal(listed.status, 200);
  assert.equal(withKey.status, 200);
  assert.equal(badKey.status, 403);
});

test('remote caller: refused with no key configured, needs the key when one is, worker token also passes', async () => {
  reset();
  const noKey = await call('GET', '/api/ping', REMOTE);
  key = 'k1';
  const missing = await call('GET', '/api/ping', REMOTE);
  const wrong = await call('GET', '/api/ping', { ...REMOTE, 'X-HotStep-Key': 'k2' });
  const right = await call('GET', '/api/ping', { ...REMOTE, 'X-HotStep-Key': 'k1' });
  const local = await call('GET', '/api/ping');
  workerToken = 'wt'; key = '';
  const worker = await call('GET', '/api/ping', { ...REMOTE, 'x-hotstep-worker-token': 'wt' });
  const workerBad = await call('GET', '/api/ping', { ...REMOTE, 'x-hotstep-worker-token': 'xx' });
  console.log('no-key', noKey.status, 'missing', missing.status, 'wrong', wrong.status, 'right', right.status, 'local', local.status, 'worker', worker.status, 'workerBad', workerBad.status);
  assert.equal(noKey.status, 401);
  assert.match(noKey.body.error, /local-only/);
  assert.equal(missing.status, 401);
  assert.equal(wrong.status, 401);
  assert.equal(right.status, 200);
  assert.equal(local.status, 200);
  assert.equal(worker.status, 200);
  assert.equal(workerBad.status, 401);
});

test('refusals carry a machine-readable code and a message that names the setting', async () => {
  reset();
  const origin = await call('GET', '/api/ping', { Origin: 'https://evil.example' });
  const noKey = await call('GET', '/api/ping', REMOTE);
  key = 'k1';
  const keyed = await call('GET', '/api/ping', REMOTE);
  console.log('codes', origin.body.code, noKey.body.code, keyed.body.code);
  assert.equal(origin.body.code, 'origin_not_allowed');
  assert.equal(noKey.body.code, 'remote_key_required');
  assert.equal(keyed.body.code, 'remote_key_required');
  assert.match(noKey.body.error, /HOTSTEP_REMOTE_KEY/);
  // The words must match the real screen: on a phone the top-bar Settings button opens the generation
  // drawer, and the page that holds the key is under Menu > Settings.
  console.log('keyed msg:', keyed.body.error);
  console.log('no-key msg:', noKey.body.error);
  assert.match(keyed.body.error, /Menu > Settings > Remote key/);
  assert.match(noKey.body.error, /Menu > Settings > Remote key/);
});

test('the key may arrive as the hotstep_key cookie (audio, images and EventSource cannot send a header)', async () => {
  reset(); key = 'k 1/+';
  const enc = encodeURIComponent(key);
  const ok = await call('GET', '/api/ping', { ...REMOTE, Cookie: `a=b; hotstep_key=${enc}; c=d` });
  const wrong = await call('GET', '/api/ping', { ...REMOTE, Cookie: 'hotstep_key=nope' });
  const none = await call('GET', '/api/ping', { ...REMOTE, Cookie: 'other=1' });
  const mangled = await call('GET', '/api/ping', { ...REMOTE, Cookie: 'hotstep_key=%E0%A4%A' });
  console.log('cookie ok', ok.status, 'wrong', wrong.status, 'none', none.status, 'mangled', mangled.status, 'parse', cookieValue('x=1; hotstep_key=a%20b', 'hotstep_key'));
  assert.equal(ok.status, 200);
  assert.equal(wrong.status, 401);
  assert.equal(none.status, 401);
  assert.equal(mangled.status, 401);
  assert.equal(cookieValue('x=1; hotstep_key=a%20b', 'hotstep_key'), 'a b');
  assert.equal(cookieValue(undefined, 'hotstep_key'), undefined);
});

test('hostAllowed: loopback names pass, rebound and junk hosts do not, allowlist extends', () => {
  const r = {
    none: hostAllowed(undefined), localhost: hostAllowed('localhost:3001'), v4: hostAllowed('127.0.0.1:3001'),
    v6: hostAllowed('[::1]:3001'), bare: hostAllowed('localhost'),
    evil: hostAllowed('evil.example:3001'), lan: hostAllowed('192.168.1.5:3001'), lookalike: hostAllowed('localhost.evil.example'),
    junk: hostAllowed('a b'), listed: hostAllowed('mypc:3001', ['mypc']), unlisted: hostAllowed('mypc:3001'),
  };
  console.log('hosts:', JSON.stringify(r));
  assert.deepEqual(r, {
    none: true, localhost: true, v4: true, v6: true, bare: true, evil: false, lan: false, lookalike: false,
    junk: false, listed: true, unlisted: false,
  });
  assert.deepEqual(parseAllowedHosts(' MyPC , ,box.lan'), ['mypc', 'box.lan']);
});

test('DNS rebinding: a loopback bind refuses a non-loopback Host even from a loopback socket', async () => {
  reset();
  const evil = await call('GET', '/api/ping', { Host: 'evil.example:3001' });
  const evilSame = await call('GET', '/api/ping', { Host: 'evil.example:3001', Origin: 'http://evil.example:3001' });
  const lh = await call('GET', '/api/ping', { Host: 'localhost:3001' });
  const v6 = await call('GET', '/api/ping', { Host: '[::1]:3001' });
  hosts = ['mypc'];
  const listed = await call('GET', '/api/ping', { Host: 'mypc:3001' });
  hosts = []; key = 'k1';
  const keyed = await call('GET', '/api/ping', { Host: 'evil.example:3001', 'X-HotStep-Key': 'k1' });
  reset(); bind = '0.0.0.0';
  const wide = await call('GET', '/api/ping', { Host: 'mypc.lan:3001' });
  console.log('evil', evil.status, evil.body.code, 'evil+same-origin', evilSame.status, 'localhost', lh.status, '[::1]', v6.status, 'listed', listed.status, 'keyed', keyed.status, 'wide-bind', wide.status);
  assert.equal(evil.status, 403);
  assert.equal(evil.body.code, 'host_not_allowed');
  assert.equal(evilSame.status, 403);
  assert.equal(lh.status, 200);
  assert.equal(v6.status, 200);
  assert.equal(listed.status, 200);
  assert.equal(keyed.status, 200);
  assert.equal(wide.status, 200);   // the Host check is only for a loopback bind
});

test('DAW facade path is left to its own key rule', async () => {
  reset();
  const r = await call('GET', '/api/v1/daw/ping', REMOTE);
  console.log('daw remote', r.status);
  assert.equal(r.status, 200);
});

test('the UI shell loads for a remote caller (so Settings > Remote key is reachable); data stays behind the key', async () => {
  reset();
  key = 'k-ui';
  bind = '0.0.0.0';
  const shell = [await call('GET', '/', REMOTE), await call('GET', '/assets/app.js', REMOTE), await call('GET', '/some/spa/route', REMOTE), await call('HEAD', '/', REMOTE)];
  console.log('remote shell GET / /assets /spa, HEAD / ->', shell.map((r) => r.status).join(' '));
  assert.deepEqual(shell.map((r) => r.status), [200, 200, 200, 200]);
  const data = [await call('GET', '/api/ping', REMOTE), await call('GET', '/audio/a.flac', REMOTE), await call('GET', '/listening/x', REMOTE),
    await call('GET', '/references/r.wav', REMOTE), await call('POST', '/', REMOTE), await call('GET', '/API/ping?x=1', REMOTE)];
  console.log('remote /api /audio /listening /references, POST /, /API/ping?x=1 ->', data.map((r) => r.status).join(' '));
  assert.deepEqual(data.map((r) => r.status), [401, 401, 401, 401, 401, 401]);
  assert.equal(data[0].body.code, 'remote_key_required');
  // with a key configured nothing changes for a keyed caller, and with none configured the shell still loads
  assert.equal((await call('GET', '/audio/a.flac', { ...REMOTE, 'X-HotStep-Key': 'k-ui' })).status, 200);
  key = '';
  assert.equal((await call('GET', '/', REMOTE)).status, 200);
  assert.equal((await call('GET', '/api/ping', REMOTE)).status, 401);
});

test('a remote page on its own address is same-origin: its Origin matches Host and is not refused as foreign', async () => {
  reset();
  key = 'k-so';
  bind = '0.0.0.0';
  const own = { ...REMOTE, Host: '192.168.1.5:3001', Origin: 'http://192.168.1.5:3001' };   // module scripts and every POST send Origin
  const shell = await call('GET', '/assets/app.js', own);
  const api = await call('POST', '/api/ping', own);
  console.log('same-origin remote: shell', shell.status, '| api no key', api.status, api.body?.code);
  assert.equal(shell.status, 200);
  assert.equal(api.status, 401);
  assert.equal(api.body.code, 'remote_key_required');
  assert.equal((await call('POST', '/api/ping', { ...own, 'X-HotStep-Key': 'k-so' })).status, 200);
  // still refused: another site's Origin, and a LOCAL socket whose Origin merely echoes a rebound Host
  const cross = await call('GET', '/assets/app.js', { ...REMOTE, Host: '192.168.1.5:3001', Origin: 'http://evil.example' });
  const rebound = await call('GET', '/assets/app.js', { Host: 'evil.example', Origin: 'http://evil.example' });
  console.log('cross-site remote', cross.status, cross.body?.code, '| rebound local socket', rebound.status, rebound.body?.code);
  assert.equal(cross.status, 403);
  assert.equal(cross.body.code, 'origin_not_allowed');
  assert.equal(rebound.status, 403);
  assert.equal(rebound.body.code, 'origin_not_allowed');
});

test('exposure warning: silent on loopback, loud on a non-loopback bind without a key', () => {
  assert.equal(exposureWarning('127.0.0.1', false), null);
  assert.equal(exposureWarning('localhost', false), null);
  assert.match(exposureWarning('0.0.0.0', false) ?? '', /refused \(401\)/);
  assert.match(exposureWarning('0.0.0.0', true) ?? '', /X-HotStep-Key/);
  assert.equal(isLoopbackHost('::1'), true);
  assert.equal(isLoopbackHost('0.0.0.0'), false);
});

test('index.ts mounts the policy and no longer the open cors()', () => {
  const src = fs.readFileSync(path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'index.ts'), 'utf8');
  assert.match(src, /applySecurityGates\(app,/);
  assert.match(src, /app\.use\(netGate\(\)\)/);
  assert.doesNotMatch(src, /app\.use\(cors\(\)\)/);
});
