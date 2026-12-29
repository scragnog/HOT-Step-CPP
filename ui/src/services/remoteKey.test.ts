// remoteKey.test.ts - the remote key is stored, mirrored into a cookie, and sent as X-HotStep-Key on
// same-origin requests only.
//   (cd server && node --import tsx --test ../ui/src/services/remoteKey.test.ts)

import { test } from 'node:test';
import assert from 'node:assert/strict';

const store = new Map<string, string>();
(globalThis as any).localStorage = {
  getItem: (k: string) => store.get(k) ?? null,
  setItem: (k: string, v: string) => { store.set(k, v); },
  removeItem: (k: string) => { store.delete(k); },
};
const cookieWrites: string[] = [];
(globalThis as any).document = { set cookie(v: string) { cookieWrites.push(v); } };
(globalThis as any).location = { origin: 'http://192.168.1.5:3000' };
const seen: { url: string; key: string | null }[] = [];
(globalThis as any).fetch = async (input: any, init?: RequestInit) => {
  const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
  seen.push({ url, key: new Headers(init?.headers).get('x-hotstep-key') });
  return new Response('{}');
};

const remoteKey = await import('./remoteKey.js');

test('no key set: requests go out untouched', async () => {
  remoteKey.installRemoteKey();
  await fetch('/api/songs');
  console.log('no key ->', JSON.stringify(seen.at(-1)));
  assert.equal(seen.at(-1)!.key, null);
});

test('a stored key is read at install and sent on same-origin requests only', async () => {
  store.set('hotstep.remoteKey', ' sekret ');
  seen.length = 0;
  (globalThis as any).__hotstepRemoteKeyFetch = false;   // a fresh page load wraps fetch again
  const stub = (globalThis as any).fetch;
  remoteKey.installRemoteKey();
  assert.equal(remoteKey.getRemoteKey(), 'sekret');
  await fetch('/api/songs');
  await fetch('http://192.168.1.5:3000/api/health');
  await fetch(new URL('http://192.168.1.5:3000/api/x'));
  await fetch('https://huggingface.co/some/model');
  await fetch('//evil.example/api');
  await fetch('http://192.168.1.5:3001/api/other-port');
  console.log('requests ->', JSON.stringify(seen));
  assert.deepEqual(seen.map((s) => s.key), ['sekret', 'sekret', 'sekret', null, null, null]);
  assert.notEqual(stub, (globalThis as any).fetch);
});

test('installing twice does not wrap fetch twice', async () => {
  seen.length = 0;
  remoteKey.installRemoteKey();
  remoteKey.installRemoteKey();
  const before = (globalThis as any).fetch;
  remoteKey.installRemoteKey();
  assert.equal((globalThis as any).fetch, before, 'a second install must not wrap again');
  await fetch('/api/x', { headers: { Authorization: 'Bearer t' } });
  console.log('after double install:', seen.length, 'call(s) reached the network, key', seen[0].key);
  assert.equal(seen.length, 1);
  assert.equal(seen[0].key, 'sekret');
});

test('setRemoteKey stores, mirrors a SameSite=Strict cookie, and blank clears both', async () => {
  cookieWrites.length = 0;
  remoteKey.setRemoteKey('k 1/+');
  assert.equal(store.get('hotstep.remoteKey'), 'k 1/+');
  console.log('cookie ->', cookieWrites.at(-1));
  assert.match(cookieWrites.at(-1)!, /^hotstep_key=k%201%2F%2B; Path=\/; SameSite=Strict; Max-Age=31536000$/);
  seen.length = 0;
  await fetch('/api/y');
  assert.equal(seen[0].key, 'k 1/+');

  remoteKey.setRemoteKey('   ');
  assert.equal(store.has('hotstep.remoteKey'), false);
  assert.match(cookieWrites.at(-1)!, /^hotstep_key=; .*Max-Age=0$/);
  seen.length = 0;
  await fetch('/api/y');
  assert.equal(seen[0].key, null);
});

test('a key Headers cannot carry still lets the request through (cookie carries it)', async () => {
  remoteKey.setRemoteKey('klé☃');
  seen.length = 0;
  const res = await fetch('/api/z');
  console.log('non-latin1 key -> status', res.status, 'header', seen[0].key);
  assert.equal(seen.length, 1);
  assert.equal(seen[0].key, null);
  remoteKey.setRemoteKey('');
});
