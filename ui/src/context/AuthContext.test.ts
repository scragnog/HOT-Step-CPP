import assert from 'node:assert/strict';
import test from 'node:test';
import { parseHTML } from 'linkedom';
import { act, createElement } from 'react';
import { createRoot } from 'react-dom/client';
import { AuthProvider } from './AuthContext';
import { authApi } from '@/services/api';
import { handleFailure, resetUnauthorizedCooldown, setAuthToken } from '@/services/axiosClient';

const pause = (ms: number) => new Promise(resolve => setTimeout(resolve, ms));

for (const scenario of ['startup', 'open'] as const) {
  test(`session check recovers after a temporary failure at ${scenario}`, async t => {
    const { window, document } = parseHTML('<html><body><div id="root"></div></body></html>');
    Object.assign(window, { location: new URL('http://localhost:3000/') });
    Object.assign(globalThis, { window, document, IS_REACT_ACT_ENVIRONMENT: true });
    const root = createRoot(document.getElementById('root')!);
    let requests = 0;
    let fail = scenario === 'startup';
    const fetchMock = t.mock.method(globalThis, 'fetch', async () => {
      requests++;
      return fail ? new Response('{}', { status: 503 }) : Response.json({ enabled: true, loginNeeded: false });
    });
    t.mock.method(authApi, 'autoLogin', async () => ({ token: 'test-token', user: null }));
    t.after(async () => {
      await act(async () => root.unmount());
      fetchMock.mock.restore();
      setAuthToken(null);
      resetUnauthorizedCooldown();
      Reflect.deleteProperty(globalThis, 'IS_REACT_ACT_ENVIRONMENT');
      Reflect.deleteProperty(globalThis, 'document');
      Reflect.deleteProperty(globalThis, 'window');
    });
    await act(async () => { root.render(createElement(AuthProvider, null, createElement('div', { id: 'app' }, 'App'))); await pause(20); });
    if (scenario === 'open') {
      assert.equal(document.querySelector('#app')?.parentElement?.style.display, 'contents');
      fail = true;
      await act(async () => {
        resetUnauthorizedCooldown();
        try { handleFailure({ status: 401, body: {} }); } catch { /* trigger the session check */ }
        await pause(20);
      });
      assert.equal(document.querySelector('#app')?.parentElement?.style.display, 'contents', 'a failed check must not hide the open app');
      await act(async () => {
        resetUnauthorizedCooldown();
        try { handleFailure({ status: 401, body: {} }); } catch { /* a second failure replaces the retry */ }
        await pause(20);
      });
    } else {
      assert.equal(document.querySelector('#app'), null);
    }
    const afterFailure = requests;
    fail = false;
    await act(async () => { await pause(2300); });
    assert.equal(requests, afterFailure + 1, 'one retry runs after recovery');
    assert.equal(document.querySelector('#app')?.parentElement?.style.display, 'contents');
  });
}

test('unmount cancels a scheduled session retry', async t => {
  const { window, document } = parseHTML('<html><body><div id="root"></div></body></html>');
  Object.assign(globalThis, { window, document, IS_REACT_ACT_ENVIRONMENT: true });
  const root = createRoot(document.getElementById('root')!);
  let requests = 0;
  const fetchMock = t.mock.method(globalThis, 'fetch', async () => { requests++; return new Response('{}', { status: 503 }); });
  t.after(() => {
    fetchMock.mock.restore();
    Reflect.deleteProperty(globalThis, 'IS_REACT_ACT_ENVIRONMENT');
    Reflect.deleteProperty(globalThis, 'document');
    Reflect.deleteProperty(globalThis, 'window');
  });
  await act(async () => { root.render(createElement(AuthProvider)); await pause(20); });
  await act(async () => root.unmount());
  await pause(2300);
  assert.equal(requests, 1);
});
