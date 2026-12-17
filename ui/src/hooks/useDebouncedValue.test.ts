import assert from 'node:assert/strict';
import test from 'node:test';
import { act, createElement, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { parseHTML } from 'linkedom';

const { window, document } = parseHTML('<html><body><div id="root"></div></body></html>');
Object.assign(globalThis, { window, document, IS_REACT_ACT_ENVIRONMENT: true });
const { useDebouncedValue } = await import('./useDebouncedValue');

const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

test('the value lags for the quiet period, then settles', async () => {
  const seen: string[] = [];
  let setTyped: (value: string) => void = () => {};
  const Probe = () => {
    const [typed, setValue] = useState('');
    setTyped = setValue;
    seen.push(useDebouncedValue(typed, 10));
    return null;
  };
  const root = createRoot(document.getElementById('root')!);
  await act(async () => root.render(createElement(Probe)));
  assert.equal(seen.at(-1), '');

  await act(async () => setTyped('abc'));
  assert.equal(seen.at(-1), '', 'the new value must not reach the consumer immediately');

  await act(async () => {
    await sleep(40);
  });
  assert.equal(seen.at(-1), 'abc', 'the settled value must reach the consumer');

  await act(async () => root.unmount());
});
