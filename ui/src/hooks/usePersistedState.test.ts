import assert from 'node:assert/strict';
import test from 'node:test';
import { act, createElement } from 'react';
import { createRoot } from 'react-dom/client';
import { parseHTML } from 'linkedom';

const { window, document } = parseHTML('<html><body><div id="root"></div></body></html>');
const stored = new Map<string, string>();
const backing = {
  getItem: (key: string) => stored.get(key) ?? null,
  setItem: (key: string, value: string) => {
    stored.set(key, value);
  },
  removeItem: (key: string) => {
    stored.delete(key);
  },
};
Object.assign(globalThis, {
  window,
  document,
  IS_REACT_ACT_ENVIRONMENT: true,
  localStorage: backing,
});
const { usePersistedState, writePersistedState } = await import('./usePersistedState');

test('a saved value is revived on load, and a new key reads its own value instead of inheriting', async () => {
  stored.set('form:a', JSON.stringify({ rank: 32, only: 'one.flac' }));
  stored.set('form:b', JSON.stringify({ rank: 16 }));
  const seen: Array<Record<string, unknown>> = [];
  let set: (v: Record<string, unknown>) => void = () => {};
  const Probe = ({ id }: { id: string }) => {
    const [value, setValue] = usePersistedState<Record<string, unknown>>(
      `form:${id}`,
      {},
      ({ only: _only, ...rest }) => rest,
    );
    seen.push(value);
    set = setValue;
    return null;
  };
  const root = createRoot(document.getElementById('root')!);
  await act(async () => root.render(createElement(Probe, { id: 'a' })));
  assert.deepEqual(seen.at(-1), { rank: 32 });
  await act(async () => set({ rank: 64 }));
  assert.deepEqual(JSON.parse(stored.get('form:a')!), { rank: 64 });
  await act(async () => root.render(createElement(Probe, { id: 'b' })));
  assert.deepEqual(seen.at(-1), { rank: 16 });
  assert.deepEqual(
    JSON.parse(stored.get('form:b')!),
    { rank: 16 },
    "switching keys must not write a's value into b",
  );
  assert.deepEqual(JSON.parse(stored.get('form:a')!), { rank: 64 });
  await act(async () => root.unmount());
});

test('a same-tab handoff write reaches an already-mounted hook', async () => {
  stored.set('handoff:caption', JSON.stringify('old'));
  const seen: string[] = [];
  const Probe = () => {
    const [value] = usePersistedState('handoff:caption', '');
    seen.push(value);
    return null;
  };
  const root = createRoot(document.getElementById('root')!);
  await act(async () => root.render(createElement(Probe)));
  assert.equal(seen.at(-1), 'old');

  // This is the Lyric Studio → CreatePanel / assistant path: no React setter,
  // just a module writing the key and announcing it.
  await act(async () => {
    writePersistedState('handoff:caption', 'new');
  });
  assert.equal(JSON.parse(stored.get('handoff:caption')!), 'new');
  assert.equal(seen.at(-1), 'new', 'the same-tab write must reach the mounted hook');
  await act(async () => root.unmount());
});

test('a refused write is reported, not thrown', () => {
  Object.assign(globalThis, {
    localStorage: {
      getItem: () => {
        throw new Error('storage blocked');
      },
      setItem: () => {
        throw new Error('quota exceeded');
      },
      removeItem: () => {
        throw new Error('storage blocked');
      },
    },
  });
  try {
    assert.equal(writePersistedState('hs-caption', 'text'), false);
  } finally {
    Object.assign(globalThis, { localStorage: backing });
  }
});
