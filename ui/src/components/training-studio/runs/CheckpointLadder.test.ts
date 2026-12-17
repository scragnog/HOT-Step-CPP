// CheckpointLadder.test.ts — the shared ladder: slots, in-use, listen-only rungs.
//   (cd server && node --import tsx --test ../ui/src/components/training-studio/CheckpointLadder.test.ts)
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { registerHooks } from 'node:module';
import { act, createElement } from 'react';
import { createRoot } from 'react-dom/client';
import { QueryClient, QueryClientProvider, useMutation } from '@tanstack/react-query';
import { parseHTML } from 'linkedom';
import { renderToStaticMarkup } from 'react-dom/server';
import i18n from 'i18next';
import { initReactI18next } from 'react-i18next';
import type { CheckpointLadderRung } from './CheckpointLadder';
import { checkpointRenderKey, useCheckpointRenderState } from './checkpointRenderState';

// The ladder mounts its A/B compare row, which reaches the audio engine, whose
// worklet is imported as a Vite `?url` asset that Node would try to execute.
// Under the test runner it answers with a dummy path: nothing here plays audio.
registerHooks({
  resolve(specifier, context, next) {
    if (specifier.endsWith('?url')) {
      return { url: 'data:text/javascript,export default "asset"', shortCircuit: true };
    }
    return next(specifier, context);
  },
});

await i18n
  .use(initReactI18next)
  .init({ lng: 'en', fallbackLng: 'en', resources: {}, interpolation: { escapeValue: false } });

// The A/B row's engine reads `localStorage` while the module graph loads, so a
// minimal DOM has to exist before the import. Each test still builds its own
// document and replaces these globals.
const initialDom = parseHTML('<html><body></body></html>');
// axios reads `window.location.href` while its platform check loads.
Object.assign(initialDom.window, { location: new URL('http://localhost:3000/') });
Object.assign(globalThis, {
  window: initialDom.window,
  document: initialDom.document,
  localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
});

// Imported after the `?url` hook above: a static import would be resolved before
// it runs, and the worklet asset would reach Node as real code.
const { CheckpointLadder } = await import('./CheckpointLadder');

const rung = (step: number, o: Partial<CheckpointLadderRung> = {}): CheckpointLadderRung => ({
  key: step,
  step,
  title: `Step ${step}`,
  takes: [],
  inUse: false,
  canRender: true,
  onUse: () => {},
  ...o,
});
const html = (rungs: CheckpointLadderRung[], o: Record<string, unknown> = {}) =>
  renderToStaticMarkup(
    createElement(CheckpointLadder, {
      rungs,
      rendering: null,
      onRender: () => {},
      picking: false,
      useLabel: 'Use this rung',
      ...o,
    }),
  );

test('engine slots render: header above the rungs, badges and children inside them', () => {
  const out = html(
    [
      rung(1, {
        badges: createElement('b', null, 'KL 0.10'),
        children: createElement('i', null, 'scores'),
      }),
    ],
    { header: createElement('u', null, 'album score') },
  );
  assert.match(out, /<u>album score<\/u>[\s\S]*Step 1[\s\S]*<b>KL 0\.10<\/b>[\s\S]*<i>scores<\/i>/);
});

test('in use overrides the rung tint; a rung without onUse or weights is listen only; locked turns all off', () => {
  const out = html([
    rung(1, { inUse: true, className: 'border-sky-500/70' }),
    rung(2, { onUse: undefined, canRender: false }),
  ]);
  assert.match(out, /border-emerald-500\/60[^"]*"[\s\S]*In use/);
  assert.doesNotMatch(out, /border-sky-500\/70/);
  assert.equal(out.match(/Use this rung/g)?.length ?? 0, 0);
  assert.equal(out.match(/disabled=""/g)?.length, 1);
  assert.equal(html([rung(1), rung(2)], { locked: true }).match(/disabled=""/g)?.length, 4);
  assert.equal(html([]), '');
});

test('a queued or running render stays disabled when the ladder remounts', async () => {
  const saved = {
    window: globalThis.window,
    document: globalThis.document,
    IS_REACT_ACT_ENVIRONMENT: Reflect.get(globalThis, 'IS_REACT_ACT_ENVIRONMENT'),
  };
  const { window, document } = parseHTML('<html><body><div id="root"></div></body></html>');
  Object.assign(globalThis, { window, document, IS_REACT_ACT_ENVIRONMENT: true });
  const client = new QueryClient();
  const root = createRoot(document.getElementById('root')!);
  const key = checkpointRenderKey('yue2', 'dataset', 'run');
  let complete!: () => void;
  const request = new Promise<void>((resolve) => {
    complete = resolve;
  });
  function Ladder({ run }: { run: string }) {
    const mutationKey = checkpointRenderKey('yue2', 'dataset', run);
    const { rendering } = useCheckpointRenderState(mutationKey);
    const mutation = useMutation({ mutationKey, mutationFn: (_step: number) => request });
    return createElement(CheckpointLadder, {
      rungs: [rung(0, { onUse: undefined })],
      rendering,
      onRender: (step) => mutation.mutate(step),
      picking: false,
      useLabel: 'Use',
    });
  }
  const show = (run: string | null) =>
    act(async () => {
      root.render(
        createElement(QueryClientProvider, { client }, run ? createElement(Ladder, { run }) : null),
      );
    });
  const button = () => document.querySelector('button')!;
  try {
    await show('run');
    await act(async () => {
      button().dispatchEvent(new window.Event('click', { bubbles: true }));
    });
    assert.equal(client.isMutating({ mutationKey: key }), 1);
    await show(null);
    assert.equal(button(), null);
    await show('run');
    assert.equal(button().textContent?.trim(), 'Rendering…');
    assert.equal(button().hasAttribute('disabled'), true);
    await show('other-run');
    assert.equal(button().hasAttribute('disabled'), false);
    await show('run');
    assert.equal(button().hasAttribute('disabled'), true);
    await act(async () => {
      complete();
      await request;
    });
    // One macrotask inside act: the unmounted mutation notifies a tick later.
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
    assert.equal(button().textContent?.trim(), 'Render');
    assert.equal(button().hasAttribute('disabled'), false);
  } finally {
    complete();
    await act(async () => root.unmount());
    client.clear();
    Object.assign(globalThis, saved);
  }
});
