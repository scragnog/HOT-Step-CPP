import assert from 'node:assert/strict';
import test from 'node:test';
import { register, registerHooks } from 'node:module';
import { act, createElement } from 'react';
import { createRoot } from 'react-dom/client';
import { parseHTML } from 'linkedom';
import { renderToStaticMarkup } from 'react-dom/server';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import i18n from 'i18next';
import { initReactI18next } from 'react-i18next';
import {
  HEARTMULA_PREVIEW_DEFAULTS,
  HEARTMULA_RECIPE_DEFAULTS,
} from '../../../../../server/src/contracts/heartmulaTraining';
import type { HeartmulaStatusResponse } from '../../../../../server/src/contracts/heartmulaTraining';
import type { TrainingJobSummary } from '@/services/trainingApi';

register(
  'data:text/javascript,' +
    encodeURIComponent(
      'export async function load(url, ctx, next) { if (url.endsWith(".css")) return { format: "module", source: "export default {}", shortCircuit: true }; return next(url, ctx); }',
    ),
);
// The panel reaches the audio engine, whose worklet is imported as a Vite
// `?url` asset that Node would try to execute. Under the test runner it answers
// with a dummy path: nothing here plays audio.
registerHooks({
  resolve(specifier, context, next) {
    if (specifier.endsWith('?url')) {
      return { url: 'data:text/javascript,export default "asset"', shortCircuit: true };
    }
    return next(specifier, context);
  },
});
Object.assign(globalThis, {
  React: await import('react'),
  localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
});
const { useTrainingStore } = await import('@/stores/trainingStore');
const { trainingQueries } = await import('@/queries/training-data/queries');
const { TrainPanel } = await import('./TrainPanel');
const { useTrainingJobProjection } = await import('@/queries/training-runs/hooks');

await i18n
  .use(initReactI18next)
  .init({ lng: 'en', resources: {}, interpolation: { escapeValue: false } });

test('the job projection only streams active jobs and releases its subscriber when training finishes', async () => {
  const saved = {
    window: globalThis.window,
    document: globalThis.document,
    EventSource: globalThis.EventSource,
    fetch: globalThis.fetch,
  };
  const { window, document } = parseHTML('<html><body><div id="root"></div></body></html>');
  Object.assign(window, { localStorage: globalThis.localStorage });
  Object.assign(globalThis, { window, document, IS_REACT_ACT_ENVIRONMENT: true });
  class Stream {
    static made: Stream[] = [];
    static OPEN = 1;
    static CLOSED = 2;
    readyState = 1;
    constructor() {
      Stream.made.push(this);
    }
    close() {
      this.readyState = 2;
    }
  }
  globalThis.EventSource = Stream as unknown as typeof EventSource;
  // Keep revalidation pending so each status below comes from the job cache.
  globalThis.fetch = () => new Promise<Response>(() => {});
  const original = useTrainingStore.getState();
  const client = new QueryClient();
  const seed = (id: string, status: TrainingJobSummary['status']) =>
    client.setQueryData(trainingQueries.job(null, id).queryKey, {
      id,
      status,
    } as TrainingJobSummary);
  function Projection() {
    useTrainingJobProjection();
    return null;
  }
  const root = createRoot(document.getElementById('root')!);
  try {
    seed('finished', 'done');
    useTrainingStore.setState({
      detail: null,
      trainingWorker: null,
      activeJobId: 'finished',
    });
    await act(async () =>
      root.render(createElement(QueryClientProvider, { client }, createElement(Projection))),
    );
    assert.equal(Stream.made.length, 0);
    seed('live-panel', 'running');
    await act(async () => useTrainingStore.setState({ activeJobId: 'live-panel' }));
    assert.equal(Stream.made.length, 1);
    await act(async () => {
      seed('live-panel', 'done');
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
    assert.equal(Stream.made[0].readyState, Stream.CLOSED);
    await act(async () =>
      root.render(
        createElement(
          QueryClientProvider,
          { client },
          createElement(Projection, { key: 'revisit' }),
        ),
      ),
    );
    assert.equal(Stream.made.length, 1);
  } finally {
    await act(async () => root.unmount());
    client.clear();
    useTrainingStore.setState(original);
    Object.assign(globalThis, saved);
  }
});

test('HeartMuLa Prepare and Train reach their cards independently of ACE capabilities and manifests', () => {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: Infinity } },
  });
  const initial = useTrainingStore.getInitialState();
  const original = { ...initial };
  const status = {
    ready: { available: true, backend: 'cuda', missingModels: [], encoderMissing: false },
    prepare: {
      cacheValid: true,
      cacheVersion: 1,
      preparedSamples: 4,
      staleSamples: 0,
      skipped: [],
      contextLimit: 8192,
      preparedAt: null,
    },
    run: null,
    runs: [],
    adapter: null,
    defaults: HEARTMULA_RECIPE_DEFAULTS,
    previewDefaults: HEARTMULA_PREVIEW_DEFAULTS,
  } as HeartmulaStatusResponse;
  client.setQueryData(trainingQueries.heartmulaStatus(null, 'ds-1', false).queryKey, status);
  // Match the existing shell tests: SSR reads Zustand's initial snapshot.
  Object.assign(initial, {
    selectedDatasetId: 'ds-1',
    trainingWorker: null,
    activeJobId: null,
    error: null,
  });
  const render = (section: 'prepare' | 'train') =>
    renderToStaticMarkup(
      createElement(
        QueryClientProvider,
        { client },
        createElement(TrainPanel, { target: 'heartmula', section }),
      ),
    );
  try {
    for (const capabilities of [
      null,
      { trainLm: { available: false } },
      { trainLm: { available: true } },
    ]) {
      for (const built of [false, true]) {
        // Capabilities are observed now, not projected into the store: seed the
        // entry the panel reads so the loop still varies what it claims to.
        client.setQueryData(trainingQueries.capabilities(null).queryKey, capabilities);
        Object.assign(initial, {
          detail: {
            id: 'ds-1',
            slug: 'example-set',
            customTag: '',
            builtAt: built ? '2026-10-26' : '',
            datasetJsonPath: built ? 'dataset.json' : '',
          },
        });
        const prepare = render('prepare');
        assert.match(prepare, /Prepare HeartMuLa audio/);
        assert.match(prepare, /4 prepared/);
        assert.doesNotMatch(prepare, /Backbone LoRA training is selected/);
        const train = render('train');
        assert.match(train, /Backbone LoRA training is selected/);
        assert.match(train, /Start training/);
        assert.doesNotMatch(train, /Prepare HeartMuLa audio/);
      }
    }
  } finally {
    Object.assign(initial, original);
    client.clear();
  }
});
