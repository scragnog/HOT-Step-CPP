// FlashTrainCard.test.ts — the form opens on HOT-Approved, and the preset, the stops and the training mode agree on it.
import assert from 'node:assert/strict';
import test from 'node:test';
import { registerCssStubLoader } from '../../../stores/cssStubLoader.mjs';
import { act, createElement } from 'react';
import { createRoot } from 'react-dom/client';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { parseHTML } from 'linkedom';
import i18n from 'i18next';
import { initReactI18next } from 'react-i18next';
import { FLASH_PREVIEW_DEFAULTS, FLASH_RECIPE_DEFAULTS, FLASH_RERANK_STRENGTH, type FlashBatchRecipe, type FlashStatusResponse, type FlashTrainRequest } from '../../../../../server/src/contracts/flashTraining';

registerCssStubLoader();
const stored = new Map<string, string>();
const localStorage = { getItem: (k: string) => stored.get(k) ?? null, setItem: (k: string, v: string) => { stored.set(k, v); }, removeItem: (k: string) => { stored.delete(k); } };
Object.assign(globalThis, { React: await import('react'), localStorage });
const { FlashTrainCard } = await import('./FlashTrainCard');
const { useTrainingStore } = await import('@/stores/trainingStore');
const { runQueries } = await import('@/queries/training-runs/queries');
const { trainingQueries } = await import('@/queries/training-data/queries');
const { window, document } = parseHTML('<html><body></body></html>');
Object.assign(window, { localStorage });
Object.assign(globalThis, { window, document, IS_REACT_ACT_ENVIRONMENT: true });
await i18n.use(initReactI18next).init({ lng: 'en', resources: {}, interpolation: { escapeValue: false } });

/** A card for a scored, prepared album; `click` presses a preset, a switch or a button by its label. */
async function open({ hasAbc = true, vramMb = 32_768, old = {}, previous, v2, batch = false, unprepared = false, scoresPending = false, missingSheetModels = [] }: { hasAbc?: boolean; vramMb?: number; old?: Record<string, unknown>; previous?: Record<string, unknown>; v2?: Record<string, unknown>; batch?: boolean; unprepared?: boolean; scoresPending?: boolean; missingSheetModels?: string[] } = {}) {
  stored.clear();
  stored.set('hs-flash-edits:one', JSON.stringify(old));
  if (previous) stored.set('hs-flash-form:one', JSON.stringify(previous));
  if (v2) stored.set('hs-flash-form-v2:one', JSON.stringify(v2));
  const status: FlashStatusResponse = {
    trainable: true, engineBackend: 'cuda', missingModels: [], lmModels: [{ filename: 'flash-lm-bf16.gguf', name: 'Flash LM' }],
    latentEncoders: [{ id: 'flash-latent-encoder-ms2-f16', name: 'E', installed: true }],
    usableTracks: 13, tracksWithScores: hasAbc ? scoresPending ? 12 : 13 : 0, missingSheetModels,
    prepared: unprepared ? null : { songs: 13, tokens: 50_897, hasTopK: true, hasAbc, latentEncoderId: 'e', rerank: FLASH_RERANK_STRENGTH, preparedAt: 'T', stale: false, ...(scoresPending ? { scoresPending } : {}) },
    defaults: FLASH_RECIPE_DEFAULTS, previewDefaults: FLASH_PREVIEW_DEFAULTS, parallel: { minVramMb: 20_480, vramMb, supported: true },
    runs: [], activeRun: null, remoteActive: false, ditModelInstalled: true, previewSongs: [],
  };
  let sent: FlashTrainRequest | FlashBatchRecipe | undefined;
  useTrainingStore.setState({ trainingWorker: null, activeJobId: null, error: null, yue2BatchDraft: batch ? ['one', 'two'] : null,
    startFlashBatch: async (_ids: string[], recipe: FlashBatchRecipe) => { sent = recipe; return {} as never; } });
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, staleTime: Infinity } } });
  client.setQueryData(runQueries.gpus().queryKey, { gpus: [] } as never);
  client.setQueryData(trainingQueries.workers().queryKey, []);
  const host = document.createElement('div');
  document.body.replaceChildren(host);
  const root = createRoot(host);
  await act(async () => { root.render(createElement(QueryClientProvider, { client }, createElement(FlashTrainCard, { view: {
    scopeKey: 'one', datasetId: 'one', status, loading: false, error: null, busy: false, preparing: false, training: false, rerank: true,
    onPrepare() {}, onTrain: request => { sent = request; }, onCancel() {} } }))); });
  const buttons = () => [...host.querySelectorAll('button')];
  const toggle = (label: string) => [...host.querySelectorAll('[role="switch"]')].find(node => node.parentElement!.textContent!.includes(label));
  const button = (label: string) => buttons().find(node => node.textContent!.startsWith(label));
  return {
    toggle: (label: string) => toggle(label)?.getAttribute('aria-checked'),
    selected: () => ['HOT-Approved', 'Fast', 'Balanced', 'Thorough'].filter(name => button(name)!.className.includes('bg-blue-500/15')),
    text: () => host.textContent!,
    async click(label: string) {
      const node = toggle(label) ?? button(label);
      assert.ok(node, `Missing control: ${label}`);
      await act(async () => { (node as unknown as HTMLElement).click(); });
    },
    /** What Start sends, or undefined while it is off. */
    async start() {
      sent = undefined;
      const node = button(batch ? 'Start batch' : 'Start training')!;
      if (!node.hasAttribute('disabled')) await act(async () => { (node as unknown as HTMLElement).click(); });
      return sent as (FlashTrainRequest & FlashBatchRecipe) | undefined;
    },
    close: () => act(async () => root.unmount()),
  };
}
const HOT = { steps: 1400, historyDropout: 0.5, saveEvery: 200, lokrDim: 128, lokrFactor: 4, alpha: 128, adapterType: 'lokr', rerank: true, stopOn: 'target', scoreStop: true, ditScoreStop: true };
const SWITCHES = ['Plan & score', 'Train DiT', 'Re-rank music tokens', 'Stop Music when it loses the score', 'Stop the DiT with Music'];

test('a new form is on HOT-Approved; each switch leaves it and a click on the preset brings it all back', async () => {
  const card = await open();
  const opened = await card.start();
  assert.deepEqual(card.selected(), ['HOT-Approved']);
  assert.match(card.text(), /History dropout/);
  assert.match(card.text(), /Flash LM LoKr.*dim 128.*factor 4.*alpha 128/);
  assert.deepEqual(SWITCHES.map(card.toggle), ['true', 'true', 'true', 'true', 'true']);
  for (const [key, value] of Object.entries(HOT)) assert.equal(opened!.recipe![key as keyof typeof HOT], value, key);
  assert.deepEqual([opened!.trainDit, opened!.ditMode], [true, 'together']);
  assert.match(card.text(), /none: this form is the recipe defaults/);
  for (const name of SWITCHES) {
    await card.click(name);
    assert.deepEqual(card.selected(), [], name);
    await card.click('HOT-Approved');
    assert.deepEqual(card.selected(), ['HOT-Approved'], name);
    assert.deepEqual(await card.start(), opened, name);
  }
  await card.click('Train both models together');
  await act(async () => { ([...document.querySelectorAll('button, [role="option"]')].find(n => n.textContent!.startsWith('Train both models independently')) as unknown as HTMLElement).click(); });
  assert.equal((await card.start())!.ditMode, 'independent');
  assert.deepEqual(card.selected(), [], 'independent by choice on a card with room for both');
  await card.click('HOT-Approved');
  assert.deepEqual(await card.start(), opened);
  await card.click('Re-rank music tokens');
  assert.equal((await card.start())!.recipe.rerank, false);
  assert.match(card.text(), /Start prepares the dataset first/, 'the corpus was made with it on');
  await card.click('Re-rank music tokens');
  assert.doesNotMatch(card.text(), /Start prepares the dataset/);
  await card.click('Balanced');
  const balanced = (await card.start())!.recipe!;
  assert.deepEqual(card.selected(), ['Balanced']);
  assert.deepEqual([balanced.steps, balanced.adapterType, balanced.rank, balanced.alpha, balanced.stopOn], [1242, 'lora', 32, 32, 'budget']);
  await card.click('HOT-Approved');
  assert.deepEqual(await card.start(), opened);
  await card.close();
});

test('a GPU without room for both models trains them independently, still on HOT-Approved', async () => {
  const card = await open({ vramMb: 12_288 });
  assert.deepEqual(card.selected(), ['HOT-Approved']);
  assert.equal((await card.start())!.ditMode, 'independent');
  await card.click('HOT-Approved');
  assert.equal((await card.start())!.ditMode, 'independent');
  await card.close();
});

test('a new run writes missing scores even after another setting changes', async () => {
  const card = await open({ hasAbc: false });
  assert.match(card.text(), /Start prepares the dataset and writes any missing ABC scores/, 're-ranked tokens are picked again with the scores');
  assert.deepEqual((await card.start())!.recipe.planScore, { enabled: true });
  await card.click('Balanced');
  assert.equal(card.toggle('Plan & score'), 'true');
  assert.deepEqual((await card.start())!.recipe.planScore, { enabled: true });
  await card.click('Plan & score');
  assert.deepEqual((await card.start())!.recipe.planScore, { enabled: false });
  await card.close();
});

test('without SheetSage2, Start asks a single run to install it and lets a batch proceed', async () => {
  const single = await open({ hasAbc: false, missingSheetModels: ['SheetSage2'] });
  assert.match(single.text(), /Install SheetSage2/);
  assert.equal(await single.start(), undefined);
  await single.close();

  const batch = await open({ hasAbc: false, batch: true, missingSheetModels: ['SheetSage2'] });
  const sent = (await batch.start())!;
  assert.deepEqual(sent.recipe.planScore, { enabled: true });
  for (const [key, value] of Object.entries(HOT)) assert.equal(sent.recipe[key as keyof typeof HOT], value, key);
  assert.deepEqual([sent.trainDit, sent.ditMode], [true, 'together']);
  await batch.close();
});

test('a corpus that still lacks some scores is prepared again only when something can write them', async () => {
  const card = await open({ scoresPending: true });
  assert.match(card.text(), /Start prepares the dataset and writes any missing ABC scores/);
  await card.click('Plan & score');
  assert.doesNotMatch(card.text(), /Start prepares/);
  await card.close();

  const without = await open({ scoresPending: true, missingSheetModels: ['SheetSage2'] });
  assert.doesNotMatch(without.text(), /Start prepares|Install SheetSage2/);
  assert.ok(await without.start());
  await without.close();
});

test('a never-prepared dataset can use the fixed budget or defer a pass-based budget', async () => {
  const card = await open({ hasAbc: false, unprepared: true });
  assert.match(card.text(), /Start prepares the dataset and writes any missing ABC scores/);
  assert.equal((await card.start())!.recipe.steps, 1400);
  await card.click('Fast');
  assert.deepEqual(card.selected(), ['Fast']);
  assert.match(card.text(), /step budget will be set after Prepare/);
  const sent = (await card.start())!;
  assert.equal(sent.passPreset, 'fast');
  assert.equal(sent.recipe.historyDropout, 0);
  assert.equal(sent.recipe.steps, undefined);
  assert.equal(sent.recipe.saveEvery, undefined);
  await card.close();
});

test('v2 edits keep the old adapter until HOT-Approved is clicked, and empty forms follow the new preset', async () => {
  for (const [v2, expected] of [
    [{ seed: 42 }, ['lora', 64, 64, 32, 8]],
    [{ adapterType: 'lokr' }, ['lokr', 32, 32, 32, 8]],
    [{ adapterType: 'lokr', lokrDim: 96, alpha: 48 }, ['lokr', 32, 48, 96, 8]],
    [{}, ['lokr', 32, 128, 128, 4]],
  ] as const) {
    const card = await open({ v2 });
    const r = (await card.start())!.recipe;
    assert.deepEqual([r.adapterType, r.rank, r.alpha, r.lokrDim, r.lokrFactor], expected);
    assert.deepEqual([r.steps, r.historyDropout], [1400, 0.5]);
    await card.click('HOT-Approved');
    assert.deepEqual(card.selected(), ['HOT-Approved']);
    assert.deepEqual(JSON.parse(stored.get('hs-flash-form-v3:one')!), 'seed' in v2 ? { seed: 42 } : {});
    await card.close();
  }
});

test('edits saved against the previous HOT-Approved keep their budget and history dropout off', async () => {
  const card = await open({ previous: { seed: 42 } });
  const recipe = (await card.start())!.recipe;
  assert.deepEqual([recipe.steps, recipe.historyDropout, recipe.seed, recipe.stopOn, recipe.adapterType, recipe.rank, recipe.alpha], [2000, 0, 42, 'target', 'lora', 64, 64]);
  await card.click('HOT-Approved');
  assert.equal((await card.start())!.recipe.historyDropout, 0.5);
  await card.close();
});

test('a form edited before HOT-Approved was the starting point keeps its recipe', async () => {
  const card = await open({ old: { rank: 16 } });
  const recipe = (await card.start())!.recipe!;
  assert.deepEqual([recipe.steps, recipe.rank, recipe.alpha, recipe.stopOn], [1242, 16, 32, 'budget']);
  await card.click('HOT-Approved');
  assert.deepEqual(card.selected(), ['HOT-Approved']);
  await card.close();
});
