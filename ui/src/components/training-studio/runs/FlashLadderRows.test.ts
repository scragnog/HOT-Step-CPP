// FlashLadderRows.test.ts — the Flash ladder through the shared scored rows:
// how each take ended, no loss beside a rung, "Use this rung".
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { register } from 'node:module';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import i18n from 'i18next';
import { initReactI18next } from 'react-i18next';
import type { FlashLadderPreview, FlashLadderResponse } from '../../../../../server/src/contracts/flashTraining';
import { FLASH_RECIPE_DEFAULTS } from '../../../../../server/src/contracts/flashTraining';
import type { ScoredPreview, ScoredReviewState } from './ScoredLadderRows';

register('../../../stores/cssStubLoader.mjs', import.meta.url);
await i18n.use(initReactI18next).init({ lng: 'en', fallbackLng: 'en', resources: {}, interpolation: { escapeValue: false } });
const { ScoredLadderRows } = await import('./ScoredLadderRows');

const take = (o: Partial<FlashLadderPreview> = {}): FlashLadderPreview => ({
  id: 't', step: 250, base: false, file: 'step-000250.wav', audioUrl: '/api/training/flash/preview?run=r&file=step-000250.wav',
  seconds: 180, seed: 424242, caption: 'a caption', ms: 90_000, ts: 1, extra: false, endedOnItsOwn: true, ...o,
});
const ladder = (o: Partial<FlashLadderResponse> = {}): FlashLadderResponse => ({
  dataset: { id: 'd', revision: '1' }, datasetName: 'Album', run: 'r', running: false, createdAt: 1, reviewComplete: false, inUse: null,
  checkpoints: [{ step: 250, ref: 'C:/adapters/flash-lm-adapters/r/adapter-step000250.safetensors', loss: 2.5 }],
  previews: [take(), take({ id: 'b', step: 0, base: true, file: 'base.wav', endedOnItsOwn: false })],
  blindLabels: { 250: 'A' }, scores: [], album: null, loss: [], holdout: [], recipe: FLASH_RECIPE_DEFAULTS, ...o,
});
const review: ScoredReviewState = { blind: false, scores: {}, notes: {}, onNote: () => {}, onScore: () => {}, idPrefix: 't' };
const html = (l: FlashLadderResponse, extra: Record<string, unknown> = {}) => renderToStaticMarkup(createElement(ScoredLadderRows, {
  ladder: l, review, rendering: null, picking: false, onRender: () => {}, onUse: () => {}, useLabel: 'Use this rung', showLoss: false,
  captionLabel: (p: ScoredPreview) => p.base ? 'Base model' : 'Adapter',
  takeNote: (p: ScoredPreview) => (p as FlashLadderPreview).endedOnItsOwn === true ? 'This preview ended on its own'
    : (p as FlashLadderPreview).endedOnItsOwn === false ? 'This preview hit the length limit' : undefined, ...extra }));

test('each take says whether it ended on its own or hit the limit; a take with no record says nothing', () => {
  const out = html(ladder());
  assert.match(out, /Base model[^<]*seed 424242[^<]*This preview hit the length limit/);
  assert.match(out, /Adapter[^<]*seed 424242[^<]*This preview ended on its own/);
  assert.doesNotMatch(html(ladder({ previews: [take({ endedOnItsOwn: null })] })), /ended on its own|length limit/);
});

test('no loss sits beside a rung, and the button reads Use this rung', () => {
  const out = html(ladder());
  assert.doesNotMatch(out, /Avg loss/);
  assert.match(out, /Use this rung/);
  assert.match(html(ladder(), { showLoss: true }), /Avg loss 2\.500/);
});

test('the rung whose adapter is in the picker says In use', () => {
  const ref = 'C:/adapters/flash-lm-adapters/r/adapter-step000250.safetensors';
  assert.equal(html(ladder({ inUse: ref.replace(/\//g, '\\') })).match(/In use/g)?.length, 1);
});
