// FlashLadderRows.test.ts — the Flash ladder through the shared scored rows:
// how each take ended, no loss beside a rung, "Use this rung".
import assert from 'node:assert/strict';
import { registerCssStubLoader } from '../../../stores/cssStubLoader.mjs';
import { MemoryStorage } from '@/services/preferencesTestFake';
import { test } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import i18n from 'i18next';
import { initReactI18next } from 'react-i18next';
import type { FlashFollowResult, FlashFollowSong, FlashLadderPreview, FlashLadderResponse } from '../../../../../server/src/contracts/flashTraining';
import { FLASH_RECIPE_DEFAULTS } from '../../../../../server/src/contracts/flashTraining';
import type { ScoredPreview, ScoredReviewState } from './ScoredLadderRows';

registerCssStubLoader();
Object.assign(globalThis, { localStorage: new MemoryStorage(), React: await import('react') });
const { ScoredLadderRows } = await import('./ScoredLadderRows');
const { FlashFollowBadge, FlashFollowSummary, flashTakeNote } = await import('./FlashFollow');

await i18n.use(initReactI18next).init({ lng: 'en', fallbackLng: 'en', resources: {}, interpolation: { escapeValue: false } });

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
  takeNote: (p: ScoredPreview) => flashTakeNote(i18n.t, p as FlashLadderPreview), ...extra }));

test('a silent score and a mark from other songs are explained on the affected take', () => {
  const out = html(ladder({ previews: [take({ noVocalNotes: true, differentTestSong: true })] }));
  assert.match(out, /The score has no vocal notes · The mark comes from other songs · This preview ended on its own/);
  assert.doesNotMatch(html(ladder()), /no vocal notes|other songs/);
});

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

test('a checked step carries its mark, and blind review hides it', () => {
  const song = (o: Partial<FlashFollowSong> = {}): FlashFollowSong => ({ seed: 1, vocal: 0.95, instruments: 0.9, late: 0.9, follows: true, vocalFollows: true, judges: true, ...o });
  const follow: FlashFollowResult = { base: [song(), song()], steps: [{ step: 250, mark: 'loses', songs: [song({ vocal: 0.4 }), song({ vocal: 0.5 })] }] };
  const rungMark = (step: number) => createElement(FlashFollowBadge, { follow, step });
  assert.match(html(ladder(), { rungMark }), /Loses the tune/);
  assert.doesNotMatch(html(ladder(), { rungMark }), /Words:/, 'older marks have no word count');
  assert.doesNotMatch(html(ladder(), { rungMark, review: { ...review, blind: true } }), /Loses the tune/);
  assert.equal(renderToStaticMarkup(rungMark(500)), '', 'a step that was not checked says nothing');

  const summary = (f: FlashFollowResult) => renderToStaticMarkup(createElement(FlashFollowSummary, { follow: f }));
  assert.match(summary(follow), /No checked step follows/);
  assert.match(summary({ ...follow, lastFollowing: 250 }), /Step 250 is the last checked step/);
  assert.match(summary({ ...follow, base: [song(), song({ judges: false })] }), /only the other song counts/);
  assert.match(summary({ ...follow, base: [song({ judges: false }), song({ judges: false })] }), /cannot judge this run/);
});

test('Train and Review compare words on the same songs and hide them while blind', () => {
  const song = (seed: number, words: FlashFollowSong['words']): FlashFollowSong => ({
    seed, words, vocal: 0.95, instruments: 0.9, late: null, follows: true, vocalFollows: true, judges: true,
  });
  const count = (right: number) => ({ right, total: 100 });
  const follow: FlashFollowResult = { base: [song(1, count(92)), song(2, count(100))],
    steps: [{ step: 250, mark: 'follows', songs: [song(1, count(84)), song(2, count(80))] }] };
  const rungMark = (step: number) => createElement(FlashFollowBadge, { follow, step });
  const render = (running = false) => html(ladder({ running }), { rungMark });
  for (const live of [true, false]) assert.match(render(live), /Follows the score.*Words: 82% \(base 96%\)/);
  assert.doesNotMatch(html(ladder(), { rungMark, review: { ...review, blind: true } }), /Words:|82%/);
  follow.steps[0].songs[1].words = 'unclear';
  assert.match(render(), /Words: 84% \(base 92%\).*other song: couldn&#x27;t tell/);
  follow.steps[0].songs[0].words = 'unclear';
  assert.match(render(), /Words: couldn&#x27;t tell/);
  follow.steps[0].songs = [song(1, 'no-model'), song(2, 'no-model')];
  assert.match(render(), /Words: no Whisper model installed/);
  follow.base[0].words = 'failed';
  follow.steps[0].songs = [song(1, count(99)), song(2, count(0))];
  assert.match(render(), /Words: 0% \(base 100%\).*base model: transcription failed/);
});
