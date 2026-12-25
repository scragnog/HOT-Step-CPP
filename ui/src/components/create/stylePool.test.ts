import assert from 'node:assert/strict';
import test from 'node:test';
import { resolveCreateIntent } from '../../../../server/src/services/generation/resolve/resolveIntent.js';
import { createContentFromDraft, createContentParams } from './createContent';
import { randomStyle, selectedStyles, queueStylePool } from './stylePool';
import { STYLE_PRESETS } from './stylePresetData';

const mine = { id: 'user:42', label: STYLE_PRESETS[0].label, value: 'Piano, {dry|bright} strings.' };
const presets = [mine, ...STYLE_PRESETS];
const ids = [mine.id, STYLE_PRESETS[2].id];

test('random uses only checked IDs, including saved presets with duplicate names', () => {
  const pool = selectedStyles(presets, [...ids, 'user:deleted', mine.id]);
  assert.deepEqual(pool, [mine, STYLE_PRESETS[2]]);
  assert.equal(randomStyle(pool, () => 0), mine);
  assert.equal(randomStyle(pool, () => 0.999999), STYLE_PRESETS[2]);
  assert.equal(randomStyle([]), undefined);
  assert.deepEqual(selectedStyles(STYLE_PRESETS, ids), [STYLE_PRESETS[2]]);
});

test('each checked preset supplies the entire row and resolved request caption without editing the form', () => {
  const form = Object.freeze(createContentFromDraft({
    'hs-caption': 'Keep this draft', 'hs-lyrics': 'Under the {blue|red} sky',
    'hs-lora-trigger': 'prefix', 'hs-beat-intro': true, 'hs-duration': 15, 'hs-bpm': 90,
  }));
  const content = Object.freeze(createContentParams(form, { mm3Mode: false, resolvedLyrics: 'Under the blue sky' }));
  const rows: string[] = [];
  const requests: Record<string, unknown>[] = [];
  queueStylePool(selectedStyles(presets, ids), content, (params, intent) => {
    rows.push(params.caption!);
    requests.push(resolveCreateIntent(intent, 'ace').request);
  });
  assert.deepEqual(rows, [mine.value, STYLE_PRESETS[2].value]);
  assert.deepEqual(requests.map(r => r.caption), rows);
  for (const request of requests) {
    assert.equal(request.lyrics, 'Under the blue sky');
    assert.equal(request.duration, 15);
    assert.equal(request.bpm, 90);
  }
  assert.equal(form.caption, 'Keep this draft');
  assert.match(content.caption!, /^prefix, Keep this draft, with a clean/);
  queueStylePool([], content, () => assert.fail('empty pool submitted a job'));
});
