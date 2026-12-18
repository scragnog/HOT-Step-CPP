import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { DEFAULT_FORM } from './yue2AitkModel';
import {
  LADDER_PREVIEW,
  PRESETS,
  defaultPreview,
  presetTime,
  presetValues,
  snapshotPresetSettings,
  usesDefaultInterval,
} from './yue2AitkPresets';

describe('snapshotPresetSettings', () => {
  it('keeps the recipe fields and drops the per-run paths', () => {
    const snap = snapshotPresetSettings(
      { ...DEFAULT_FORM, dataset: '/data/a', checkpoint: 'base.safetensors', steps: 200 },
      true,
    );
    assert.equal(snap.dataset, undefined);
    assert.equal(snap.checkpoint, undefined);
    assert.equal(snap.steps, 200);
    assert.equal(snap.lyricTiming, true);
  });
});

describe('defaultPreview', () => {
  it('hands out a copy of the ladder preview, so a form cannot edit it', () => {
    const one = defaultPreview(0);
    assert.deepEqual(one, LADDER_PREVIEW);
    assert.notEqual(one, LADDER_PREVIEW);
  });
});

describe('usesDefaultInterval', () => {
  it('trusts the recorded flag, then a missing value, then a preset interval', () => {
    assert.equal(usesDefaultInterval({ saveEveryIsDefault: true, saveEvery: 7 }), true);
    assert.equal(usesDefaultInterval({ saveEveryIsDefault: false, saveEvery: 25 }), false);
    assert.equal(usesDefaultInterval({}), true);
    assert.equal(usesDefaultInterval({ saveEvery: PRESETS[0].saveEvery }), true);
    assert.equal(usesDefaultInterval({ saveEvery: 77777 }), false);
  });
});

describe('presetValues and presetTime', () => {
  it('takes the preset schedule and marks the interval default', () => {
    const values = presetValues(PRESETS[0]);
    assert.equal(values.steps, PRESETS[0].steps);
    assert.equal(values.saveEvery, PRESETS[0].saveEvery);
    assert.equal(values.saveEveryIsDefault, true);
  });

  it('shows cost relative to Balanced', () => {
    assert.equal(presetTime({ minutes: PRESETS[2].minutes }), '1×');
    assert.equal(presetTime({ minutes: PRESETS[2].minutes * 2 }), '2×');
  });
});
