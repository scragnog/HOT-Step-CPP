import assert from 'node:assert/strict';
import test from 'node:test';
import { GLOBAL_PARAM_DEFAULTS } from '@/stores/globalParamsStore';
import { ADAPTER_PARAMS, GEN_PARAMS, GEN_PARAM_LIST } from './descriptors';
import { LM_PARAMS, LM_PARAM_LIST } from './lmDescriptors';

const defaults: Record<string, unknown> = GLOBAL_PARAM_DEFAULTS;

test('every descriptor names a numeric store field', () => {
  for (const descriptor of GEN_PARAM_LIST)
    assert.equal(
      typeof defaults[descriptor.key],
      'number',
      `${descriptor.key} is not a numeric global param`,
    );
});

test('no two descriptors drive the same field', () => {
  const keys = GEN_PARAM_LIST.map((d) => d.key);
  assert.equal(new Set(keys).size, keys.length, 'a field is described twice');
});

test('bounds contain the reset value, and the step moves within them', () => {
  for (const d of GEN_PARAM_LIST) {
    assert.ok(d.min < d.max, `${d.key}: min must be below max`);
    assert.ok(
      d.min <= d.defaultValue && d.defaultValue <= d.max,
      `${d.key}: reset value out of bounds`,
    );
    assert.ok(d.step > 0, `${d.key}: step must be positive`);
    // The grid must be reachable from the minimum, or the typed box and the
    // slider disagree about the same value.
    const steps = (d.max - d.min) / d.step;
    assert.ok(
      Math.abs(steps - Math.round(steps)) < 1e-9,
      `${d.key}: range is not a whole number of steps`,
    );
  }
});

test('every descriptor carries the copy its row renders', () => {
  for (const d of GEN_PARAM_LIST) {
    assert.ok(d.label.trim().length > 0, `${d.key}: label is empty`);
    assert.ok(d.info.trim().length > 0, `${d.key}: help text is empty`);
  }
});

test('a scaled control resets to the value it shows', () => {
  // The fade-out is stored in milliseconds and shown in seconds: the reset icon
  // compares against the displayed value, so the descriptor must divide too.
  const fade = GEN_PARAMS.autoTrimFadeMs;
  assert.equal(fade.scale, 1000);
  assert.equal(fade.defaultValue, (defaults[fade.key] as number) / 1000);
});

test('the LM table holds the same invariants as the generation one', () => {
  assert.equal(new Set(LM_PARAM_LIST.map((d) => d.key)).size, LM_PARAM_LIST.length);
  for (const d of LM_PARAM_LIST) {
    assert.equal(typeof defaults[d.key], 'number', `${d.key} is not a numeric global param`);
    assert.ok(d.min < d.max, `${d.key}: min must be below max`);
    assert.ok(
      d.min <= d.defaultValue && d.defaultValue <= d.max,
      `${d.key}: reset value out of bounds`,
    );
    const steps = (d.max - d.min) / d.step;
    assert.ok(
      Math.abs(steps - Math.round(steps)) < 1e-9,
      `${d.key}: range is not a whole number of steps`,
    );
    assert.ok(d.label.trim().length > 0, `${d.key}: label is empty`);
    assert.ok(d.info.trim().length > 0, `${d.key}: help text is empty`);
  }
  // The panel renders the code-window strength; the steps row stays a raw
  // Slider because its maximum is the live inferenceSteps.
  assert.equal(LM_PARAMS.lmCodesStrength.label, 'Strength');
});

test('the adapter table holds the same invariants as the generation one', () => {
  const list = Object.values(ADAPTER_PARAMS);
  assert.equal(new Set(list.map((d) => d.key)).size, list.length, 'a field is described twice');
  for (const d of list) {
    assert.equal(typeof defaults[d.key], 'number', `${d.key} is not a numeric global param`);
    assert.ok(d.min < d.max, `${d.key}: min must be below max`);
    assert.ok(
      d.min <= d.defaultValue && d.defaultValue <= d.max,
      `${d.key}: reset value out of bounds`,
    );
    const steps = (d.max - d.min) / d.step;
    assert.ok(
      Math.abs(steps - Math.round(steps)) < 1e-9,
      `${d.key}: range is not a whole number of steps`,
    );
  }
});
