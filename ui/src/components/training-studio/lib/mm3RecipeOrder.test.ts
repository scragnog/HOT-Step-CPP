import assert from 'node:assert/strict';
import { test } from 'node:test';

import type { Mm3PresetName } from '@/services/training/mm3-types';
import { MM3_PRESET_ORDER } from './mm3RecipeOrder';

/** Exhaustive: `tsc` fails here when a preset is added and the order is not. */
const EVERY_PRESET: Record<Mm3PresetName, true> = {
  fast: true,
  balanced: true,
  thorough: true,
};

test('the recipe cards render Fast first, then Balanced and Thorough', () => {
  assert.deepEqual(MM3_PRESET_ORDER, ['fast', 'balanced', 'thorough']);
});

test('the order names every preset exactly once', () => {
  const names = Object.keys(EVERY_PRESET);
  assert.equal(MM3_PRESET_ORDER.length, names.length);
  assert.equal(new Set(MM3_PRESET_ORDER).size, MM3_PRESET_ORDER.length);
  // A preset the card cannot render is a preset the user cannot pick.
  assert.deepEqual([...MM3_PRESET_ORDER].sort(), names.sort());
});
