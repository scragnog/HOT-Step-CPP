// globalParamsStore.contract.test.ts — the store's public surface, checked at
// runtime.
//
// The store's types catch a renamed field at the consumer, but nothing catches
// a field that is added to the shared GENERATION_DEFAULTS and never hydrated, or
// a setter wired to the wrong localStorage key (a copy-paste the types cannot
// see). Each case here fails on exactly that.

import assert from 'node:assert/strict';
import test from 'node:test';

const storage = new Map<string, string>();
Object.defineProperty(globalThis, 'localStorage', {
  configurable: true,
  value: {
    getItem: (key: string) => storage.get(key) ?? null,
    setItem: (key: string, value: string) => storage.set(key, value),
    removeItem: (key: string) => storage.delete(key),
    clear: () => storage.clear(),
  },
});

const { GLOBAL_PARAM_DEFAULTS, normalizeMm3RefinerSettings, paramReset, useGlobalParamsStore } =
  await import('./globalParamsStore');
const { useBackendStore } = await import('./backendStore');

/** Fields whose persisted key is not `hs-<field>`. */
const KEY_OVERRIDES: Record<string, string> = {
  whisperLanguage: 'hs-whisperLang',
  whisperBeamSize: 'hs-whisperBeam',
  whisperIsolateVocals: 'hs-whisperIsolate',
};

/** Written through setPluginParam / setBackendParam, not a whole-field setter. */
const BAG_FIELDS = new Set(['pluginParams', 'backendParams']);

const setterOf = (field: string) => `set${field[0].toUpperCase()}${field.slice(1)}`;

test('every shared generation default is a store field with a matching setter', () => {
  useBackendStore.setState({ activeBackendId: 'ace' });
  const state = useGlobalParamsStore.getState() as unknown as Record<string, unknown>;
  for (const field of Object.keys(GLOBAL_PARAM_DEFAULTS)) {
    assert.ok(field in state, `${field} is in GENERATION_DEFAULTS but not in the store`);
    if (!BAG_FIELDS.has(field)) {
      assert.equal(
        typeof state[setterOf(field)],
        'function',
        `${field} has no ${setterOf(field)} action`,
      );
    }
  }
});

test('each setter persists to its own hs-* key', () => {
  useBackendStore.setState({ activeBackendId: 'ace' });
  const state = () => useGlobalParamsStore.getState() as unknown as Record<string, unknown>;
  for (const field of Object.keys(GLOBAL_PARAM_DEFAULTS)) {
    if (BAG_FIELDS.has(field)) continue;
    const setter = state()[setterOf(field)] as (v: unknown) => void;
    const value = GLOBAL_PARAM_DEFAULTS[field as keyof typeof GLOBAL_PARAM_DEFAULTS];
    setter(value);
    const key = KEY_OVERRIDES[field] ?? `hs-${field}`;
    assert.equal(
      storage.get(key),
      JSON.stringify(state()[field]),
      `${setterOf(field)} did not write ${key}`,
    );
  }
  // The per-backend fields write the ACTIVE backend's slot: 'ace' keeps the bare key.
  assert.notEqual(storage.get('hs-inferMethod'), undefined);
});

test('paramReset restores the default, persists it, and hides at the default', () => {
  useGlobalParamsStore.getState().setInferenceSteps(20);
  const reset = paramReset('inferenceSteps');
  assert.equal(typeof reset, 'function');
  reset?.();
  assert.equal(
    useGlobalParamsStore.getState().inferenceSteps,
    GLOBAL_PARAM_DEFAULTS.inferenceSteps,
  );
  assert.equal(
    storage.get('hs-inferenceSteps'),
    JSON.stringify(GLOBAL_PARAM_DEFAULTS.inferenceSteps),
  );
  assert.equal(paramReset('inferenceSteps'), undefined);
});

test('the parked DiT window stays in the store but out of the request', () => {
  const state = useGlobalParamsStore.getState();
  assert.equal(state.ditSlidingWindow, -1);
  assert.equal(state.getGlobalParams().ditSlidingWindow, undefined);
});

test('getGlobalParams omits post-processing knobs when the master toggle is off', () => {
  const state = useGlobalParamsStore.getState();
  state.setPostProcessingEnabled(false);
  const params = state.getGlobalParams();
  assert.equal(params.postProcessingEnabled, false);
  assert.equal(params.stableStepOn, undefined);
  assert.equal(params.lufsEnabled, undefined);
  assert.equal(params.mm3RefinerEnabled, undefined);
  state.setPostProcessingEnabled(true);
});

test('MM3 refiner bounds hold for stored values that predate them', () => {
  const clamped = normalizeMm3RefinerSettings({
    mm3RefinerEnabled: true,
    mm3RefinerSteps: 500,
    mm3RefinerWindowSeconds: 10,
    mm3RefinerOverlapSeconds: 30,
    mm3RefinerMix: 2,
  });
  assert.equal(clamped.mm3RefinerSteps, 64);
  assert.equal(clamped.mm3RefinerMix, 1);
  assert.ok(clamped.mm3RefinerOverlapSeconds < clamped.mm3RefinerWindowSeconds);
});
