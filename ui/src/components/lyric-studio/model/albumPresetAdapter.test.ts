import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { presetAdapterFor } from './albumPresetAdapter';

const preset = {
  adapter_path: 'ace.safetensors',
  mm3_adapter_path: 'mm3.safetensors',
  yue2_ar_adapter_path: 'ar.safetensors',
  yue2_nar_adapter_path: 'nar.safetensors',
} as Parameters<typeof presetAdapterFor>[0];

describe('presetAdapterFor', () => {
  it('reads the MM3 column on MM3, never the shared one', () => {
    assert.equal(presetAdapterFor(preset, 'minimax-m3'), 'mm3.safetensors');
  });

  it('prefers the YuE2 AR column, falling back to NAR', () => {
    assert.equal(presetAdapterFor(preset, 'yue2'), 'ar.safetensors');
    assert.equal(
      presetAdapterFor({ ...preset, yue2_ar_adapter_path: '' }, 'yue2'),
      'nar.safetensors',
    );
  });

  it('uses adapter_path for every other engine', () => {
    assert.equal(presetAdapterFor(preset, 'ace-step-1.5'), 'ace.safetensors');
  });
});
