// admission.test.ts — the ACE host-memory dry run.
//
// ACE had no admission model at all, so /api/generate/preflight used to answer
// "no VRAM admission model" and the first sign that the machine could not hold
// the model set was the load. These cases pin the rule that replaced it: the
// files the request names decide, the reserve is honoured, and anything that
// cannot be measured is `unknown` instead of a guess.
//
//   (cd server && npx tsx --test src/services/backends/ace/admission.test.ts)

import test from 'node:test';
import assert from 'node:assert/strict';
import { aceAdmission, hasAceAdapter, isTrtDitModel, trtAdapterWarning } from './admission.js';

const MiB = 2 ** 20;
const GiB = 2 ** 30;

const sizes = (map: Record<string, number>) => (name: string) => map[name];
const memory = (bytes: number) => () => bytes;

test('fits when the named files leave the reserve intact', () => {
  const r = aceAdmission(
    { dit: 'dit-q8.gguf', lm: 'lm-q8.gguf', vae: 'vae.gguf' },
    {
      modelBytes: sizes({ 'dit-q8.gguf': 4 * GiB, 'lm-q8.gguf': 4 * GiB, 'vae.gguf': 1 * GiB }),
      availableBytes: memory(20 * GiB),
      reserveBytes: 2 * GiB,
    },
  );
  assert.equal(r.verdict, 'fits');
  assert.equal(r.estimateGb, 9);
  assert.equal(r.freeGb, 18, 'free is what is left after the reserve');
  assert.match(r.detail ?? '', /3 model file\(s\) need 9 GiB/);
});

test('refused when the model set does not fit, and the detail says what to do', () => {
  const r = aceAdmission(
    { dit: 'dit-q8.gguf', lm: 'lm-q8.gguf' },
    {
      modelBytes: sizes({ 'dit-q8.gguf': 4 * GiB, 'lm-q8.gguf': 4 * GiB }),
      availableBytes: memory(5 * GiB),
      reserveBytes: 2 * GiB,
    },
  );
  assert.equal(r.verdict, 'refused');
  assert.equal(r.estimateGb, 8);
  assert.equal(r.freeGb, 3);
  assert.match(r.detail ?? '', /needs 8 GiB of host memory/);
  assert.match(r.detail ?? '', /close other applications or unload a model/);
});

test('a reserve that eats the whole reading reports zero free, never a negative', () => {
  const r = aceAdmission(
    { dit: 'd.gguf' },
    { modelBytes: sizes({ 'd.gguf': 4 * GiB }), availableBytes: memory(1 * GiB), reserveBytes: 2 * GiB },
  );
  assert.equal(r.verdict, 'refused');
  assert.equal(r.freeGb, 0);
});

test('nothing named is unknown: there is no model set to measure', () => {
  const r = aceAdmission(
    { dit: '', lm: '', vae: '', embedding: '' },
    { modelBytes: () => 1, availableBytes: memory(20 * GiB) },
  );
  assert.equal(r.verdict, 'unknown');
  assert.match(r.detail ?? '', /names no ACE model files/);
});

test('files that are not on disk are unknown, not a fit', () => {
  const r = aceAdmission(
    { dit: 'absent.gguf', lm: 'also-absent.gguf' },
    { modelBytes: () => undefined, availableBytes: memory(64 * GiB) },
  );
  assert.equal(r.verdict, 'unknown');
  assert.match(r.detail ?? '', /could be measured on disk/);
  assert.match(r.detail ?? '', /absent\.gguf/);
});

test('an unmeasurable file does not hide the ones that were measured', () => {
  const r = aceAdmission(
    { dit: 'dit.gguf', lm: 'gone.gguf' },
    {
      modelBytes: sizes({ 'dit.gguf': 4 * GiB }),
      availableBytes: memory(3 * GiB),
      reserveBytes: 1 * GiB,
    },
  );
  assert.equal(r.verdict, 'refused');
  assert.equal(r.estimateGb, 4, 'the measured file is still counted');
  assert.match(r.detail ?? '', /could not measure gone\.gguf/);
});

test('the reserve defaults to a GiB when the caller does not pass one', () => {
  const tight = aceAdmission(
    { dit: 'dit.gguf' },
    { modelBytes: sizes({ 'dit.gguf': 4 * GiB }), availableBytes: memory(4.5 * GiB) },
  );
  assert.equal(tight.verdict, 'refused', '4 GiB does not fit in 4.5 GiB minus a 1 GiB reserve');
  const roomy = aceAdmission(
    { dit: 'dit.gguf' },
    { modelBytes: sizes({ 'dit.gguf': 4 * GiB }), availableBytes: memory(5.5 * GiB) },
  );
  assert.equal(roomy.verdict, 'fits');
});

test('the reserve is measured in whole MiB in the detail', () => {
  const r = aceAdmission(
    { dit: 'dit.gguf' },
    {
      modelBytes: sizes({ 'dit.gguf': 1 * MiB }),
      availableBytes: memory(4 * GiB),
      reserveBytes: 1536 * MiB,
    },
  );
  assert.match(r.detail ?? '', /1536 MiB reserve/);
});

test('TRT I/O dtype capability: only bf16 supports adapters, and the warning says why', () => {
  assert.equal(trtAdapterWarning('models/onnx/dit-fp8', true, 'fp32'),
    'TensorRT DiT I/O is fp32, not bf16: LoRA adapters will be skipped for this render.');
  assert.match(trtAdapterWarning('models/onnx/dit-fp8', true, 'fp16') ?? '', /fp16.*skipped/);
  assert.equal(trtAdapterWarning('models/onnx/dit-bf16', true, 'bf16'), undefined);
  assert.equal(trtAdapterWarning('models/onnx/dit-fp8', false, 'fp32'), undefined,
    'no warning when no adapter is selected');
  assert.match(trtAdapterWarning('models/onnx/dit-fp8', true) ?? '', /only.*bf16 I\/O/,
    'unknown dtype still warns before the first engine load');
  assert.equal(trtAdapterWarning('dit-q8-0.gguf', true, 'fp32'), undefined,
    'GGUF DiT is not the TRT path');
});

test('TRT model and adapter detection cover ONNX paths and adapter fields', () => {
  assert.equal(isTrtDitModel('models/onnx/dit-fp8'), true);
  assert.equal(isTrtDitModel('dir\\dit_fp8.onnx'), true);
  assert.equal(isTrtDitModel('dit-q8-0.gguf'), false);
  assert.equal(hasAceAdapter({ adapter: 'foo.gguf' }), true);
  assert.equal(hasAceAdapter({ loraPath: 'foo.safetensors' }), true);
  assert.equal(hasAceAdapter({ adapters: [{ name: 'a', scale: 1 }] }), true);
  assert.equal(hasAceAdapter({ adapter: '  ', adapters: [] }), false);
});

test('admission keeps the TRT warning beside the fit verdict', () => {
  const r = aceAdmission(
    { dit: 'models/onnx/dit-fp8' },
    { modelBytes: () => 4 * GiB, availableBytes: memory(20 * GiB), reserveBytes: 2 * GiB,
      warning: 'TensorRT DiT I/O is fp32, not bf16: LoRA adapters will be skipped for this render.' },
  );
  assert.equal(r.verdict, 'fits');
  assert.match(r.warning ?? '', /fp32.*skipped/);
});
