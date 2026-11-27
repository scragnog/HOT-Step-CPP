import assert from 'node:assert/strict';
import test from 'node:test';
import { register } from 'node:module';

register('data:text/javascript,' + encodeURIComponent(
  `export async function load(url, ctx, next) {
    if (url.endsWith('/skin-api/index.ts')) return { format: 'module', source: 'export const params = {}; export const useBackendModels = () => {}; export const useParam = () => {}; export const useVram = () => {}', shortCircuit: true };
    if (url.endsWith('/app/store/desk.ts')) return { format: 'module', source: 'export const useDesk = {}', shortCircuit: true };
    return next(url, ctx);
  }`));
const { heartmulaSnapshot } = await import('./models');

test('HeartMuLa captures every selection, including an empty adapter', () => {
  const selection = { variant: '3B', global: 'Q8', local: 'F16', flow: 'Q4', scalar_decoder: 'F16', lmAdapter: 'adapter.gguf' };
  const captured = heartmulaSnapshot(selection);
  selection.lmAdapter = '';
  selection.global = 'Q4';
  assert.deepEqual(captured, {
    heartmulaVariant: '3B', heartmulaGlobalModel: 'Q8', heartmulaLocalModel: 'F16',
    heartmulaFlowModel: 'Q4', heartmulaScalarDecoderModel: 'F16', heartmulaAdapter: 'adapter.gguf',
  });
  assert.equal(heartmulaSnapshot(selection).heartmulaAdapter, '');
  assert.equal(heartmulaSnapshot({}).heartmulaScalarDecoderModel, '');
});
