// Puts the engine settings a cover was rendered with back on the global bar
// when it is reopened. `saved` is the song's generation_params, so only what
// that engine was sent comes back; the studio's own fields travel in the draft.
import { applySongEngineParams, createYue2AdapterSelection, createYue2Replay } from '@/components/create/createContent';
import { setBackendParamsFor, useGlobalParamsStore } from '@/stores/globalParamsStore';
import { useBackendStore } from '@/stores/backendStore';

const PREFIX: Record<string, string> = { 'minimax-m3': 'mm3', flash: 'flash', heartmula: 'heartmula' };
/** Keys a render sets for itself: never a global setting. */
const PER_RENDER = new Set(['yue2Abc', 'yue2NoiseSeed', 'yue2Prepare', 'yue2FlashCodes', 'yue2Pick', 'yue2ScoreOrigin',
  'yue2CfgScale', 'yue2LyricSchedule', 'yue2Cot', 'yue2InstrumentalMode', 'yue2BatchSize', 'yue2Variations', 'yue2CoverDrift',
  'mm3Takes', 'mm3ArSeed', 'mm3PlankPath', 'mm3HiddensPath', 'mm3SaveHiddens']);
const HEARTMULA_MODELS = { variant: 'heartmulaVariant', global: 'heartmulaGlobalModel', local: 'heartmulaLocalModel',
  flow: 'heartmulaFlowModel', scalar_decoder: 'heartmulaScalarDecoderModel', lmAdapter: 'heartmulaAdapter' };

export function applyReopenedEngine(saved: Record<string, any>, backendId: string): void {
  const gp = useGlobalParamsStore.getState();
  applySongEngineParams(saved, gp, backendId === 'yue2');
  // The seed this song was drawn with, not another random one.
  if (saved.seed !== undefined && String(saved.seed) !== '-1') gp.setRandomSeed(false);

  if (backendId === 'ace') {
    // A render without an adapter clears the one picked now.
    const stack = Array.isArray(saved.loraStack) ? saved.loraStack : [];
    gp.setAdvancedAdapters(stack.length > 1);
    if (stack.length > 1) { gp.setAdapterStack(stack); gp.setAdapterStackMode('sum'); }
    gp.setAdapter(saved.loraPath || '');
    gp.setTimbreReference(saved.timbreReference === true);
    gp.setTimbreAudioPath(typeof saved.timbreReference === 'string' ? saved.timbreReference : '');
    return;
  }

  const models = useBackendStore.getState();
  if (backendId === 'yue2') {
    const adapters = createYue2AdapterSelection(saved);
    if (adapters) void models.selectModels(adapters, 'yue2');
  }
  if (backendId === 'heartmula') {
    const picked = Object.fromEntries(Object.entries(HEARTMULA_MODELS)
      .filter(([, key]) => typeof saved[key] === 'string').map(([slot, key]) => [slot, saved[key] as string]));
    if (Object.keys(picked).length) void models.selectModels(picked, 'heartmula');
  }

  const declared = new Set((models.capabilities[backendId]?.extensions ?? []).map(e => e.key));
  const wanted = backendId === 'yue2' ? Object.entries(createYue2Replay(saved).shared)
    : Object.entries(saved).filter(([key]) => !!PREFIX[backendId] && key.startsWith(PREFIX[backendId])
      && (declared.has(key) || key.includes('Adapter')));
  const knobs = Object.fromEntries(wanted.filter(([key, value]) => !PER_RENDER.has(key)
    && ['number', 'string', 'boolean'].includes(typeof value)));
  // getGlobalParams leaves the MM3 adapter keys out of a render that had none.
  if (backendId === 'minimax-m3') knobs.mm3LmAdapter = saved.mm3LmAdapter ?? '';
  setBackendParamsFor(backendId, knobs);
}
