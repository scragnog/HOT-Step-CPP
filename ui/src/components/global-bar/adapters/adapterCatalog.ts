// adapterCatalog.ts — the adapter panel's static tables and the store fields it
// edits.
//
// The group table describes the six layer classes the engine can scale
// independently; `GROUP_DEFAULTS` is the reset point the panel compares against
// to show its "modified" dot.
import { baseName } from '@/utils/paths/baseName';

export const GROUP_INFO = [
  {
    key: 'self_attn' as const,
    label: 'Self-Attn',
    help: 'How audio frames relate to each other over time',
  },
  {
    key: 'cross_attn' as const,
    label: 'Cross-Attn',
    help: 'How strongly your text prompt shapes the output',
  },
  { key: 'mlp' as const, label: 'MLP', help: 'Timbre, tonal texture, and sonic character' },
  {
    key: 'cond_embed' as const,
    label: 'Conditioning',
    help: 'How the adapter reshapes text/style interpretation',
  },
  {
    key: 'time_embed' as const,
    label: 'Timestep',
    help: 'How the adapter modifies noise-schedule understanding (0 = skip)',
  },
  {
    key: 'proj_in' as const,
    label: 'Proj-In',
    help: 'Input patchification layer — how latent tokens enter the model (0 = skip)',
  },
];

export const GROUP_DEFAULTS: Record<string, number> = {
  self_attn: 1.0,
  cross_attn: 1.0,
  mlp: 1.0,
  cond_embed: 1.0,
  time_embed: 0.0,
  proj_in: 0.0,
};

/** The trigger word a stacked adapter contributes: its filename without the
 *  extension, which is what the server injects into the caption. */
export function deriveTriggerWord(adapterPath: string): string {
  if (!adapterPath) return '';
  const filename = baseName(adapterPath);
  return filename.replace(/\.safetensors$/i, '');
}

// Adapter + planner-adapter fields this panel reads. The numeric knobs it
// renders (scale, stack budget, alignment, planner strength, re-base beta) come
// from the descriptor table through `ParamSlider`, so they are not selected
// here — only the fields the panel's own logic needs.
export const ADAPTER_KEYS = [
  'adapter',
  'adapterStack',
  'adapterStackMode',
  'adapterStackBudget',
  'adapterMode',
  'adapterRuntimeQuant',
  'adapterMergeLowVram',
  'adapterGroupScales',
  'rebaseSource',
  'adapterFolder',
  'lmAdapterFolder',
  'lmAdapter',
  'advancedAdapters',
  'noAdapterRender',
  'setAdapter',
  'setAdapterStack',
  'setAdapterStackMode',
  'setAdapterStackBudget',
  'setAdapterMode',
  'setAdapterRuntimeQuant',
  'setAdapterMergeLowVram',
  'setAdapterGroupScales',
  'setRebaseSource',
  'setAdapterFolder',
  'setLmAdapterFolder',
  'setLmAdapter',
  'setAdvancedAdapters',
  'setNoAdapterRender',
  'toggleAdapterInStack',
  'setAdapterStackScale',
  'setAdapterStackWindow',
] as const;

export const ADAPTER_BADGE_KEYS = [
  'adapter',
  'adapterScale',
  'adapterStack',
  'advancedAdapters',
] as const;
