// BackendGenerationDropdown.tsx — Generation cluster for backends without the
// ACE plugin system.
//
// ACE's GenerationDropdown is built around the Lua plugin registry (solvers,
// schedulers, guidance) plus a pile of ACE-specific sampler knobs, none of
// which exist for another backend. But "Generation" is not only plugins: the
// SEED lives here, and seed is backend-agnostic — hiding the whole cluster left
// MiniMax-Music3 with no way to change it, so every render of a given prompt
// came back identical (the persisted hs-randomSeed / hs-seed pair was being
// used with no control to reach it).
//
// This renders the parts that are genuinely backend-agnostic:
//   - the shared SeedControl (same component ACE uses)
//   - whatever knobs the backend DECLARES via capabilities().extensions,
//     minus the ones tagged for another cluster
//
// The backend's planner/LM knobs used to pile up in here too, which put its
// sampling controls in a panel called Generation while the LM tab — the place
// an ACE user looks for exactly those — sat hidden. They now declare
// `group: 'lm'` and render in BackendLmDropdown instead.
//
// Nothing here is MM3-specific; a future backend that declares extensions gets
// them rendered without touching this file.

import React from 'react';
import { useShallow } from 'zustand/react/shallow';
import { useGlobalParamsStore } from '@/stores/globalParamsStore';
import { useCapabilities } from '@/hooks/useCapabilities';
import { usePluginRegistry } from '@/hooks/usePluginRegistry';
import { SeedControl } from './SeedControl';
import { SamplerPluginControls } from './SamplerPluginControls';
import { BackendModelsDropdown } from './BackendModelsDropdown';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';

// Flash's DiT knobs, which do nothing once YuE2 renders the music.
const FLASH_DIT_KEYS = ['flashSampler', 'flashSteps', 'flashGuidance', 'samplerPluginsEnabled', 'flashFlowShift', 'flashStream', 'flashRedo'];
import {
  BackendExtensionControls,
  useBackendExtensions,
  useBackendExtensionSummary,
  backendInputClasses as inputClasses,
} from './BackendExtensionControls';

export function generationHiddenKeys(backend: string | undefined, params: Record<string, unknown> | undefined, solver: string): string[] {
  if (backend !== 'flash') return [];
  if (params?.flashRenderer === 'yue2') return FLASH_DIT_KEYS;
  return params?.samplerPluginsEnabled && solver ? ['flashSampler'] : [];
}

export function generationSolverLabel(backend: string | undefined, params: Record<string, unknown> | undefined, solver: string, display: string | undefined): string | undefined {
  return backend === 'flash' && params?.flashRenderer !== 'yue2' && params?.samplerPluginsEnabled && solver
    ? `Solver: ${display || solver}` : undefined;
}

export const BackendGenerationDropdown: React.FC = () => {
  const gp = useGlobalParamsStore(useShallow(s => ({
    backendParams: s.backendParams, inferMethod: s.inferMethod, randomSeed: s.randomSeed, seed: s.seed,
  })));
  const { capabilities } = useCapabilities();

  const extensions = useBackendExtensions('generation');
  const supportsSeed = capabilities?.core?.seed !== false;
  const yue2Renders = capabilities?.backend === 'flash' && gp.backendParams?.flashRenderer === 'yue2';

  return (
    <div className="space-y-3">
      {supportsSeed && (
        <SeedControl
          inputClasses={inputClasses}
          hint="Drives the whole render — the token plan and the flow sampling. Turn Random off to reproduce a take exactly."
        />
      )}

      <BackendExtensionControls group="generation" accentColor="sky"
        hide={generationHiddenKeys(capabilities?.backend, gp.backendParams, gp.inferMethod)} />

      {yue2Renders && (
        <div className="pt-2 border-t border-zinc-300 dark:border-white/10 space-y-3">
          <ParamLabel label="YuE2 renderer"
            info="The YuE2 model and decoder that render Flash's music. These are YuE2 mode's own picks: changing them here changes them there too. ODE steps, solver and scheduler come from YuE2 mode's Generation settings. YuE2 adapters are not used."
            className="text-[10px] font-semibold text-zinc-400 uppercase tracking-wider" />
          <BackendModelsDropdown backendId="yue2" />
        </div>
      )}

      {/* Shared Lua sampler plugins, for a backend that runs them but does not
          render ACE's GenerationDropdown. Two conditions, both necessary: the
          backend must claim the capability, AND the user must have switched on
          the declared `samplerPluginsEnabled` knob above — the picks are shared
          global state, so showing live pickers that are not being sent would be
          a lie in the other direction. */}
      {capabilities?.features?.samplerPlugins && !!gp.backendParams?.samplerPluginsEnabled && !yue2Renders && (
        <div className="pt-2 border-t border-zinc-300 dark:border-white/10">
          <SamplerPluginControls />
        </div>
      )}

      {extensions.length === 0 && !supportsSeed && (
        <p className="text-[11px] text-zinc-500 leading-relaxed">
          The active backend exposes no generation controls.
        </p>
      )}
    </div>
  );
};

/** Summary badge — seed mode plus any declared knob moved off its default. */
export const BackendGenerationBadge: React.FC = () => {
  const gp = useGlobalParamsStore(useShallow(s => ({
    backendParams: s.backendParams, inferMethod: s.inferMethod, randomSeed: s.randomSeed, seed: s.seed,
  })));
  const { capabilities } = useCapabilities();
  const { findSolver } = usePluginRegistry();
  const hidden = generationHiddenKeys(capabilities?.backend, gp.backendParams, gp.inferMethod);
  const changed = useBackendExtensionSummary('generation', hidden);
  const solver = generationSolverLabel(capabilities?.backend, gp.backendParams, gp.inferMethod, findSolver(gp.inferMethod)?.display);
  const parts = [gp.randomSeed ? 'Rnd' : `Seed ${gp.seed}`, ...changed, ...(solver ? [solver] : [])];
  return (
    <span className="text-[10px] text-zinc-500 font-mono truncate">{parts.join(' · ')}</span>
  );
};
