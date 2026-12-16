// Shared Lua pickers for backends with their own Generation dropdown.

import React from 'react';
import { useShallow } from 'zustand/react/shallow';
import { useGlobalParamsStore } from '@/stores/globalParamsStore';
import { usePluginRegistry } from '@/hooks/usePluginRegistry';
import { useCapabilities } from '@/hooks/useCapabilities';
import { PluginControls } from './PluginControls';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { GLOBAL_PARAM_DEFAULTS } from '@/stores/globalParamsStore';
import { isPresent } from '@/utils/guards';

const NATIVE = '';

// This picker cluster lives inside BarSection's dropdown panel, which already
// carries data-hovercard-boundary — no need to add it here.
const ACCENT = 'sky';

export const SamplerPluginControls: React.FC = () => {
  const gp = useGlobalParamsStore(useShallow(s => ({
    guidanceMode: s.guidanceMode, inferMethod: s.inferMethod, scheduler: s.scheduler,
    pluginParams: s.pluginParams,
    setGuidanceMode: s.setGuidanceMode, setInferMethod: s.setInferMethod, setScheduler: s.setScheduler,
    setPluginParam: s.setPluginParam, resetPluginParams: s.resetPluginParams,
  })));
  const { registry, findSolver, findScheduler, findGuidance } = usePluginRegistry();
  const { capabilities } = useCapabilities();

  const flash = capabilities?.backend === 'flash';
  const allowOwnsLoop = flash || !!(capabilities?.features as any)?.samplerPluginsOwnsLoop;
  const solvers = (registry.solvers ?? []).filter(s => allowOwnsLoop || !s.owns_loop);
  const schedulers = registry.schedulers ?? [];
  const guidance = registry.guidance ?? [];

  const solverMeta = findSolver(gp.inferMethod);
  const schedMeta = findScheduler(gp.scheduler);
  const guideMeta = findGuidance(gp.guidanceMode);

  // Each picker's hover card is the selected plugin's own description plus any
  // caveat that selection earns.
  const join = (...parts: (string | false | undefined)[]) =>
    parts.filter(isPresent).join(' ') || undefined;

  const nativeSolver = flash ? 'Native (selected above)' : 'Native (Euler)';
  const solverInfo = join(
    solverMeta?.description,
    (solverMeta?.nfe ?? 1) > 1 && 'Multi-evaluation solvers run extra forward passes per step. On this backend the flow stage is already the bulk of the render time, so expect it to scale roughly with NFE.',
  ) ?? 'Decides how each denoising step moves from noise toward audio. Solvers are grouped by network evaluations (NFE) per step: a 2-NFE solver at 20 steps costs about what a 1-NFE solver costs at 40. ' + nativeSolver + ' uses this backend\'s own solver.';

  const schedInfo = schedMeta?.description
    ?? 'Decides where the sampling steps fall across the noise range. Native keeps this backend\'s own default schedule.';

  const guideInfo = guideMeta?.description
    ?? 'Decides how the conditional and unconditional predictions are combined each step, using the Guidance Scale. Native (plain CFG) is classifier-free guidance with no extra shaping.';

  const solverOptions = [
    { value: NATIVE, label: nativeSolver },
    ...solvers
      .filter((s: any) => (s.nfe ?? 1) === 1)
      .map((s: any) => ({ value: s.name as string, label: s.display as string })),
    ...solvers
      .filter((s: any) => (s.nfe ?? 1) > 1)
      .map((s: any) => ({
        value: s.name as string,
        label: `${s.display} (${s.nfe} NFE)`,
        hint: 'Multi-evaluation: extra forward passes per step.',
      })),
  ];

  const schedulerOptions = [
    { value: NATIVE, label: 'Native' },
    ...schedulers.map((s: any) => ({ value: s.name as string, label: s.display as string })),
  ];

  const guidanceOptions = [
    { value: NATIVE, label: 'Native (plain CFG)' },
    ...guidance.map((g: any) => ({ value: g.name as string, label: g.display as string })),
  ];

  return (
    <div className="space-y-3">
      <ParamLabel label="Sampler Plugins" underline={false}
        className="text-[10px] font-semibold text-zinc-500 uppercase tracking-wider"
        info={flash
          ? "Lua solvers and schedules for Flash. Choose Native to use the built-in solver or schedule."
          : "The same solver, scheduler and guidance plugins the ACE-Step backend uses. Choose Native to use this backend's built-in sampling for that stage."} />

      {/* Solver */}
      <div>
        <ParamLabel label="Solver" info={solverInfo} rootClassName="flex mb-1.5"
          className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
          onReset={gp.inferMethod !== GLOBAL_PARAM_DEFAULTS.inferMethod ? () => gp.setInferMethod(GLOBAL_PARAM_DEFAULTS.inferMethod) : undefined} />
        <StyledSelect
          accent={ACCENT}
          value={gp.inferMethod ?? NATIVE}
          onChange={v => gp.setInferMethod(v)}
          options={solverOptions}
          className="w-full"
        />
      </div>

      {solverMeta && solverMeta.params?.length > 0 && (
        <PluginControls
          pluginName={solverMeta.name}
          displayName={solverMeta.display}
          accent={solverMeta.accent}
          params={solverMeta.params}
          values={gp.pluginParams}
          onChange={gp.setPluginParam}
          onReset={() => gp.resetPluginParams(solverMeta.name)}
        />
      )}

      {/* Scheduler */}
      <div>
        <ParamLabel label="Schedule" info={schedInfo} rootClassName="flex mb-1.5"
          className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
          onReset={gp.scheduler !== GLOBAL_PARAM_DEFAULTS.scheduler ? () => gp.setScheduler(GLOBAL_PARAM_DEFAULTS.scheduler) : undefined} />
        <StyledSelect
          accent={ACCENT}
          value={gp.scheduler ?? NATIVE}
          onChange={v => gp.setScheduler(v)}
          options={schedulerOptions}
          className="w-full"
        />
      </div>

      {schedMeta && schedMeta.params?.length > 0 && (
        <PluginControls
          pluginName={schedMeta.name}
          displayName={schedMeta.display}
          accent={schedMeta.accent}
          params={schedMeta.params}
          values={gp.pluginParams}
          onChange={gp.setPluginParam}
          onReset={() => gp.resetPluginParams(schedMeta.name)}
        />
      )}

      {!flash && (
        <>
          <div>
            <ParamLabel label="Guidance" info={guideInfo} rootClassName="flex mb-1.5"
              className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
              onReset={gp.guidanceMode !== GLOBAL_PARAM_DEFAULTS.guidanceMode ? () => gp.setGuidanceMode(GLOBAL_PARAM_DEFAULTS.guidanceMode) : undefined} />
            <StyledSelect
              accent={ACCENT}
              value={gp.guidanceMode ?? NATIVE}
              onChange={v => gp.setGuidanceMode(v)}
              options={guidanceOptions}
              className="w-full"
            />
          </div>

          {guideMeta && guideMeta.params?.length > 0 && (
            <PluginControls
              pluginName={guideMeta.name}
              displayName={guideMeta.display}
              accent={guideMeta.accent}
              params={guideMeta.params}
              values={gp.pluginParams}
              onChange={gp.setPluginParam}
              onReset={() => gp.resetPluginParams(guideMeta.name)}
            />
          )}
        </>
      )}
    </div>
  );
};
