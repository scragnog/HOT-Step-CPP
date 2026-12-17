// SamplerSection.tsx — the solver and scheduler pickers, plus whatever knobs the
// chosen plugin declares and the parameterized schedules' own panels.
//
// The two pickers are registry-backed: the Lua plugins decide which solvers,
// schedulers and guidance modes exist, so each picker falls back to a short
// built-in list while the registry is still loading. Split out of
// GenerationDropdown (items 6 and 72).
import React from 'react';
import { useTranslation } from 'react-i18next';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { usePluginRegistry } from '@/hooks/usePluginRegistry';
import { paramReset, useGlobalParamsSlice } from '@/stores/globalParamsStore';
import { PluginControls } from '../PluginControls';
import { selectClasses } from '../fieldStyles';
import { SchedulerSubControls } from './SchedulerSubControls';

const SAMPLER_KEYS = [
  'inferMethod',
  'setInferMethod',
  'scheduler',
  'setScheduler',
  'pluginParams',
  'setPluginParam',
  'resetPluginParams',
] as const;

export const SamplerSection: React.FC = () => {
  const gp = useGlobalParamsSlice(SAMPLER_KEYS);
  const { t } = useTranslation();
  const { registry, findSolver, findScheduler } = usePluginRegistry();

  // Resolve scheduler dropdown value from the composite string representation
  const schedulerKey = gp.scheduler.startsWith('composite')
    ? 'composite'
    : gp.scheduler.startsWith('beta:')
      ? 'beta'
      : gp.scheduler.startsWith('power:')
        ? 'power'
        : gp.scheduler;

  // Hoisted because a plugin's own description is now the picker label's hover
  // card rather than a paragraph under the <select>, so the label needs the
  // metadata as well as the body.
  const solverMeta = findSolver(gp.inferMethod);
  const schedMeta = registry.schedulers.find((sc) => sc.name === schedulerKey);

  return (
    <>
      {/* Solver */}
      <div>
        <ParamLabel
          label={t('gen.solver')}
          info={solverMeta?.description}
          className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
          rootClassName="flex mb-1.5"
          onReset={paramReset('inferMethod')}
        />
        <StyledSelect
          accent="sky"
          className={selectClasses}
          value={gp.inferMethod}
          onChange={gp.setInferMethod}
          options={
            registry.solvers.length > 0
              ? [
                  ...registry.solvers
                    .filter((s) => (s.nfe ?? 1) === 1)
                    .map((s) => ({ value: s.name, label: s.display })),
                  ...registry.solvers
                    .filter((s) => (s.nfe ?? 1) > 1)
                    .map((s) => ({ value: s.name, label: `${s.display} (${s.nfe} NFE)` })),
                  ...registry.solvers
                    .filter((s) => (s.nfe ?? 1) === 0)
                    .map((s) => ({ value: s.name, label: s.display })),
                ]
              : [
                  /* Fallback while registry is loading */
                  { value: 'euler', label: 'Euler (ODE)' },
                  { value: 'heun', label: 'Heun (2 NFE)' },
                  { value: 'dpm2m', label: 'DPM++ 2M' },
                  { value: 'rk4', label: 'RK4 (4 NFE)' },
                ]
          }
        />
      </div>

      {/* ── Dynamic Solver Controls ── */}
      {(() => {
        const solver = findSolver(gp.inferMethod);
        if (!solver || solver.params.length === 0) return null;
        return (
          <PluginControls
            pluginName={solver.name}
            displayName={solver.display}
            accent={solver.accent}
            params={solver.params}
            values={gp.pluginParams}
            onChange={gp.setPluginParam}
            onReset={() => gp.resetPluginParams(solver.name)}
          />
        );
      })()}

      {/* Scheduler */}
      <div>
        <ParamLabel
          label={t('gen.schedule')}
          info={schedMeta?.description}
          className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
          rootClassName="flex mb-1.5"
          onReset={paramReset('scheduler')}
        />
        <StyledSelect
          accent="sky"
          className={selectClasses}
          value={schedulerKey}
          onChange={(v: string) => {
            if (v === 'beta') gp.setScheduler('beta:0.50:0.70');
            else if (v === 'power') gp.setScheduler('power:2.00');
            else if (v === 'composite') gp.setScheduler('composite:bong_tangent+linear:0.50:0.50');
            else gp.setScheduler(v);
          }}
          options={
            registry.schedulers.length > 0
              ? [
                  ...registry.schedulers.map((s) => ({ value: s.name, label: s.display })),
                  /* Synthetic entries: parameterized schedules handled by the UI */
                  { value: 'beta', label: 'Beta (Custom)' },
                  { value: 'power', label: 'Power' },
                  { value: 'composite', label: 'Composite (2-Stage)' },
                ]
              : [
                  /* Fallback while registry is loading */
                  { value: 'linear', label: 'Linear (Default)' },
                  { value: 'cosine', label: 'Cosine' },
                  { value: 'ddim_uniform', label: 'DDIM Uniform' },
                  { value: 'sgm_uniform', label: 'SGM / Karras' },
                  { value: 'bong_tangent', label: 'Tangent' },
                  { value: 'linear_quadratic', label: 'Linear-Quadratic' },
                  { value: 'composite', label: 'Composite (2-Stage)' },
                ]
          }
        />
      </div>

      {/* ── Dynamic Scheduler Controls ── */}
      {(() => {
        const sched = findScheduler(schedulerKey);
        if (!sched || !sched.params || sched.params.length === 0) return null;
        return (
          <PluginControls
            pluginName={sched.name}
            displayName={sched.display}
            accent={sched.accent}
            params={sched.params}
            values={gp.pluginParams}
            onChange={gp.setPluginParam}
            onReset={() => gp.resetPluginParams(sched.name)}
          />
        );
      })()}

      <SchedulerSubControls />
    </>
  );
};
