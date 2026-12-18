// options.ts — the solver / scheduler / guidance option lists, built once.
//
// `SamplerPluginControls` (MM3) and `Sa3SamplerControls` render the same three
// pickers over the same plugin registry, and each used to build its own option
// arrays. The parts that must agree — the native row first, solvers grouped
// 1-NFE then multi-NFE, owns-loop filtered where the backend cannot dispatch
// them — live here now; only the wording stays per panel.
//

import type { PluginInfo } from '@/types/pluginTypes';

/** One row of a `StyledSelect`'s option list. */
export interface SamplerOption {
  value: string;
  label: string;
  hint?: string;
}

/** The empty value every picker uses for the backend's own implementation. */
export const NATIVE_SAMPLER = '';

export interface SolverOptionLayout {
  /** How the NFE count is shown: a hint chip beside the label (SA3) or baked
   *  into the label itself (MM3). */
  nfe: 'hint' | 'suffix';
  /** Owns-loop solvers drive their own iteration and bypass a backend's
   *  per-step blend. Leave them out unless the backend declares it can
   *  dispatch them. */
  allowOwnsLoop?: boolean;
}

const nfeOf = (solver: PluginInfo): number => solver.nfe ?? 1;

/** Native first, then 1-NFE solvers, then multi-NFE ones. */
export function solverOptions(
  nativeLabel: string,
  solvers: PluginInfo[],
  layout: SolverOptionLayout,
): SamplerOption[] {
  const usable = layout.allowOwnsLoop ? solvers : solvers.filter((s) => !s.owns_loop);
  return [
    { value: NATIVE_SAMPLER, label: nativeLabel },
    ...usable
      .filter((s) => nfeOf(s) === 1)
      .map((s) =>
        layout.nfe === 'hint'
          ? { value: s.name, label: s.display, hint: '1 NFE' }
          : { value: s.name, label: s.display },
      ),
    ...usable
      .filter((s) => nfeOf(s) > 1)
      .map((s) =>
        layout.nfe === 'hint'
          ? { value: s.name, label: s.display, hint: `${nfeOf(s)} NFE` }
          : {
              value: s.name,
              label: `${s.display} (${nfeOf(s)} NFE)`,
              hint: 'Multi-evaluation: extra forward passes per step.',
            },
      ),
  ];
}

/** Native first, then every registered scheduler. */
export function schedulerOptions(
  nativeLabel: string,
  schedulers: PluginInfo[],
): SamplerOption[] {
  return [
    { value: NATIVE_SAMPLER, label: nativeLabel },
    ...schedulers.map((s) => ({ value: s.name, label: s.display })),
  ];
}

/** Native first, then every registered guidance mode. */
export function guidanceOptions(nativeLabel: string, guidance: PluginInfo[]): SamplerOption[] {
  return [
    { value: NATIVE_SAMPLER, label: nativeLabel },
    ...guidance.map((g) => ({ value: g.name, label: g.display })),
  ];
}
