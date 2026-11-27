// catalogue.ts — what the server offers a shell to pick from: Lua plugins, VST plugins and the
// active chain, adapter files, and vocal languages. Read-only lists; the chosen values travel
// as parameters (params.set) or in an intent.

import { useMemo } from 'react';
import { useQuery } from '@tanstack/react-query';
import { adapterScanOptions, lmAdaptersOptions, pluginsOptions, vstChainOptions, vstScanOptions } from '../queries/global-models/options';
import { VOCAL_LANGUAGES } from '../constants/languages';
import type { PluginInfo } from '../types/pluginTypes';
import type { SkinAdapterFile, SkinOption, SkinPlugin, SkinPlugins, SkinVstChainEntry, SkinVstPlugin } from './types';

const NONE: readonly never[] = [];

const plugin = (p: PluginInfo): SkinPlugin => ({
  name: p.name, display: p.display, description: p.description ?? '',
  params: p.params.map(x => ({ key: x.key, type: x.type, label: x.label, default: x.default, min: x.min, max: x.max, step: x.step, options: x.options })),
});

/** The Lua plugins the engine loaded: solvers, schedulers, guidance and post-process. */
export function usePlugins(): SkinPlugins | undefined {
  const q = useQuery(pluginsOptions());
  return useMemo(() => q.data && ({
    solvers: q.data.solvers.map(plugin), schedulers: q.data.schedulers.map(plugin),
    guidance: q.data.guidance.map(plugin), postprocess: (q.data.postprocess ?? []).map(plugin),
  }), [q.data]);
}

/** The installed VST3 plugins. */
export function useVstPlugins(): readonly SkinVstPlugin[] {
  const q = useQuery(vstScanOptions());
  return useMemo(() => q.data?.plugins.map(p => ({ uid: p.uid, name: p.name, vendor: p.vendor, path: p.path })) ?? NONE, [q.data]);
}

/** The active VST chain, in order. */
export function useVstChain(): readonly SkinVstChainEntry[] {
  const q = useQuery(vstChainOptions());
  return useMemo(() => q.data?.plugins.map(p => ({ uid: p.uid, name: p.name, vendor: p.vendor, path: p.path, enabled: p.enabled })) ?? NONE, [q.data]);
}

/** Adapter files: `target: 'dit'` scans `folder` (the adapter folder from the parameters) for
 *  .safetensors; `target: 'lm'` lists the planner-LM adapters, `folder` narrowing the scan. */
export function useAdapterFiles(target: 'dit' | 'lm', folder = ''): { files: readonly SkinAdapterFile[]; loading: boolean } {
  const dit = useQuery({ ...adapterScanOptions(folder), enabled: target === 'dit' && !!folder });
  const lm = useQuery({ ...lmAdaptersOptions(folder), enabled: target === 'lm' });
  const files = useMemo<readonly SkinAdapterFile[]>(() => target === 'dit'
    ? dit.data?.files.map(f => ({ name: f.name, path: f.path, size: f.size, target: 'dit', kind: 'safetensors', trigger: f.trigger ?? '' })) ?? NONE
    : lm.data?.adapters.map(f => ({ name: f.name, path: f.path, size: f.size, target: 'lm', kind: f.kind, trigger: f.trigger })) ?? NONE,
  [target, dit.data, lm.data]);
  return { files, loading: target === 'dit' ? dit.isLoading : lm.isLoading };
}

const VOCAL: readonly SkinOption[] = VOCAL_LANGUAGES.map(l => ({ value: l.value, label: l.label }));

/** The vocal languages a render can sing in (the `vocalLanguage` content field). */
export const vocalLanguages = (): readonly SkinOption[] => VOCAL;
