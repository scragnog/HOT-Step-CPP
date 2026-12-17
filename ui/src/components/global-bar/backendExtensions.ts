// backendExtensions.ts — reading a backend's declared knobs: the ones belonging
// to one group, and the compact summary a cluster badge shows. Split out of
// BackendExtensionControls.tsx so that file exports components only
// (react-refresh/only-export-components).

import { useGlobalParamsSlice } from '@/stores/globalParamsStore';
import { useCapabilities } from '@/hooks/useCapabilities';
import type { BackendExtensionGroup, BackendExtensionParam } from '@/stores/backendStore';

/** The declared knobs belonging to one cluster. An untagged param is a
 *  'generation' param — that is where every knob lived before groups. */
export function useBackendExtensions(group: BackendExtensionGroup): BackendExtensionParam[] {
  const { capabilities } = useCapabilities();
  return (capabilities?.extensions ?? []).filter((p) => (p.group ?? 'generation') === group);
}

/** Compact "Label: value" list for a cluster's badge. Only knobs that are
 *  actually set are worth the width, so a param sitting on its declared
 *  default is skipped — a badge that always reads the same tells you nothing. */
const EXTENSION_SUMMARY_KEYS = ['backendParams'] as const;

export const useBackendExtensionSummary = (group: BackendExtensionGroup): string[] => {
  const { backendParams } = useGlobalParamsSlice(EXTENSION_SUMMARY_KEYS);
  const params = useBackendExtensions(group);
  const parts: string[] = [];
  for (const p of params) {
    const v = backendParams?.[p.key];
    if (v === undefined || v === null || v === '' || v === p.default) continue;
    parts.push(`${p.label}: ${typeof v === 'boolean' ? (v ? 'on' : 'off') : v}`);
  }
  return parts;
};
