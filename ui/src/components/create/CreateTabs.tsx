// CreateTabs.tsx — Custom-Gen's tab row.
//
// Split out of CreateBuildTab so the row stays in the entry chunk: the Build
// tab body imports Cover Studio's Yue2 build modules, which carry abcjs, and a
// one-shot user should not download any of that.

import React, { useEffect } from 'react';
import { useBackendStore } from '@/stores/backendStore';
import { useGlobalParamsStore } from '@/stores/globalParamsStore';
import { YUE2_BACKEND_ID } from '@/utils/lyrics/yue2CaptionSource';

/** Why Build by section is unavailable on this backend or setting, or ''. */
function useBuildTabBlock(): string {
  const backend = useBackendStore((s) => s.activeBackendId);
  const cot = useGlobalParamsStore((s) => s.backendParams?.yue2Cot ?? 'full');
  if (backend !== YUE2_BACKEND_ID) return 'Build by section needs the YuE2 backend.';
  if (cot === 'off')
    return 'Build by section needs Chain of Thought on (melody or full): it builds on a planned score.';
  return '';
}

/** The studio's tab row. Falls back to One-shot when Build is unavailable. */
export const CreateTabs: React.FC<{
  tab: 'oneshot' | 'build';
  onTab: (tab: 'oneshot' | 'build') => void;
}> = ({ tab, onTab }) => {
  const block = useBuildTabBlock();
  useEffect(() => {
    if (block && tab === 'build') onTab('oneshot');
  }, [block, tab, onTab]);
  const button = (id: 'oneshot' | 'build', label: string, disabled = false, title?: string) => (
    <button
      type="button"
      role="tab"
      aria-selected={tab === id}
      disabled={disabled}
      data-tooltip={title}
      onClick={() => onTab(id)}
      className={`px-4 py-2 text-sm font-semibold border-b-2 transition-colors disabled:opacity-40 disabled:cursor-not-allowed ${
        tab === id
          ? 'border-pink-500 text-zinc-900 dark:text-white'
          : 'border-transparent text-zinc-500 hover:text-zinc-800 dark:hover:text-zinc-200'
      }`}
    >
      {label}
    </button>
  );
  return (
    <div
      role="tablist"
      aria-label="Custom-Gen"
      className="flex flex-shrink-0 items-center gap-1 border-b border-zinc-200 dark:border-white/5 px-3"
    >
      {button('oneshot', 'One-shot')}
      {button('build', 'Build by section', !!block, block || undefined)}
    </div>
  );
};
