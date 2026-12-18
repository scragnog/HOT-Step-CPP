// CollapsibleGroup.tsx — one collapsible group of model rows, with its
// "n/m installed" count and its optional explainer panel.
//
// Split out of `ModelCatalogueTab.tsx`, which defined it inline below the tab it
// belongs to.

import React, { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { ChevronDown, ChevronRight, Info } from 'lucide-react';

import { ModelRow } from '../ModelRow';
import { activeJobFor, type CatalogueRowActions, type ModelGroup } from './grouping';

export const CollapsibleGroup: React.FC<
  CatalogueRowActions & { group: ModelGroup; defaultOpen?: boolean }
> = ({ group, downloadJobs, onDownload, onCancel, onResume, onDelete, defaultOpen = false }) => {
  const { t } = useTranslation();
  const [open, setOpen] = useState(defaultOpen);
  const [showInfo, setShowInfo] = useState(false);
  const installed = group.files.filter((f) => f.installed).length;

  return (
    <div className="rounded-xl border border-zinc-200 dark:border-white/5 bg-zinc-50/80 dark:bg-zinc-900/50 overflow-hidden">
      {/* Group header */}
      <button
        onClick={() => setOpen(!open)}
        className="w-full flex items-center gap-2 px-4 py-3 hover:bg-white/[0.02] transition-colors"
      >
        {open ? (
          <ChevronDown size={14} className="text-zinc-500" />
        ) : (
          <ChevronRight size={14} className="text-zinc-500" />
        )}
        <span className="text-sm font-semibold text-zinc-700 dark:text-zinc-300">{group.name}</span>
        <span className="text-[10px] text-zinc-600 font-mono">
          {installed}/{group.files.length} installed
        </span>
        {group.info && (
          <button
            onClick={(e) => {
              e.stopPropagation();
              setShowInfo(!showInfo);
            }}
            className="ml-auto p-1 rounded-lg hover:bg-white/5 text-zinc-600 hover:text-zinc-600 dark:text-zinc-400 transition-colors"
            aria-label={t('models.aboutCategory')} data-tooltip={t('models.aboutCategory')}
          >
            <Info size={13} />
          </button>
        )}
      </button>

      {/* Info panel */}
      {showInfo && group.info && (
        <div className="px-4 py-2.5 bg-zinc-100/50 dark:bg-zinc-800/50 border-t border-zinc-200 dark:border-white/5 text-xs text-zinc-600 dark:text-zinc-400 leading-relaxed">
          {group.info}
        </div>
      )}

      {/* File list */}
      {open && (
        <div className="px-3 pb-3 space-y-1.5">
          {group.files.map((f) => (
            <ModelRow
              key={f.id}
              file={f}
              downloadJob={activeJobFor(downloadJobs, f.id)}
              onDownload={onDownload}
              onCancel={onCancel}
              onResume={onResume}
              onDelete={onDelete}
            />
          ))}
        </div>
      )}
    </div>
  );
};
