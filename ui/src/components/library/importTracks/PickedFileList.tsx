// PickedFileList.tsx — the files queued for this import, with their sizes and a
// remove button each.
//
// Split out of `ImportTracksModal.tsx`. Nothing here decides anything: the list
// and the removal callback come from the modal, which owns the queue.

import React from 'react';
import { useTranslation } from 'react-i18next';
import { Trash2 } from 'lucide-react';

import { formatBytes } from '@/utils/format/format';

export type PickedFileListProps = {
  files: File[];
  /** A job is running: rows stay put and cannot be removed. */
  busy: boolean;
  onRemove: (index: number) => void;
};

export const PickedFileList: React.FC<PickedFileListProps> = ({ files, busy, onRemove }) => {
  const { t } = useTranslation();
  if (files.length === 0) return null;

  return (
    <div className="max-h-44 overflow-y-auto rounded-xl border border-zinc-200 dark:border-white/10 divide-y divide-zinc-200 dark:divide-white/5">
      {files.map((f, i) => (
        <div key={`${f.name}:${f.size}:${i}`} className="flex items-center gap-2 px-3 py-2">
          <span className="flex-1 min-w-0 truncate text-xs text-zinc-700 dark:text-zinc-300">
            {f.name}
          </span>
          <span className="text-[10px] text-zinc-500 flex-shrink-0">{formatBytes(f.size)}</span>
          <button
            onClick={() => onRemove(i)}
            disabled={busy}
            className="p-1 rounded text-zinc-500 hover:text-red-400 hover:bg-red-500/10 transition-colors disabled:opacity-30"
            aria-label={t('library.importRemove', 'Remove')} data-tooltip={t('library.importRemove', 'Remove')}
          >
            <Trash2 size={12} />
          </button>
        </div>
      ))}
    </div>
  );
};
