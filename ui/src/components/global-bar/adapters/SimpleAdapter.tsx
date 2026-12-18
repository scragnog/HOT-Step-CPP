// SimpleAdapter.tsx — simple mode: one path, the file browser, and what was
// picked.
//
// The trigger-word chip appears only when the setting asks for filename-derived
// triggers, so the user can see the token the caption will carry.
import React from 'react';
import { useTranslation } from 'react-i18next';
import { Circle, FolderOpen, Tag, X } from 'lucide-react';

export interface SimpleAdapterProps {
  path: string;
  filename: string;
  triggerWord: string;
  /** From settings: whether triggers are derived from the filename at all. */
  triggerUseFilename: boolean;
  /** From settings: where the trigger goes in the caption. */
  triggerPlacement: string;
  onPath: (path: string) => void;
  onBrowse: () => void;
  onClear: () => void;
}

export const SimpleAdapter: React.FC<SimpleAdapterProps> = ({
  path,
  filename,
  triggerWord,
  triggerUseFilename,
  triggerPlacement,
  onPath,
  onBrowse,
  onClear,
}) => {
  const { t } = useTranslation();

  return (
    <>
      <div>
        <label className="block text-xs font-medium text-zinc-500 uppercase tracking-wider mb-1.5">
          {t('adapter.adapterPath')}
        </label>
        <div className="flex gap-2">
          <input
            type="text"
            value={path}
            onChange={(e) => onPath(e.target.value)}
            placeholder="Path to .safetensors file..."
            className="flex-1 px-3 py-2 rounded-xl bg-zinc-100 dark:bg-zinc-800 border border-zinc-300 dark:border-white/10 text-sm text-zinc-800 dark:text-zinc-200 placeholder-zinc-400 dark:placeholder-zinc-600 focus:border-pink-500/50 focus:ring-1 focus:ring-pink-500/20 outline-none transition-colors font-mono text-xs"
          />
          <button
            onClick={onBrowse}
            className="px-3 py-2 rounded-xl bg-zinc-100 dark:bg-zinc-800 border border-zinc-300 dark:border-white/10 text-zinc-600 dark:text-zinc-400 hover:text-zinc-800 dark:hover:text-zinc-200 hover:bg-zinc-300 dark:hover:bg-zinc-700 transition-colors"
            aria-label={t('adapter.browseFile')} data-tooltip={t('adapter.browseFile')}
          >
            <FolderOpen size={14} />
          </button>
        </div>
      </div>

      {path && (
        <div className="flex items-center gap-2 px-3 py-2 rounded-xl bg-emerald-500/10 border border-emerald-500/20">
          <Circle size={8} fill="currentColor" className="text-emerald-500 flex-shrink-0" />
          <span className="text-xs text-emerald-400 font-medium truncate flex-1" data-tooltip={path}>
            {filename}
          </span>
          <button
            onClick={onClear}
            className="text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300 transition-colors flex-shrink-0"
            aria-label={t('adapter.clearAdapter')} data-tooltip={t('adapter.clearAdapter')}
          >
            <X size={12} />
          </button>
        </div>
      )}

      {path && triggerUseFilename && triggerWord && (
        <div className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-pink-500/10 border border-pink-500/20">
          <Tag size={10} className="text-pink-400 flex-shrink-0" />
          <span className="text-[10px] text-pink-400 font-medium">{triggerWord}</span>
          <span className="text-[10px] text-zinc-500">({triggerPlacement})</span>
        </div>
      )}
    </>
  );
};
