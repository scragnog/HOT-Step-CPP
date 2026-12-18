// AdapterFolder.tsx — advanced mode's folder input, scan button, and the list of
// files the scan found.
//
// Clicking a scanned file toggles it in the stack; the scan is a one-shot
// command, so the list is a picker, not a live feed.
import React from 'react';
import { useTranslation } from 'react-i18next';
import { Circle, FolderOpen, Search } from 'lucide-react';
import { formatBytes } from '@/utils/format/format';
import type { AdapterFile } from '@/types';

export interface AdapterFolderProps {
  folder: string;
  onFolder: (folder: string) => void;
  onScan: () => void;
  onBrowse: () => void;
  scanning: boolean;
  scanError: string | null;
  files: AdapterFile[];
  /** Paths already in the stack, so the list can show them as active. */
  activePaths: readonly string[];
  onToggleFile: (path: string) => void;
}

export const AdapterFolder: React.FC<AdapterFolderProps> = ({
  folder,
  onFolder,
  onScan,
  onBrowse,
  scanning,
  scanError,
  files,
  activePaths,
  onToggleFile,
}) => {
  const { t } = useTranslation();

  return (
    <>
      <div>
        <label className="block text-xs font-medium text-zinc-500 uppercase tracking-wider mb-1.5">
          {t('adapter.adapterFolder')}
        </label>
        <div className="flex gap-2">
          <input
            type="text"
            value={folder}
            onChange={(e) => onFolder(e.target.value)}
            placeholder="Path to folder with adapters..."
            className="flex-1 px-3 py-2 rounded-xl bg-zinc-100 dark:bg-zinc-800 border border-zinc-300 dark:border-white/10 text-sm text-zinc-800 dark:text-zinc-200 placeholder-zinc-400 dark:placeholder-zinc-600 focus:border-pink-500/50 focus:ring-1 focus:ring-pink-500/20 outline-none transition-colors font-mono text-xs"
          />
          <button
            onClick={onScan}
            disabled={!folder || scanning}
            className="px-3 py-2 rounded-xl bg-zinc-100 dark:bg-zinc-800 border border-zinc-300 dark:border-white/10 text-zinc-600 dark:text-zinc-400 hover:text-zinc-800 dark:hover:text-zinc-200 hover:bg-zinc-300 dark:hover:bg-zinc-700 transition-colors disabled:opacity-30 disabled:cursor-not-allowed"
            aria-label={t('adapter.scanFolder')} data-tooltip={t('adapter.scanFolder')}
          >
            <Search size={14} className={scanning ? 'animate-spin' : ''} />
          </button>
          <button
            onClick={onBrowse}
            className="px-3 py-2 rounded-xl bg-zinc-100 dark:bg-zinc-800 border border-zinc-300 dark:border-white/10 text-zinc-600 dark:text-zinc-400 hover:text-zinc-800 dark:hover:text-zinc-200 hover:bg-zinc-300 dark:hover:bg-zinc-700 transition-colors"
            aria-label={t('adapter.browseFolder')} data-tooltip={t('adapter.browseFolder')}
          >
            <FolderOpen size={14} />
          </button>
        </div>
      </div>

      {scanError && <div className="text-xs text-amber-400/70 px-1">{scanError}</div>}

      {files.length > 0 && !scanError && (
        <div
          className="rounded-xl bg-zinc-50/80 dark:bg-zinc-900/50 border border-zinc-200 dark:border-white/5 overflow-hidden"
          style={{ maxHeight: '200px', overflowY: 'auto' }}
        >
          {files.map((file) => {
            const isActive = activePaths.includes(file.path);
            return (
              <button
                key={file.path}
                onClick={() => onToggleFile(file.path)}
                className={`w-full flex items-center gap-2 px-3 py-2 text-left transition-colors ${
                  isActive
                    ? 'bg-emerald-500/10 border-l-2 border-emerald-500'
                    : 'hover:bg-white/5 border-l-2 border-transparent'
                }`}
              >
                {isActive ? (
                  <Circle size={8} fill="currentColor" className="text-emerald-500 flex-shrink-0" />
                ) : (
                  <Circle size={8} className="text-zinc-600 flex-shrink-0" />
                )}
                <span
                  className={`text-xs truncate flex-1 ${isActive ? 'text-emerald-400 font-medium' : 'text-zinc-600 dark:text-zinc-400'}`}
                >
                  {file.name}
                </span>
                <span className="text-zinc-600 flex-shrink-0" style={{ fontSize: '10px' }}>
                  {formatBytes(file.size)}
                </span>
              </button>
            );
          })}
        </div>
      )}
    </>
  );
};
