import React from 'react';
import { FolderPlus, Loader2 } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { Toggle } from '@/components/shared/controls/Toggle';
import { DatasetAssetChips } from '../DatasetAssetChips';
import type { DatasetDirMap, FolderRow } from '../batchImportModel';

interface FolderListProps {
  rows: FolderRow[];
  datasetByDir: DatasetDirMap;
  allSelected: boolean;
  selectedRows: FolderRow[];
  selectableCount: number;
  onSetAll: (checked: boolean) => void;
  onToggleRow: (path: string, shift?: boolean) => void;
  onAddFolder: () => void;
  shiftClickRef: React.MutableRefObject<boolean>;
}

export const FolderList: React.FC<FolderListProps> = ({
  rows,
  datasetByDir,
  allSelected,
  selectedRows,
  selectableCount,
  onSetAll,
  onToggleRow,
  onAddFolder,
  shiftClickRef,
}) => {
  const { t } = useTranslation();
  if (rows.length === 0) return null;
  return (
    <div className="flex flex-col gap-1.5">
      <div className="flex items-center justify-between gap-2 flex-wrap">
        <div className="flex items-center gap-2 text-xs font-semibold text-zinc-600 dark:text-zinc-400 select-none">
          <Toggle
            size="sm"
            accent="amber"
            checked={allSelected}
            onChange={() => onSetAll(!allSelected)}
            disabled={selectableCount === 0}
            aria-label={t('trainingStudio.batch.selectAll')}
          />
          {t('trainingStudio.batch.folders', { count: rows.length })}
          <span className="font-normal text-zinc-500">
            ({t('trainingStudio.batch.selectedCount', { count: selectedRows.length })})
          </span>
        </div>
        <div className="flex items-center gap-3">
          <span className="text-[11px] text-zinc-500 hidden sm:inline">
            {t('trainingStudio.batch.shiftHint')}
          </span>
          <button
            onClick={onAddFolder}
            className="flex items-center gap-1 text-[11px] font-semibold text-amber-600 dark:text-amber-400 hover:underline"
          >
            <FolderPlus size={12} /> {t('trainingStudio.batch.addFolder')}
          </button>
        </div>
      </div>
      <div className="rounded-xl border border-zinc-200 dark:border-white/5 divide-y divide-zinc-200 dark:divide-white/5 max-h-64 overflow-y-auto">
        {rows.map((row) => {
          const disabled = row.audioFiles === 0;
          const ds = datasetByDir.get(row.path.toLowerCase());
          return (
            <div
              key={row.path}
              className={`flex flex-col gap-1 px-3 py-2 text-xs select-none ${disabled ? 'opacity-50' : 'hover:bg-black/5 dark:hover:bg-white/5'}`}
            >
              <div className="flex items-center gap-2.5">
                {/* mousedown, not the toggle's own onChange, captures
                      shiftKey: Toggle's onChange carries only the next
                      boolean, so the range-select modifier is read here
                      before the click that fires it. */}
                <span
                  onMouseDown={(e) => {
                    shiftClickRef.current = e.shiftKey;
                  }}
                >
                  <Toggle
                    size="sm"
                    accent="amber"
                    checked={row.checked && !disabled}
                    disabled={disabled}
                    onChange={() => onToggleRow(row.path, shiftClickRef.current)}
                    aria-label={t('trainingStudio.batch.selectFolder', {
                      name: row.name,
                    })}
                  />
                </span>
                <span
                  className="flex-1 min-w-0 truncate text-zinc-700 dark:text-zinc-300 font-medium"
                  data-tooltip={row.path}
                >
                  {row.name}
                </span>
                {row.scanning ? (
                  <Loader2 size={12} className="animate-spin text-zinc-400 flex-shrink-0" />
                ) : row.scanError ? (
                  <span
                    className="text-red-500 flex-shrink-0 truncate max-w-[160px]"
                    data-tooltip={row.scanError}
                  >
                    {row.scanError}
                  </span>
                ) : (
                  <span className="text-zinc-500 flex-shrink-0 tabular-nums">
                    {t('trainingStudio.batch.audioCount', { count: row.audioFiles ?? 0 })}
                  </span>
                )}
                {ds && (
                  <span className="text-[10px] font-semibold px-1.5 py-0.5 rounded-full border text-sky-500 bg-sky-500/10 border-sky-500/20 flex-shrink-0">
                    {t('trainingStudio.batch.alreadyImported')}
                  </span>
                )}
              </div>

              {/* An imported folder already has a pipeline history —
                    show how far it got so a re-run is an informed one. */}
              {ds && (
                <div className="flex items-center gap-2 flex-wrap pl-[26px]">
                  {ds.albumName && (
                    <span
                      className="text-[11px] text-zinc-500 truncate max-w-[220px]"
                      data-tooltip={t('trainingStudio.list.albumTitle')}
                    >
                      {ds.albumName}
                    </span>
                  )}
                  <DatasetAssetChips
                    assets={ds.assets}
                    labeledCount={ds.labeledCount}
                    sampleCount={ds.sampleCount}
                  />
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
};
