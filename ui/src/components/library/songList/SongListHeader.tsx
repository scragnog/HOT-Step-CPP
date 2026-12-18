// SongListHeader.tsx — the library header: title, count, import, view mode and
// the selection toggle.
//
// Split out of SongList so that file keeps only the state that crosses its
// seams (docs/dev/frontend-architecture.md, tier two). Everything here is
// presentational: every callback arrives from the shell, including the chosen
// view mode, because the rows below read it.

import React from 'react';
import { LayoutGrid, List as ListIcon, Table2, Upload, X } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { plural } from '@/utils/format/plural';
import { openImportTracks } from '../importTracks';

/** The three ways the library can be laid out. */
export type SongListViewMode = 'list' | 'grid' | 'table';

const VIEW_MODES = [
  ['grid', LayoutGrid],
  ['list', ListIcon],
  ['table', Table2],
] as const;

export interface SongListHeaderProps {
  /** The heading text. Not named `title`: that attribute is fenced by the debt
   *  budget, and a React prop with the same name reads as one. */
  heading: string;
  /** Rows in the current filter. */
  count: number;
  /** Rows before filtering, shown beside `count` only while a filter is on. */
  total?: number;
  showImport: boolean;
  viewMode: SongListViewMode;
  onViewMode: (mode: SongListViewMode) => void;
  selectionMode: boolean;
  onEnterSelection: () => void;
  onExitSelection: () => void;
}

export const SongListHeader: React.FC<SongListHeaderProps> = ({
  heading,
  count,
  total,
  showImport,
  viewMode,
  onViewMode,
  selectionMode,
  onEnterSelection,
  onExitSelection,
}) => {
  const { t } = useTranslation();

  return (
    <div className="flex flex-wrap items-center justify-between gap-2 mb-3 min-w-0">
      <h3 className="text-lg font-bold text-white truncate min-w-0">{heading}</h3>
      <div className="flex flex-wrap items-center gap-2 min-w-0">
        <span className="text-xs text-zinc-500 font-medium">
          {count}
          {total !== undefined ? ` / ${total}` : ''} {plural(count, 'song')}
        </span>

        {showImport && (
          <button
            onClick={openImportTracks}
            className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-semibold bg-pink-500/10 border border-pink-500/20 text-pink-700 dark:text-pink-400 hover:bg-pink-500/20 transition-colors"
            data-tooltip={t(
              'library.importTooltip',
              'Add audio files you already have — they can be post-processed like any render',
            )}
          >
            <Upload size={13} />
            {t('library.import', 'Upload into Library')}
          </button>
        )}

        {/* View mode toggle */}
        <div className="flex items-center rounded-lg border border-zinc-200 dark:border-white/10 overflow-hidden">
          {VIEW_MODES.map(([mode, Icon]) => (
            <button
              key={mode}
              onClick={() => onViewMode(mode)}
              className={`p-1.5 transition-colors ${
                viewMode === mode
                  ? 'bg-pink-500/20 text-pink-400'
                  : 'text-zinc-500 hover:text-zinc-300 hover:bg-white/5'
              }`}
              aria-label={mode.charAt(0).toUpperCase() + mode.slice(1) + ' view'} data-tooltip={mode.charAt(0).toUpperCase() + mode.slice(1) + ' view'}
            >
              <Icon size={14} />
            </button>
          ))}
        </div>

        {!selectionMode ? (
          <button
            onClick={onEnterSelection}
            className="text-xs text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300 px-2 py-1 rounded-lg hover:bg-white/5 transition-colors"
            data-tooltip={t('library.selectTracks')}
          >
            {t('library.select')}
          </button>
        ) : (
          <button
            onClick={onExitSelection}
            className="text-xs text-zinc-600 dark:text-zinc-400 hover:text-white px-2 py-1 rounded-lg hover:bg-white/5 transition-colors"
          >
            <X size={14} />
          </button>
        )}
      </div>
    </div>
  );
};
