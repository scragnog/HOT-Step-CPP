// SongTable.tsx — The data-dense third view: sortable-looking columns the user
// can resize, reorder by hiding, and freeze actions to the right edge.
//
// The row itself (what goes in each cell) lives in TableRow.tsx; this file owns
// the table chrome: which columns are shown, how wide they are, and the toolbar.

import React, { useCallback, useMemo, useState } from 'react';
import { CheckSquare, Columns3, Square } from 'lucide-react';
import type { Song } from '@/types';
import { useDisguiseMode } from '@/hooks/useDisguiseMode';
import { startDragResize } from '@/utils/dragResize';
import { trackMetadata } from '@/components/details/songFacts';
import { TableRow } from './TableRow';
import {
  BASE_COLS,
  MANDATORY_COLS,
  SELECT_COL,
  SOURCE_COL,
  SPACER_COL,
  colDefaultVisible,
  initialColWidths,
  loadColVisibility,
  saveColVisibility,
  saveColWidths,
  type ColDef,
} from './tableColumns';

export interface SongTableProps {
  songs: Song[];
  currentSongId?: string;
  isPlaying: boolean;
  selectionMode: boolean;
  selectedIds: Set<string>;
  onToggleSelect: (id: string, e?: React.MouseEvent) => void;
  onPlay: (song: Song) => void;
  onSelect?: (song: Song) => void;
  /** The i button: open the Song Details panel for this track. */
  onShowDetails?: (song: Song) => void;
  onDelete: (song: Song) => void;
  onReuse?: (song: Song) => void;
  onDownload?: (song: Song) => void;
  onRename?: (song: Song, newTitle: string) => void;
  onSendToCover?: (song: Song) => void;
  showSourceBadge?: boolean;
  /** Rendered on the right of the Columns toolbar row (e.g. pagination). */
  topRight?: React.ReactNode;
}

export const SongTable: React.FC<SongTableProps> = ({
  songs,
  currentSongId,
  isPlaying,
  selectionMode,
  selectedIds,
  onToggleSelect,
  onPlay,
  onSelect,
  onShowDetails,
  onDelete,
  onReuse,
  onDownload,
  onRename,
  onSendToCover,
  showSourceBadge,
  topRight,
}) => {
  const { isDisguised, disguiseTitle } = useDisguiseMode();

  // Persisted per-column visibility (default visible). Mandatory cols ignore it.
  const [colVisible, setColVisible] = useState<Record<string, boolean>>(() => loadColVisibility());
  const [colMenuOpen, setColMenuOpen] = useState(false);
  const isColVisible = (id: string) =>
    MANDATORY_COLS.has(id) || (colVisible[id] ?? colDefaultVisible(id));
  const toggleCol = (id: string) =>
    setColVisible((prev) => {
      const cur = prev[id] ?? colDefaultVisible(id);
      const next = { ...prev, [id]: !cur };
      saveColVisibility(next);
      return next;
    });

  // Columns the user can show/hide (Source only exists in the unfiltered view).
  const toggleableCols = useMemo(() => {
    const ids = BASE_COLS.filter((c) => !MANDATORY_COLS.has(c.id)).map((c) => ({
      id: c.id,
      label: c.label,
    }));
    if (showSourceBadge) ids.splice(1, 0, { id: 'source', label: 'Source' }); // after Style
    return ids;
  }, [showSourceBadge]);

  // Build column list based on current flags + visibility
  const columns = useMemo(() => {
    // Local copy of the visibility predicate: the memo then depends on the
    // state it reads (colVisible), not on a function rebuilt every render.
    const visible = (id: string) =>
      MANDATORY_COLS.has(id) || (colVisible[id] ?? colDefaultVisible(id));
    const cols: ColDef[] = [];
    if (selectionMode) cols.push(SELECT_COL);
    // Insert base cols, injecting source col after style if needed, and a
    // flexible spacer just before actions so actions hugs the right edge.
    for (const c of BASE_COLS) {
      if (c.id === 'actions') cols.push(SPACER_COL);
      if (!visible(c.id)) continue;
      cols.push(c);
      if (c.id === 'style' && showSourceBadge && visible('source')) cols.push(SOURCE_COL);
    }
    return cols;
  }, [selectionMode, showSourceBadge, colVisible]);

  // Persisted column widths
  const [colWidths, setColWidths] = useState<Record<string, number>>(() => initialColWidths());

  const getW = (id: string) => colWidths[id] ?? BASE_COLS.find((c) => c.id === id)?.defaultW ?? 80;

  // Drag-resize handler
  const handleResizeStart = useCallback(
    (e: React.MouseEvent, colId: string, minW: number) => {
      const startW = colWidths[colId] ?? BASE_COLS.find((c) => c.id === colId)?.defaultW ?? 80;
      startDragResize(
        e,
        'x',
        startW,
        (width) =>
          setColWidths((prev) => {
            const next = { ...prev, [colId]: width };
            saveColWidths(next);
            return next;
          }),
        minW,
        Number.POSITIVE_INFINITY,
      );
    },
    [colWidths],
  );

  // Sum of fixed column widths (spacer is flexible, contributes nothing).
  // Used as the table's min width so it scrolls once the fixed columns no
  // longer fit; otherwise the table fills 100% and the spacer takes the slack.
  const totalW = columns.reduce((s, c) => s + (c.id === 'spacer' ? 0 : getW(c.id)), 0);

  return (
    <div>
      {/* Toolbar: Columns menu (left) + pagination / extras (right) */}
      <div className="flex items-center justify-between gap-3 mb-2">
        <div className="relative">
          <button
            onClick={() => setColMenuOpen((o) => !o)}
            className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border border-zinc-200 dark:border-white/10 text-xs text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300 hover:bg-white/5 transition-colors"
            data-tooltip="Choose columns"
          >
            <Columns3 size={13} /> Columns
          </button>
          {colMenuOpen && (
            <>
              <div className="fixed inset-0 z-40" onClick={() => setColMenuOpen(false)} />
              <div className="absolute left-0 top-full mt-1 z-50 min-w-[180px] max-h-80 overflow-y-auto py-1 rounded-xl bg-white dark:bg-zinc-900 border border-zinc-200 dark:border-white/10 shadow-xl">
                <div className="px-3 py-1.5 text-[10px] font-semibold uppercase tracking-wide text-zinc-400 dark:text-zinc-500">
                  Show columns
                </div>
                {toggleableCols.map((c) => (
                  <button
                    key={c.id}
                    onClick={() => toggleCol(c.id)}
                    className="w-full flex items-center gap-2.5 px-3 py-1.5 text-xs text-zinc-700 dark:text-zinc-300 hover:bg-black/5 dark:hover:bg-white/5 transition-colors"
                  >
                    {isColVisible(c.id) ? (
                      <CheckSquare size={14} className="text-pink-400 flex-shrink-0" />
                    ) : (
                      <Square size={14} className="text-zinc-500 flex-shrink-0" />
                    )}
                    {c.label}
                  </button>
                ))}
              </div>
            </>
          )}
        </div>
        {topRight && <div className="flex-shrink-0">{topRight}</div>}
      </div>
      <div className="overflow-x-auto rounded-xl border border-zinc-200 dark:border-white/5">
        <table className="text-xs" style={{ tableLayout: 'fixed', width: '100%', minWidth: totalW }}>
          <colgroup>
            {columns.map((c) => (
              <col key={c.id} style={{ width: c.id === 'spacer' ? 'auto' : getW(c.id) }} />
            ))}
          </colgroup>
          <thead>
            <tr className="bg-zinc-100/80 dark:bg-zinc-800/80 text-zinc-500 text-left">
              {columns.map((c) => (
                <th
                  key={c.id}
                  className={`relative px-2 py-2.5 font-semibold select-none ${
                    c.align === 'center' ? 'text-center' : c.align === 'right' ? 'text-right' : ''
                  } ${
                    // Actions is a frozen column — pinned to the right edge, always
                    // visible regardless of how the other columns are sized/scrolled (#58).
                    c.id === 'actions'
                      ? 'sticky right-0 z-20 bg-zinc-100 dark:bg-zinc-800 border-l border-zinc-200 dark:border-white/10'
                      : ''
                  }`}
                >
                  {c.label}
                  {c.resizable && (
                    <div
                      className="absolute top-0 right-0 w-1.5 h-full cursor-col-resize z-10 group/resize hover:bg-pink-500/30"
                      onMouseDown={(e) => handleResizeStart(e, c.id, c.minW)}
                    >
                      <div className="w-px h-full mx-auto bg-zinc-300 dark:bg-zinc-600 group-hover/resize:bg-pink-400 transition-colors" />
                    </div>
                  )}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {songs.map((song) => (
              <TableRow
                key={song.id}
                song={song}
                meta={trackMetadata(song)}
                columns={columns}
                currentSongId={currentSongId}
                isPlaying={isPlaying}
                selectionMode={selectionMode}
                selectedIds={selectedIds}
                isDisguised={isDisguised}
                disguiseTitle={disguiseTitle}
                onToggleSelect={onToggleSelect}
                onPlay={onPlay}
                onSelect={onSelect}
                onShowDetails={onShowDetails}
                onDelete={onDelete}
                onReuse={onReuse}
                onDownload={onDownload}
                onRename={onRename}
                onSendToCover={onSendToCover}
              />
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};
