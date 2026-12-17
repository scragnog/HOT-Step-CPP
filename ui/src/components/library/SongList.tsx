// SongList.tsx — The song library: what is on screen, and in what order.
//
// Three view modes, a source filter, pagination and selection. Each has one
// owner: songRow/* draws a song (card, list row, table row) and songList/* owns
// the chrome around it (header, filters, pagination, bulk actions, A/B bar).
// This file composes them and holds only the state that crosses those seams.

import React, { useCallback, useMemo, useState } from 'react';
import { Music, Upload } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import type { Song } from '@/types';
import { usePlaybackSelector } from '@/stores/playbackStore';
import { useABCompareSelector } from '@/stores/abCompareStore';
import { EmptyState } from '@/components/shared/layout/EmptyState';
import { PaginationControls } from '@/components/shared/controls/PaginationControls';
import { PAGE_SIZE_OPTIONS, usePagination } from '@/components/shared/controls/usePagination';
import { openImportTracks } from './importTracks';
import { SongCard } from './songRow/SongCard';
import { SongItem } from './songRow/SongItem';
import { SongTable } from './songRow/SongTable';
import type { SongRowHandlers } from './songRow/handlers';
import { ABCompareBar } from './songList/ABCompareBar';
import { SongListHeader } from './songList/SongListHeader';
import { BulkActionBar } from './songList/BulkActionBar';
import { SourceFilterTabs } from './songList/SourceFilterTabs';
import { getSongSource } from '@/utils/songs/source';
import { SOURCE_FILTERS, countSongsBySource, type SourceFilter } from './songList/filters';
import { useBulkActions } from './songList/useBulkActions';
import { useSongRowFocus } from './songList/useSongRowFocus';
import { useSongSelection } from './songList/useSongSelection';
import { useSongCardSize, CARD_SIZE } from './songList/useSongCardSize';
import { useSongViewMode } from './songList/useSongViewMode';

interface SongListProps {
  songs: Song[];
  currentSongId?: string;
  onPlay: (song: Song) => void;
  onDelete: (song: Song) => void;
  onBulkDelete?: (ids: string[]) => void;
  /** Open the selected songs in a new Compare session (Library only). */
  onCompare?: (ids: string[]) => void;
  onSelect?: (song: Song) => void;
  /** The i button: open the Song Details panel for this track. */
  onShowDetails?: (song: Song) => void;
  onReuse?: (song: Song) => void;
  onDownload?: (song: Song) => void;
  onRename?: (song: Song, newTitle: string) => void;
  onAddToPlaylist?: (song: Song) => void;
  /** Download the selected songs' audio as one zip (Library only). */
  onExportZip?: (ids: string[]) => Promise<void>;
  /** Load this track's source audio + title/lyrics/style into Cover Studio. */
  onSendToCover?: (song: Song) => void;
  /** Open the metadata editor for this track. */
  onEditMetadata?: (song: Song) => void;
  /** Show source filter tabs — true for Library page, false for Create page */
  showFilters?: boolean;
  /** Offer "Upload into Library". Library only: importing is not tied to any
   *  generation surface, and a track that arrives from disk belongs to all of
   *  them or none of them. */
  showImport?: boolean;
  /** Layout mode — 'list' for compact rows, 'grid' for rich cards, 'table' for data-dense */
  viewMode?: 'list' | 'grid' | 'table';
  /** Override the header title */
  title?: string;
}

export const SongList: React.FC<SongListProps> = ({
  songs,
  currentSongId,
  onPlay,
  onDelete,
  onBulkDelete,
  onCompare,
  onSelect,
  onShowDetails,
  onReuse,
  onDownload,
  onRename,
  onAddToPlaylist,
  onExportZip,
  onSendToCover,
  onEditMetadata,
  showFilters = true,
  showImport = false,
  viewMode = 'list',
  title = 'Library',
}) => {
  const { t } = useTranslation();
  const isPlaying = usePlaybackSelector((s) => s.isPlaying);
  const abTrackAId = useABCompareSelector((s) => s.trackA?.id ?? null);
  const abTrackBId = useABCompareSelector((s) => s.trackB?.id ?? null);
  const abTrackATitle = useABCompareSelector((s) => s.trackA?.title ?? '');
  const abTrackBTitle = useABCompareSelector((s) => s.trackB?.title ?? '');
  const [sourceFilter, setSourceFilter] = useState<SourceFilter>('all');

  // Internal view mode — persisted per context (title), initialized from prop
  const storageKey = `hs-songlist-viewMode-${title}`;
  const { cardSize, gridRef, setCardSize } = useSongCardSize();
  const { viewMode: activeViewMode, changeViewMode } = useSongViewMode(
    storageKey,
    viewMode ?? 'list',
  );

  // Client-side source filtering
  const filteredSongs = useMemo(() => {
    if (sourceFilter === 'all') return songs;
    return songs.filter((s) => getSongSource(s) === sourceFilter);
  }, [songs, sourceFilter]);

  // Counts per tab, derived from the same table the tabs render.
  const sourceCounts = useMemo(() => countSongsBySource(songs), [songs]);

  const {
    pageRows: pagedSongs,
    controls: paginationProps,
    reset: resetPage,
  } = usePagination(filteredSongs, {
    storageKey: 'hs-library-pageSize',
    pageSizeOptions: PAGE_SIZE_OPTIONS,
    defaultPageSize: 40,
  });
  const visibleIds = useMemo(() => filteredSongs.map((s) => s.id), [filteredSongs]);

  const selection = useSongSelection({ visibleIds, onBulkDelete });
  const rowsRef = useSongRowFocus({
    pageSongs: pagedSongs,
    viewKey: activeViewMode,
    selectedIds: selection.selectedIds,
    selectionMode: selection.selectionMode,
    exitSelectionMode: selection.exitSelectionMode,
    onPlay,
    onBulkDelete,
  });
  const bulk = useBulkActions({
    rows: filteredSongs,
    selectedIds: selection.selectedIds,
    exitSelectionMode: selection.exitSelectionMode,
    onAddToPlaylist,
    onExportZip,
  });

  const compareSelected = useCallback(() => {
    if (!onCompare || selection.selectedIds.size < 2) return;
    onCompare(Array.from(selection.selectedIds));
    selection.exitSelectionMode();
  }, [onCompare, selection]);

  // One handler object for every row. SongCard/SongItem are memoized, so a new
  // arrow per row (or per render) would defeat both; each handler takes the
  // song it applies to instead of closing over one.
  const { toggleSelection } = selection;
  const rowHandlers = useMemo<SongRowHandlers>(
    () => ({
      onPlay,
      onSelect,
      onShowDetails,
      onDelete,
      onReuse,
      onDownload,
      onRename,
      onAddToPlaylist,
      onSendToCover,
      onEditMetadata,
      onToggleSelect: (song, e) => toggleSelection(song.id, e),
    }),
    [
      onPlay,
      onSelect,
      onShowDetails,
      onDelete,
      onReuse,
      onDownload,
      onRename,
      onAddToPlaylist,
      onSendToCover,
      onEditMetadata,
      toggleSelection,
    ],
  );

  if (songs.length === 0) {
    return (
      <EmptyState
        icon={Music}
        size="xl"
        title={t('library.noSongsYet')}
        hint={t('library.createFirstTrack')}
        action={
          showImport ? (
            <button
              onClick={openImportTracks}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-pink-500/10 border border-pink-500/20 text-pink-700 dark:text-pink-400 hover:bg-pink-500/20 transition-colors"
            >
              <Upload size={13} />
              {t('library.import', 'Upload into Library')}
            </button>
          ) : undefined
        }
      />
    );
  }

  return (
    <div className="p-4">
      {/* Header */}
      <SongListHeader
        heading={title}
        count={filteredSongs.length}
        total={showFilters && sourceFilter !== 'all' ? songs.length : undefined}
        showImport={showImport}
        viewMode={activeViewMode}
        onViewMode={changeViewMode}
        selectionMode={selection.selectionMode}
        onEnterSelection={selection.enterSelectionMode}
        onExitSelection={selection.exitSelectionMode}
      />

      {/* Source Filter Tabs — only on Library page */}
      {showFilters && (
        <SourceFilterTabs
          active={sourceFilter}
          counts={sourceCounts}
          onPick={(id) => {
            if (id !== sourceFilter) resetPage();
            setSourceFilter(id);
            selection.exitSelectionMode();
          }}
        />
      )}

      {/* Bulk Action Bar */}
      {selection.selectionMode && (
        <BulkActionBar
          allSelected={selection.allSelected}
          someSelected={selection.someSelected}
          count={selection.count}
          visibleCount={filteredSongs.length}
          onToggleAll={selection.allSelected ? selection.deselectAll : selection.selectAll}
          onSelectAll={selection.selectAll}
          onDeselectAll={selection.deselectAll}
          onCompare={onCompare && selection.count >= 2 ? compareSelected : undefined}
          onAddToPlaylist={onAddToPlaylist ? bulk.addSelectedToPlaylist : undefined}
          onZipExport={onExportZip ? bulk.exportZip : undefined}
          onDownload={bulk.download}
          onDelete={selection.bulkDelete}
          downloading={bulk.downloading}
          exporting={bulk.exporting}
        />
      )}

      {/* A/B Comparison Bar */}
      {(abTrackAId || abTrackBId) && (
        <ABCompareBar
          aId={abTrackAId}
          aTitle={abTrackATitle}
          bId={abTrackBId}
          bTitle={abTrackBTitle}
        />
      )}

      {selection.selectionMode && (
        <div className="-mt-2 mb-3 px-3 text-[11px] text-zinc-500">
          {t(
            'library.rangeHint',
            'Long-press another song to select the range (Shift+click on desktop)',
          )}
        </div>
      )}

      {/* Empty state */}
      {filteredSongs.length === 0 && (
        <EmptyState
          icon={Music}
          title={
            showFilters
              ? t('library.noFilterSongs', {
                  filter: SOURCE_FILTERS.find((f) => f.id === sourceFilter)?.label,
                })
              : t('library.noSongsYet')
          }
        />
      )}

      {/* Top pagination — grid/list (table view renders it inline beside Columns) */}
      {activeViewMode !== 'table' && filteredSongs.length > 0 && (
        <div className="flex flex-wrap items-center justify-end gap-x-4 gap-y-2 mb-3">
          {/* Card size, grid view only. One saved setting for every song grid. */}
          {activeViewMode === 'grid' && (
            <input
              type="range"
              min={CARD_SIZE.min}
              max={CARD_SIZE.max}
              step={10}
              value={cardSize}
              onChange={(e) => setCardSize(Number(e.target.value))}
              onDoubleClick={() => setCardSize(CARD_SIZE.default)}
              // Inline width: the global input[type=range] rule (width 100%) outranks a class.
              style={{ width: 72 }}
              className="max-[640px]:hidden"
              data-tooltip={t('library.cardSize', 'Card size (double-click to reset)')}
              aria-label={t('library.cardSize', 'Card size (double-click to reset)')}
            />
          )}
          <PaginationControls {...paginationProps} />
        </div>
      )}

      <div ref={rowsRef} {...selection.rowHandlers}>
        {/* Grid View */}
        {activeViewMode === 'grid' && filteredSongs.length > 0 && (
          <div
            ref={gridRef}
            className="grid gap-3 [content-visibility:auto] [contain-intrinsic-size:auto_180px]"
            style={{
              gridTemplateColumns: `repeat(auto-fill, minmax(min(${cardSize}px, 100%), 1fr))`,
            }}
          >
            {pagedSongs.map((song) => (
              <SongCard
                key={song.id}
                song={song}
                handlers={rowHandlers}
                isActive={currentSongId === song.id}
                isPlaying={currentSongId === song.id && isPlaying}
                selectionMode={selection.selectionMode}
                isSelected={selection.selectedIds.has(song.id)}
              />
            ))}
          </div>
        )}

        {/* List View */}
        {activeViewMode === 'list' && filteredSongs.length > 0 && (
          <div className="space-y-1 [content-visibility:auto] [contain-intrinsic-size:auto_72px]">
            {pagedSongs.map((song) => (
              <SongItem
                key={song.id}
                song={song}
                handlers={rowHandlers}
                isActive={currentSongId === song.id}
                isPlaying={currentSongId === song.id && isPlaying}
                selectionMode={selection.selectionMode}
                isSelected={selection.selectedIds.has(song.id)}
                showSourceBadge={showFilters && sourceFilter === 'all'}
                abTrackAId={abTrackAId}
                abTrackBId={abTrackBId}
              />
            ))}
          </div>
        )}

        {/* Table View */}
        {activeViewMode === 'table' && filteredSongs.length > 0 && (
          <SongTable
            songs={pagedSongs}
            currentSongId={currentSongId}
            isPlaying={isPlaying}
            selectionMode={selection.selectionMode}
            selectedIds={selection.selectedIds}
            onToggleSelect={selection.toggleSelection}
            onPlay={onPlay}
            onSelect={onSelect}
            onShowDetails={onShowDetails}
            onDelete={onDelete}
            onReuse={onReuse}
            onDownload={onDownload}
            onRename={onRename}
            onSendToCover={onSendToCover}
            showSourceBadge={showFilters && sourceFilter === 'all'}
            topRight={<PaginationControls {...paginationProps} />}
          />
        )}
      </div>

      {/* Bottom pagination bar */}
      {filteredSongs.length > 0 && (
        <div className="flex justify-end mt-4 pt-3 border-t border-zinc-200 dark:border-white/5">
          <PaginationControls {...paginationProps} />
        </div>
      )}
    </div>
  );
};
