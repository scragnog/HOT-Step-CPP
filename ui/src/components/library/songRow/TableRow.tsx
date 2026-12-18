// TableRow.tsx — one song's row in the table view: every cell it can show.
//
// The table's own concerns (column order, widths, the frozen actions column)
// stay in SongTable; what belongs inside each cell lives here, which is also
// what keeps the table file inside the 400-line budget.

import React from 'react';
import {
  Check,
  CheckSquare,
  Pause,
  Pencil,
  Play,
  Radio,
  RotateCcw,
  Square,
} from 'lucide-react';
import { useTranslation } from 'react-i18next';
import type { Song } from '@/types';
import { CoverImage } from '@/components/shared/songs/CoverImage';
import { SongActionsMenu } from '@/components/shared/songs/SongActionsMenu';
import { HoverFullText } from '@/components/shared/controls/HoverFullText';
import { IconButton } from '@/components/shared/controls/IconButton';
import { togglePlay } from '@/stores/playbackStore';
import { displaySubtext, displayTitle } from '@/utils/songDisplay';
import { songParams } from '@/utils/songs/params';
import { formatPercent } from '@/utils/format/format';
import { formatRelativeDay } from '@/utils/format/dateUtils';
import { formatTrackDuration } from '@/utils/format/trackDuration';
import { baseName } from '@/utils/paths/baseName';
import { getSongSource } from '@/utils/songs/source';
import { DetailsButton } from './DetailsButton';
import { QualityBadge } from './QualityBadge';
import { SongParameterBadges } from './SongParameterBadges';
import { useStreamingSong } from './useStreamingSong';
import { useInlineRename } from './useInlineRename';
import { SOURCE_BADGE_MAP, type ColDef } from './tableColumns';

// ── TableTitleCell — Inline-editable title for table rows ─────────────────────

const TableTitleCell: React.FC<{
  song: Song;
  isActive: boolean;
  onRename?: (newTitle: string) => void;
  disguiseTitle: (t: string) => string;
}> = ({ song, isActive, onRename, disguiseTitle }) => {
  const { t } = useTranslation();
  const { isStreaming, frac } = useStreamingSong(song);
  const rename = useInlineRename(song.title || '', onRename);

  if (rename.editing) {
    return (
      <input
        {...rename.inputProps}
                  className="w-full text-xs font-medium bg-zinc-100 dark:bg-zinc-800 border border-pink-500/40 rounded px-1.5 py-0.5 text-zinc-800 dark:text-zinc-200 outline-none focus:border-pink-500"
      />
    );
  }

  return (
    <span className="flex items-center gap-1 group/title min-w-0">
      <span
        className={`font-medium truncate ${
          isStreaming
            ? 'text-orange-400'
            : isActive
              ? 'text-pink-400'
              : 'text-zinc-800 dark:text-zinc-200'
        }`}
      >
        {disguiseTitle(displayTitle(song))}
      </span>
      {/* Third view mode, same treatment. A row that reads as an ordinary track
          while its audio is still being written is the bug this exists to stop. */}
      {isStreaming && (
        <span
          className="flex-shrink-0 flex items-center gap-1 px-1 rounded bg-orange-500/90
                         text-[9px] font-bold uppercase tracking-wide text-white"
        >
          <Radio size={8} className="animate-pulse" />
          {formatPercent(frac)}
        </span>
      )}
      {onRename && (
        <button
          onClick={(e) => {
            e.stopPropagation();
            rename.begin();
          }}
          className="flex-shrink-0 p-0.5 rounded text-zinc-600 dark:text-zinc-400 hover:text-zinc-800 dark:hover:text-zinc-300 opacity-0 group-hover/title:opacity-100 transition-opacity"
          aria-label={t('library.rename')} data-tooltip={t('library.rename')}
        >
          <Pencil size={10} />
        </button>
      )}
    </span>
  );
};

// ── Style cell — truncated, with a hover tooltip showing the full text + copy ──
const TableStyleCell: React.FC<{ text: string }> = ({ text }) => (
  <HoverFullText text={text} className="text-zinc-500 truncate block" />
);

export interface TableRowProps {
  song: Song;
  /** BPM and key, resolved by the table: the row must not reach into `details/`. */
  meta: { bpm: number; keyScale: string };
  columns: ColDef[];
  currentSongId?: string;
  isPlaying: boolean;
  selectionMode: boolean;
  selectedIds: Set<string>;
  isDisguised: boolean;
  disguiseTitle: (t: string) => string;
  onToggleSelect: (id: string, e?: React.MouseEvent) => void;
  onPlay: (song: Song) => void;
  onSelect?: (song: Song) => void;
  onShowDetails?: (song: Song) => void;
  onDelete: (song: Song) => void;
  onReuse?: (song: Song) => void;
  onDownload?: (song: Song) => void;
  onRename?: (song: Song, newTitle: string) => void;
  onSendToCover?: (song: Song) => void;
}

export const TableRow: React.FC<TableRowProps> = ({
  song,
  meta,
  columns,
  currentSongId,
  isPlaying,
  selectionMode,
  selectedIds,
  isDisguised,
  disguiseTitle,
  onToggleSelect,
  onPlay,
  onSelect,
  onShowDetails,
  onDelete,
  onReuse,
  onDownload,
  onRename,
  onSendToCover,
}) => {
  const { t } = useTranslation();
  const isActive = currentSongId === song.id;
  const selected = selectedIds.has(song.id);
  const gp = songParams(song);
  const { bpm, keyScale } = meta;
  const model = song.dit_model || gp.ditModel || '';
  const modelShort = model ? baseName(model).slice(0, 16) : '';
  const src = getSongSource(song);
  const badge = SOURCE_BADGE_MAP[src];
  const loraName = baseName(gp.loraPath);
  const lmName = baseName(gp.lmModel);
  const vaeName = baseName(gp.vaeModel);
  const isMastered = !!(song.masteredAudioUrl || song.mastered_audio_url);

  // Build cell map
  const cells: Record<string, React.ReactNode> = {
    select: selectionMode ? (
      selected ? (
        <CheckSquare size={15} className="text-pink-400" />
      ) : (
        <Square size={15} className="text-zinc-600" />
      )
    ) : null,

    thumb: (
      <div className="relative w-8 h-8 rounded bg-zinc-100 dark:bg-zinc-800 overflow-hidden flex items-center justify-center">
        <CoverImage url={song.coverUrl || song.cover_url} seed={song.id} iconSize={12} />
        {!selectionMode && (
          <button
            onClick={(e) => {
              e.stopPropagation();
              if (isActive) togglePlay();
              else onPlay(song);
            }}
            className="absolute inset-0 flex items-center justify-center bg-black/40 opacity-0 group-hover:opacity-100 transition-opacity"
          >
            {isActive && isPlaying ? (
              <Pause size={10} className="text-white" />
            ) : (
              <Play size={10} className="text-white ml-0.5" />
            )}
          </button>
        )}
      </div>
    ),

    title: (
      <div className="min-w-0">
        <TableTitleCell
          song={song}
          isActive={isActive}
          onRename={onRename ? (newTitle) => onRename(song, newTitle) : undefined}
          disguiseTitle={disguiseTitle}
        />
        <SongParameterBadges song={song} />
      </div>
    ),
    style: <TableStyleCell text={isDisguised ? '—' : displaySubtext(song) || '—'} />,
    source: badge ? (
      <span className={`text-[9px] font-semibold px-1.5 py-0.5 rounded-full border ${badge.cls}`}>
        {badge.label}
      </span>
    ) : null,
    bpm: <span className="text-zinc-500 font-mono">{bpm || '—'}</span>,
    // Truncated like every other text cell: the column is fixed-width, so an
    // untruncated "D minor" broke onto two lines and made that row taller.
    key: (
      <span className="block truncate text-zinc-500">{keyScale || '—'}</span>
    ),
    model: (
      <span className="text-violet-700/70 dark:text-violet-400/60 truncate block" data-tooltip={model}>
        {modelShort || '—'}
      </span>
    ),
    quality: <QualityBadge song={song} />,
    time: <span className="text-zinc-500 font-mono">{formatTrackDuration(song.duration)}</span>,
    date: (
      <span className="text-zinc-600">{formatRelativeDay(song.created_at || song.createdAt)}</span>
    ),
    // ── Generation data (hidden by default) ──
    seed: <span className="text-zinc-500 font-mono truncate block">{gp.seed ?? '—'}</span>,
    lmSeed: <span className="text-zinc-500 font-mono truncate block">{gp.lmSeed ?? '—'}</span>,
    steps: <span className="text-zinc-500 font-mono">{gp.inferenceSteps ?? '—'}</span>,
    cfg: (
      <span className="text-zinc-500 font-mono">
        {typeof gp.guidanceScale === 'number'
          ? String(Number(gp.guidanceScale.toFixed(3)))
          : (gp.guidanceScale ?? '—')}
      </span>
    ),
    shift: (
      <span className="text-zinc-500 font-mono">
        {typeof gp.shift === 'number' ? String(Number(gp.shift.toFixed(3))) : (gp.shift ?? '—')}
      </span>
    ),
    solver: (
      <span className="text-zinc-500 truncate block" data-tooltip={gp.inferMethod || ''}>
        {gp.inferMethod || '—'}
      </span>
    ),
    scheduler: (
      <span className="text-zinc-500 truncate block" data-tooltip={gp.scheduler || ''}>
        {gp.scheduler || '—'}
      </span>
    ),
    guidanceMode: (
      <span className="text-zinc-500 truncate block" data-tooltip={gp.guidanceMode || ''}>
        {gp.guidanceMode || '—'}
      </span>
    ),
    lora: (
      <span className="text-zinc-500 truncate block" data-tooltip={gp.loraPath || ''}>
        {loraName || '—'}
      </span>
    ),
    loraScale: (
      <span className="text-zinc-500 font-mono">
        {loraName && gp.loraScale != null ? gp.loraScale : '—'}
      </span>
    ),
    lm: (
      <span className="text-zinc-500 truncate block" data-tooltip={gp.lmModel || ''}>
        {lmName || '—'}
      </span>
    ),
    vae: (
      <span className="text-zinc-500 truncate block" data-tooltip={gp.vaeModel || ''}>
        {vaeName || '—'}
      </span>
    ),
    timesig: (
      <span className="text-zinc-500 font-mono">{gp.timeSignature || song.time_signature || '—'}</span>
    ),
    lang: <span className="text-zinc-500">{gp.vocalLanguage || '—'}</span>,
    task: (
      <span className="text-zinc-500 truncate block" data-tooltip={gp.taskType || ''}>
        {gp.taskType || '—'}
      </span>
    ),
    instrumental: (
      <span className="text-zinc-500">
        {gp.instrumental ? 'Yes' : gp.instrumental === false ? 'No' : '—'}
      </span>
    ),
    mastered: isMastered ? (
      <Check size={13} className="text-emerald-400 inline" />
    ) : (
      <span className="text-zinc-600">—</span>
    ),
    seedType: (
      <span className="text-zinc-500">
        {gp.randomSeed === true ? 'Random' : gp.randomSeed === false ? 'Fixed' : '—'}
      </span>
    ),
    lmSeedType: (
      <span className="text-zinc-500">
        {gp.lmSeedFollowsDit === true ? 'Tied to DiT' : gp.lmSeedFollowsDit === false ? 'Fixed' : '—'}
      </span>
    ),
    actions: (
      <div className="flex items-center justify-end gap-0.5 flex-nowrap flex-shrink-0 opacity-0 group-hover:opacity-100 transition-opacity">
        {onShowDetails && (
          <DetailsButton
            onClick={() => onShowDetails(song)}
            size={12}
            className="p-1 rounded text-zinc-500 hover:text-white hover:bg-white/10 transition-colors"
          />
        )}
        {/* Edit stays out here as the one-click action; everything
          else (download, send-to-cover, delete, A/B, and now
          post-processing) is on the shared menu. */}
        {onReuse && (
          <IconButton
            label={t('library.edit')}
            hint={t('library.edit')}
            onClick={() => onReuse(song)}
            className="p-1 rounded text-zinc-500 hover:text-white hover:bg-white/10 transition-colors"
          >
            <RotateCcw size={12} />
          </IconButton>
        )}
        <SongActionsMenu
          song={song}
          size={13}
          className="!p-1"
          onDownload={onDownload ? () => onDownload(song) : undefined}
          onSendToCover={onSendToCover ? () => onSendToCover(song) : undefined}
          onDelete={() => onDelete(song)}
        />
      </div>
    ),
  };

  return (
    <tr
      className={`group border-t border-zinc-100 dark:border-white/5 cursor-pointer transition-colors ${
        selected && selectionMode ? 'bg-pink-500/10' : isActive ? 'bg-pink-500/5' : 'hover:bg-white/5'
      }`}
      data-sel-id={song.id}
      onClick={(e) => (selectionMode ? onToggleSelect(song.id, e) : onSelect?.(song))}
    >
      {columns.map((c) => (
        <td
          key={c.id}
          className={`px-2 py-2 overflow-hidden ${
            c.align === 'center' ? 'text-center' : c.align === 'right' ? 'text-right' : ''
          } ${
            // Frozen actions column — opaque bg (matches the transparent
            // default row) so scrolled cells slide cleanly underneath (#58).
            c.id === 'actions'
              ? 'sticky right-0 z-10 bg-white dark:bg-zinc-950 group-hover:bg-zinc-50 dark:group-hover:bg-zinc-900 border-l border-zinc-200 dark:border-white/10'
              : ''
          }`}
        >
          {cells[c.id]}
        </td>
      ))}
    </tr>
  );
};
