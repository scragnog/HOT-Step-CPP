import React, { memo } from 'react';
import {
  Loader2,
  CheckCircle2,
  XCircle,
  X,
  Play,
  Square,
  ListPlus,
  Check,
  Download,
} from 'lucide-react';
import { SongActionsMenu } from '@/components/shared/songs/SongActionsMenu';
import { IconButton } from '@/components/shared/controls/IconButton';
import { songFromQueueItem } from '@/components/shared/songs/songActions/songShapes';
import {
  removeFromAudioQueue,
  forceFailQueueItem,
  type AudioQueueItem,
} from '@/stores/audioGenQueueStore';
import { usePlaylist } from '@/stores/playlistStore';
import { useDisguiseMode } from '@/hooks/useDisguiseMode';
import { formatClock } from '@/utils/format/format';
import { fmtRatio, type QueueRow } from './queueRowsModel';

interface RowsProps {
  rows: QueueRow[];
  isPlaying: (item: AudioQueueItem) => boolean;
  onPlay: (item: AudioQueueItem) => void;
  onDownload?: (item: AudioQueueItem) => void;
  /** Live MiniMax-Music3 status line for a running item; supplied by the parent
   *  so this file does not import the player studio. */
  renderStreamStatus?: (item: AudioQueueItem) => React.ReactNode;
}

export const QueueRows: React.FC<RowsProps> = ({
  rows,
  isPlaying,
  onPlay,
  onDownload,
  renderStreamStatus,
}) => (
  <>
    {rows.map((row) =>
      row.kind === 'item' ? (
        <QueueItemRow
          key={row.item.id}
          item={row.item}
          isPlayingInMain={isPlaying(row.item)}
          onPlay={onPlay}
          onDownload={onDownload}
          renderStreamStatus={renderStreamStatus}
        />
      ) : (
        <BatchBox
          key={row.id}
          items={row.items}
          isPlaying={isPlaying}
          onPlay={onPlay}
          onDownload={onDownload}
          renderStreamStatus={renderStreamStatus}
        />
      ),
    )}
  </>
);

/** One box per batch: the time the whole batch took, the audio it produced
 *  in total and the ratio of the two. Members show only their own length. */
const BatchBox: React.FC<Omit<RowsProps, 'rows'> & { items: AudioQueueItem[] }> = ({
  items,
  isPlaying,
  onPlay,
  onDownload,
  renderStreamStatus,
}) => {
  // An ACE LM batch only shared its planning pass; its songs render one by one.
  const planned = items.some((i) => i.batchKind === 'lm');
  const elapsed = planned
    ? items.reduce((n, i) => n + (i.elapsed || 0), 0)
    : Math.max(0, ...items.map((i) => i.elapsed || 0));
  const done = items.filter((i) => i.status === 'succeeded');
  const total = done.reduce((n, i) => n + (i.audioDuration || 0), 0);
  const running = items.some((i) => i.status === 'generating' || i.status === 'loading-adapter');
  const ratio = done.length === items.length ? fmtRatio(total, elapsed) : '';
  return (
    <div
      className={`rounded-lg border ${running ? 'border-pink-500/30' : 'border-green-500/30'} bg-white/[0.03] p-1 space-y-1`}
    >
      <div className="flex items-center justify-between px-2 pt-0.5">
        <span className="text-[9px] font-bold uppercase tracking-widest text-zinc-500">
          Batch of {items.length}
          {planned ? ' · planned together' : running ? ' · rendering together' : ''}
        </span>
        <span className="flex items-center gap-1.5 text-[10px] font-mono">
          {elapsed > 0 && (
            <span className="text-zinc-500" data-tooltip="Time the whole batch took">
              ⏱{formatClock(elapsed)}
            </span>
          )}
          {total > 0 && (
            <span className="text-zinc-600" data-tooltip="Audio produced by the batch">
              🎵{formatClock(total)}
            </span>
          )}
          {ratio && (
            <span className="text-emerald-400/80" data-tooltip="Audio seconds per second of generation">
              {ratio}
            </span>
          )}
        </span>
      </div>
      {items.map((item) => (
        <QueueItemRow
          key={item.id}
          item={item}
          isPlayingInMain={isPlaying(item)}
          onPlay={onPlay}
          onDownload={onDownload}
          renderStreamStatus={renderStreamStatus}
          inBatch
        />
      ))}
    </div>
  );
};

export const GroupLabel = memo<{ label: string; color: string }>(({ label, color }) => (
  <p className={`text-[9px] font-bold uppercase tracking-widest ${color} px-1 pt-2 pb-0.5`}>
    {label}
  </p>
));

interface QueueItemRowProps {
  item: AudioQueueItem;
  isPlayingInMain: boolean;
  onPlay: (item: AudioQueueItem) => void;
  onDownload?: (item: AudioQueueItem) => void;
  renderStreamStatus?: (item: AudioQueueItem) => React.ReactNode;
  /** Inside a BatchBox: the box carries the time and ratio, the row only its length. */
  inBatch?: boolean;
}

const QueueItemRow: React.FC<QueueItemRowProps> = ({
  item,
  isPlayingInMain,
  onPlay,
  onDownload,
  renderStreamStatus,
  inBatch,
}) => {
  const queueSong = songFromQueueItem(item);
  const { disguiseArtist } = useDisguiseMode();
  const isRunning = item.status === 'loading-adapter' || item.status === 'generating';
  const isSucceeded = item.status === 'succeeded';
  const isFailed = item.status === 'failed';
  const isPending = item.status === 'pending';

  // Always show generation elapsed time; track duration shown separately for completed items
  const elapsedSeconds = item.elapsed || 0;
  const elapsedStr = elapsedSeconds > 0 ? formatClock(elapsedSeconds) : '';

  const durationSeconds = isSucceeded && item.audioDuration ? item.audioDuration : 0;
  const durationStr = durationSeconds > 0 ? formatClock(durationSeconds) : '';
  const ratioStr = isSucceeded ? fmtRatio(durationSeconds, elapsedSeconds) : '';

  const borderColor = isSucceeded
    ? 'border-green-500/20'
    : isFailed
      ? 'border-red-500/20'
      : isRunning
        ? 'border-pink-500/20'
        : 'border-zinc-200 dark:border-white/5';

  return (
    <div
      className={`rounded-lg border ${borderColor} bg-white/[0.02] px-3 py-2 transition-all ${isPlayingInMain ? 'ring-1 ring-pink-500/40 bg-pink-500/5' : ''}`}
    >
      <div className="flex items-center gap-2">
        <div className="flex-shrink-0">
          {isPending && <div className="w-2 h-2 rounded-full bg-zinc-500" />}
          {isRunning && <Loader2 className="w-3.5 h-3.5 text-pink-400 animate-spin" />}
          {isSucceeded && item.audioUrl ? (
            <IconButton
              label={isPlayingInMain ? 'Playing' : 'Play'}
              hint={
                isPlayingInMain
                  ? 'This is the take the main player is on. Click to stop it.'
                  : 'Plays this finished take in the main player.'
              }
              onClick={() => onPlay(item)}
              className={`p-0.5 rounded-full transition-colors ${isPlayingInMain ? 'bg-green-500/20 text-green-300' : 'text-green-400 hover:bg-green-500/20'}`}
            >
              {isPlayingInMain ? <Square className="w-3 h-3" /> : <Play className="w-3 h-3" />}
            </IconButton>
          ) : isSucceeded ? (
            <CheckCircle2 className="w-3.5 h-3.5 text-green-400" />
          ) : null}
          {isFailed && <XCircle className="w-3.5 h-3.5 text-red-400" />}
        </div>

        <div className="flex-1 min-w-0">
          <p
            className={`text-xs font-medium truncate ${isPlayingInMain ? 'text-pink-300' : 'text-zinc-800 dark:text-zinc-200'}`}
          >
            {item.generation.title || 'Untitled'}
          </p>
          <p className="text-[10px] text-zinc-500 truncate">
            {disguiseArtist(item.artistName || '')}
          </p>
        </div>

        <div className="flex items-center gap-1 flex-shrink-0">
          {elapsedStr && !inBatch && (
            <span className="text-[10px] text-zinc-500 font-mono" data-tooltip="Generation time">
              ⏱{elapsedStr}
            </span>
          )}
          {isSucceeded && durationStr && (
            <span className="text-[10px] text-zinc-600 font-mono" data-tooltip="Track duration">
              🎵{durationStr}
            </span>
          )}
          {!inBatch && ratioStr && (
            <span
              className="text-[10px] text-emerald-400/80 font-mono"
              data-tooltip="Audio seconds per second of generation"
            >
              {ratioStr}
            </span>
          )}
          {isPending && (
            <IconButton
              label="Remove from queue"
              hint="Drops this render before it starts. It will not be generated."
              onClick={() => removeFromAudioQueue(item.id)}
              className="p-0.5 rounded hover:bg-red-500/20 text-zinc-500 hover:text-red-400 transition-colors"
            >
              <X className="w-3 h-3" />
            </IconButton>
          )}
          {isRunning && (
            <IconButton
              label="Dismiss stuck item"
              hint="Stops waiting on this render and marks it failed. Use it when the engine has stopped reporting progress."
              onClick={() => forceFailQueueItem(item.id)}
              className="p-0.5 rounded hover:bg-red-500/20 text-zinc-500 hover:text-red-400 transition-colors"
            >
              <X className="w-3 h-3" />
            </IconButton>
          )}
          {isSucceeded && item.audioUrl && (
            <>
              <QueueAddToPlaylistBtn item={item} />
              {/* compact: this row is one line tall, so it skips the
                  export/cover-art/AB block and keeps the actions that matter
                  for a track that just finished. */}
              {queueSong ? (
                <SongActionsMenu
                  song={queueSong}
                  size={12}
                  compact
                  className="!p-0.5"
                  onDownload={() => onDownload?.(item)}
                />
              ) : (
                <IconButton
                  label="Download Audio"
                  hint="Downloads this take as audio, in the format set on the Settings page."
                  onClick={() => onDownload?.(item)}
                  className="p-0.5 rounded hover:bg-emerald-500/20 text-zinc-500 hover:text-emerald-400 transition-colors"
                >
                  <Download className="w-3 h-3" />
                </IconButton>
              )}
            </>
          )}
        </div>
      </div>

      {isRunning && (
        <div className="mt-1.5 space-y-1">
          <div
            className="h-1 rounded-full bg-white/10 overflow-hidden"
            role="progressbar"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={item.progress !== undefined ? Math.round(item.progress) : undefined}
            aria-label={item.stage || 'Processing'}
          >
            <div
              className={`h-full bg-gradient-to-r from-pink-500 to-purple-600 transition-all duration-500 ${!item.progress ? 'animate-pulse opacity-40 w-full' : ''}`}
              style={item.progress ? { width: `${item.progress}%` } : undefined}
            />
          </div>
          <div className="flex items-center justify-between">
            <span className="text-[9px] text-zinc-500" aria-live="polite">
              {item.stage || 'Processing…'}
            </span>
            {item.progress !== undefined && item.progress > 0 && (
              <span className="text-[9px] font-bold text-pink-400">
                {Math.round(item.progress)}%
              </span>
            )}
          </div>
        </div>
      )}

      {/* MiniMax-Music3 "Play While Rendering": listen to the windows the
          engine has already finished, while it renders the rest. Lives here
          rather than on the Create page because this card is what the user is
          watching, and the sidebar it sits in is mounted on every studio page —
          so the preview follows the generation instead of being stranded on
          whichever page started it. mm3Streaming is the ENGINE's confirmation,
          set by _captureMm3Stream from the /status poll. */}
      {isRunning && item.mm3Streaming && item.jobId && renderStreamStatus?.(item)}

      {isFailed && item.error && (
        <p className="mt-1 text-[9px] text-red-400 truncate">{item.error}</p>
      )}
    </div>
  );
};

const QueueAddToPlaylistBtn = memo<{ item: AudioQueueItem }>(({ item }) => {
  const playlist = usePlaylist();
  const inPlaylist = playlist.isIn(item.songId || item.id);

  const toggle = () => {
    const resolvedId = item.songId || item.id;
    if (inPlaylist) {
      playlist.remove(resolvedId);
    } else {
      playlist.add({
        id: resolvedId,
        title: item.generation.title || 'Untitled',
        audioUrl: item.audioUrl || '',
        masteredAudioUrl: item.masteredAudioUrl || '',
        noAdapterAudioUrl: item.noAdapterAudioUrl || '',
        artistName: item.artistName || '',
        coverUrl: item.coverUrl || item.artistImageUrl || '',
        duration: item.audioDuration || 0,
      });
    }
  };

  return (
    <IconButton
      label={inPlaylist ? 'Remove from playlist' : 'Add to playlist'}
      hint={
        inPlaylist
          ? 'Takes this take out of the playlist. The render stays in the queue.'
          : 'Adds this finished take to the playlist, in the order it was rendered.'
      }
      onClick={toggle}
      className={`p-0.5 rounded transition-colors ${inPlaylist ? 'text-pink-400 bg-pink-500/10' : 'text-zinc-600 hover:text-pink-400 hover:bg-pink-500/10'}`}
    >
      {inPlaylist ? <Check className="w-3 h-3" /> : <ListPlus className="w-3 h-3" />}
    </IconButton>
  );
});
