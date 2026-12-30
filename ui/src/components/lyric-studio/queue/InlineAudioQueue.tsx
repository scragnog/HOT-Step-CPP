/**
 * InlineAudioQueue.tsx — Inline audio generation queue display.
 * Shows active, pending, and completed audio generation jobs from the audioGenQueueStore.
 *
 * Order: Active (generating/loading) → Queued (pending) → Completed (succeeded/failed, newest first)
 * Completed items play through the main player in display order.
 */

import React, { memo, useCallback, useMemo, useSyncExternalStore } from 'react';
import { useTranslation } from 'react-i18next';
import { Loader2, CheckCircle2, XCircle, X, Music, Play, Square, ListPlus, Check, Download, RotateCcw } from 'lucide-react';
import { SongActionsMenu, songFromQueueItem } from '@/components/shared/songs/SongActionsMenu';
import {
  useAudioGenQueue,
  removeFromAudioQueue,
  clearFinishedFromAudioQueue,
  retryFailedInAudioQueue,
  forceFailQueueItem,
  resetServerQueue,
  getSendToPlaylist,
  setSendToPlaylist,
} from '@/stores/audioGenQueueStore';
import type { AudioQueueItem } from '@/stores/audioGenQueueStore';
import { usePlaylist } from '@/stores/playlistStore';
import type { Song } from '@/types';
import { downloadTrack } from '@/utils/audio/downloadTrack';
import { playFromList, togglePlay, audioQueueItemToTrack, usePlaybackSelector } from '@/stores/playbackStore';
import { useDisguiseMode } from '@/hooks/useDisguiseMode';
import { ToggleSwitch } from '@/components/global-bar/BarSection';
import { Mm3StreamStatus } from '@/components/player/Mm3StreamStatus';
import { formatClock, formatDecimal } from '@/utils/format/format';

// ── Send To Playlist toggle reactivity ───────────────────────────────────────
// Uses a storage event listener so the toggle stays in sync if changed elsewhere.

const STORAGE_KEY = 'hs-sendToPlaylist';
const _s2pListeners = new Set<() => void>();
let _s2pSnapshot = getSendToPlaylist();

function _s2pSubscribe(cb: () => void): () => void {
  _s2pListeners.add(cb);
  const onStorage = (e: StorageEvent) => { if (e.key === STORAGE_KEY) { _s2pSnapshot = getSendToPlaylist(); cb(); } };
  window.addEventListener('storage', onStorage);
  return () => { _s2pListeners.delete(cb); window.removeEventListener('storage', onStorage); };
}
function _s2pGetSnapshot(): boolean { return _s2pSnapshot; }

function useSendToPlaylist(): [boolean, (v: boolean) => void] {
  const value = useSyncExternalStore(_s2pSubscribe, _s2pGetSnapshot);
  const toggle = useCallback((v: boolean) => {
    setSendToPlaylist(v);
    _s2pSnapshot = v;
    _s2pListeners.forEach(fn => fn());
  }, []);
  return [value, toggle];
}

export const InlineAudioQueue: React.FC = () => {
  const { items } = useAudioGenQueue();
  const { t } = useTranslation();
  const currentSongId = usePlaybackSelector(s => s.currentTrack?.id ?? null);
  const [sendToPlaylist, setS2P] = useSendToPlaylist();

  const active = items.filter(i => i.status === 'loading-adapter' || i.status === 'generating');

  const queued = items.filter(i => i.status === 'pending');
  const finished = useMemo(() => items
    .filter(i => i.status === 'succeeded' || i.status === 'failed')
    .reverse(), [items]);
  const finishedRows = useMemo(() => groupBatches(finished), [finished]);

  const pendingCount = queued.length;
  const finishedCount = finished.length;
  const failedCount = items.filter(i => i.status === 'failed').length;

  // The track the player holds is keyed by `songId || id` (audioQueueItemToTrack),
  // so comparing against item.id alone never matched a COMPLETED item — the one
  // case that can be playing. The row then showed Play while it was playing.
  const isPlaying = useCallback(
    (item: AudioQueueItem) => currentSongId != null && currentSongId === (item.songId || item.id),
    [currentSongId]);

  const handlePlay = useCallback((item: AudioQueueItem) => {
    if (!item.audioUrl) return;
    // The current track pauses/resumes in place; reloading it would restart it.
    if (isPlaying(item)) { togglePlay(); return; }
    // Batch boxes can bring non-adjacent jobs together. Snapshot the displayed order.
    const tracks = finishedRows.flatMap(row => row.kind === 'batch' ? row.items : [row.item])
      .filter(i => i.status === 'succeeded' && i.audioUrl)
      .map(audioQueueItemToTrack);
    playFromList(audioQueueItemToTrack(item), tracks, 'lireek-queue');
  }, [isPlaying, finishedRows]);

  const handleDownload = useCallback((item: AudioQueueItem) => {
    if (!item.audioUrl) return;
    const song: Song = {
      id: item.songId || item.id,
      title: item.generation.title || 'Untitled',
      lyrics: '',
      style: item.generation.caption || '',
      caption: item.generation.caption || '',
      audioUrl: item.audioUrl,
      masteredAudioUrl: item.masteredAudioUrl || '',
      noAdapterAudioUrl: item.noAdapterAudioUrl || '',
      coverUrl: item.coverUrl || item.artistImageUrl || '',
      duration: item.audioDuration || 0,
      artistName: item.artistName || '',
      tags: [],
    };
    downloadTrack(song);
  }, []);

  // Send To Playlist toggle — always visible at top
  const sendToPlaylistRow = (
    <div className="flex items-center justify-between px-2 py-1.5">
      <span className="flex items-center gap-1.5 text-[10px] font-semibold text-zinc-500 dark:text-zinc-400 uppercase tracking-wider">
        <ListPlus className="w-3 h-3" />
        {t('lyric.sendToPlaylist')}
      </span>
      <ToggleSwitch checked={sendToPlaylist} onChange={setS2P} accentColor="pink" />
    </div>
  );

  if (items.length === 0) {
    return (
      <div className="px-2">
        {sendToPlaylistRow}
        <div className="flex flex-col items-center justify-center py-6 text-center px-4">
          <Music className="w-5 h-5 text-zinc-600 mb-2" />
          <p className="text-xs text-zinc-500">{t('lyric.noQueuedGenerations')}</p>
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-1 px-2">
      {sendToPlaylistRow}

      <div className="flex items-center justify-between px-1 py-1">
        <span className="text-[10px] font-semibold text-zinc-500 uppercase tracking-wider">
          {pendingCount > 0 && `${pendingCount} pending`}
          {pendingCount > 0 && finishedCount > 0 && ' · '}
          {finishedCount > 0 && `${finishedCount} done`}
        </span>
        <div className="flex items-center gap-2">
          {(active.length > 0 || queued.length > 0) && (
            <button onClick={async () => {
              if (!confirm('Reset the generation queue? All active and pending generations will be cancelled.')) return;
              try { await resetServerQueue(); } catch (err) { console.error('Queue reset failed:', err); }
            }}
              className="text-[10px] text-red-400/60 hover:text-red-400 transition-colors flex items-center gap-0.5"
              title="Force-reset the generation queue">
              <RotateCcw className="w-2.5 h-2.5" />
              Reset
            </button>
          )}
          {failedCount > 0 && (
            <button onClick={() => retryFailedInAudioQueue()}
              className="text-[10px] text-zinc-500 hover:text-emerald-400 transition-colors flex items-center gap-0.5"
              title="Put failed items back in the queue and run them again">
              <RotateCcw className="w-2.5 h-2.5" />
              Retry {failedCount}
            </button>
          )}
          {finishedCount > 0 && (
            <button onClick={clearFinishedFromAudioQueue}
              className="text-[10px] text-zinc-500 hover:text-red-400 transition-colors">
              {t('lyric.clearDone')}
            </button>
          )}
        </div>
      </div>

      {active.length > 0 && (
        <>
          <GroupLabel label="Active" color="text-pink-400" />
          <QueueRows rows={groupBatches(active)} isPlaying={isPlaying} onPlay={handlePlay} />
        </>
      )}

      {queued.length > 0 && (
        <>
          <GroupLabel label="Queued" color="text-zinc-600 dark:text-zinc-400" />
          <QueueRows rows={groupBatches(queued)} isPlaying={isPlaying} onPlay={handlePlay} />
        </>
      )}

      {finished.length > 0 && (
        <>
          <GroupLabel label="Completed" color="text-green-400" />
          <QueueRows rows={finishedRows} isPlaying={isPlaying} onPlay={handlePlay} onDownload={handleDownload} />
        </>
      )}

    </div>
  );
};

const fmtClock = (sec: number) => formatClock(sec);

/** Audio seconds per second of generation, the number that says how fast
 *  a render really was. Absent until both sides are known. */
function fmtRatio(audioSec: number, elapsedSec: number): string {
  return audioSec > 0 && elapsedSec > 0 ? `${formatDecimal((audioSec / elapsedSec), 1)}×` : '';
}

type QueueRow = { kind: 'item'; item: AudioQueueItem } | { kind: 'batch'; id: string; items: AudioQueueItem[] };

/** Items that rendered in one server batch (YuE2 queue coalescing), or were
 *  planned in one ACE LM pass, sit in one box, in list order; a batch that
 *  only has one item here is a row. */
function groupBatches(list: AudioQueueItem[]): QueueRow[] {
  const rows: QueueRow[] = [];
  const boxes = new Map<string, { kind: 'batch'; id: string; items: AudioQueueItem[] }>();
  for (const item of list) {
    if (!item.batchId) { rows.push({ kind: 'item', item }); continue; }
    let box = boxes.get(item.batchId);
    if (!box) { box = { kind: 'batch', id: item.batchId, items: [] }; boxes.set(item.batchId, box); rows.push(box); }
    box.items.push(item);
  }
  return rows.map(r => (r.kind === 'batch' && r.items.length === 1 ? { kind: 'item', item: r.items[0] } : r));
}

interface RowsProps {
  rows: QueueRow[];
  isPlaying: (item: AudioQueueItem) => boolean;
  onPlay: (item: AudioQueueItem) => void;
  onDownload?: (item: AudioQueueItem) => void;
}

const QueueRows: React.FC<RowsProps> = ({ rows, isPlaying, onPlay, onDownload }) => (
  <>
    {rows.map(row => row.kind === 'item'
      ? <QueueItemRow key={row.item.id} item={row.item} isPlayingInMain={isPlaying(row.item)} onPlay={onPlay} onDownload={onDownload} />
      : <BatchBox key={row.id} items={row.items} isPlaying={isPlaying} onPlay={onPlay} onDownload={onDownload} />)}
  </>
);

/** One box per batch: the time the whole batch took, the audio it produced
 *  in total and the ratio of the two. Members show only their own length. */
const BatchBox: React.FC<Omit<RowsProps, 'rows'> & { items: AudioQueueItem[] }> = ({ items, isPlaying, onPlay, onDownload }) => {
  // An ACE LM batch only shared its planning pass; its songs render one by one.
  const planned = items.some(i => i.batchKind === 'lm');
  const elapsed = planned
    ? items.reduce((n, i) => n + (i.elapsed || 0), 0)
    : Math.max(0, ...items.map(i => i.elapsed || 0));
  const done = items.filter(i => i.status === 'succeeded');
  const total = done.reduce((n, i) => n + (i.audioDuration || 0), 0);
  const running = items.some(i => i.status === 'generating' || i.status === 'loading-adapter');
  const ratio = done.length === items.length ? fmtRatio(total, elapsed) : '';
  return (
    <div className={`rounded-lg border ${running ? 'border-pink-500/30' : 'border-green-500/30'} bg-white/[0.03] p-1 space-y-1`}>
      <div className="flex items-center justify-between px-2 pt-0.5">
        <span className="text-[9px] font-bold uppercase tracking-widest text-zinc-500">
          Batch of {items.length}{planned ? ' · planned together' : running ? ' · rendering together' : ''}
        </span>
        <span className="flex items-center gap-1.5 text-[10px] font-mono">
          {elapsed > 0 && <span className="text-zinc-500" title="Time the whole batch took">⏱{fmtClock(elapsed)}</span>}
          {total > 0 && <span className="text-zinc-600" title="Audio produced by the batch">🎵{fmtClock(total)}</span>}
          {ratio && <span className="text-emerald-400/80" title="Audio seconds per second of generation">{ratio}</span>}
        </span>
      </div>
      {items.map(item => (
        <QueueItemRow key={item.id} item={item} isPlayingInMain={isPlaying(item)} onPlay={onPlay} onDownload={onDownload} inBatch />
      ))}
    </div>
  );
};

const GroupLabel = memo<{ label: string; color: string }>(({ label, color }) => (
  <p className={`text-[9px] font-bold uppercase tracking-widest ${color} px-1 pt-2 pb-0.5`}>
    {label}
  </p>
));

interface QueueItemRowProps {
  item: AudioQueueItem;
  isPlayingInMain: boolean;
  onPlay: (item: AudioQueueItem) => void;
  onDownload?: (item: AudioQueueItem) => void;
  /** Inside a BatchBox: the box carries the time and ratio, the row only its length. */
  inBatch?: boolean;
}

const QueueItemRow: React.FC<QueueItemRowProps> = ({ item, isPlayingInMain, onPlay, onDownload, inBatch }) => {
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

  const borderColor = isSucceeded ? 'border-green-500/20'
    : isFailed ? 'border-red-500/20'
    : isRunning ? 'border-pink-500/20'
    : 'border-zinc-200 dark:border-white/5';

  return (
    <div className={`rounded-lg border ${borderColor} bg-white/[0.02] px-3 py-2 transition-all ${isPlayingInMain ? 'ring-1 ring-pink-500/40 bg-pink-500/5' : ''}`}>
      <div className="flex items-center gap-2">
        <div className="flex-shrink-0">
          {isPending && <div className="w-2 h-2 rounded-full bg-zinc-500" />}
          {isRunning && <Loader2 className="w-3.5 h-3.5 text-pink-400 animate-spin" />}
          {isSucceeded && item.audioUrl ? (
            <button onClick={() => onPlay(item)}
              className={`p-0.5 rounded-full transition-colors ${isPlayingInMain ? 'bg-green-500/20 text-green-300' : 'text-green-400 hover:bg-green-500/20'}`}
              title={isPlayingInMain ? 'Playing' : 'Play'}>
              {isPlayingInMain ? <Square className="w-3 h-3" /> : <Play className="w-3 h-3" />}
            </button>
          ) : isSucceeded ? (
            <CheckCircle2 className="w-3.5 h-3.5 text-green-400" />
          ) : null}
          {isFailed && <XCircle className="w-3.5 h-3.5 text-red-400" />}
        </div>

        <div className="flex-1 min-w-0">
          <p className={`text-xs font-medium truncate ${isPlayingInMain ? 'text-pink-300' : 'text-zinc-800 dark:text-zinc-200'}`}>
            {item.generation.title || 'Untitled'}
          </p>
          <p className="text-[10px] text-zinc-500 truncate">{disguiseArtist(item.artistName || '')}</p>
        </div>

        <div className="flex items-center gap-1 flex-shrink-0">
          {elapsedStr && !inBatch && (
            <span className="text-[10px] text-zinc-500 font-mono" title="Generation time">
              ⏱{elapsedStr}
            </span>
          )}
          {isSucceeded && durationStr && (
            <span className="text-[10px] text-zinc-600 font-mono" title="Track duration">
              🎵{durationStr}
            </span>
          )}
          {!inBatch && ratioStr && (
            <span className="text-[10px] text-emerald-400/80 font-mono" title="Audio seconds per second of generation">
              {ratioStr}
            </span>
          )}
          {isPending && (
            <button onClick={() => removeFromAudioQueue(item.id)}
              className="p-0.5 rounded hover:bg-red-500/20 text-zinc-500 hover:text-red-400 transition-colors"
              title="Remove from queue">
              <X className="w-3 h-3" />
            </button>
          )}
          {isRunning && (
            <button onClick={() => forceFailQueueItem(item.id)}
              className="p-0.5 rounded hover:bg-red-500/20 text-zinc-500 hover:text-red-400 transition-colors"
              title="Dismiss stuck item">
              <X className="w-3 h-3" />
            </button>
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
                <button onClick={() => onDownload?.(item)}
                  className="p-0.5 rounded hover:bg-emerald-500/20 text-zinc-500 hover:text-emerald-400 transition-colors"
                  title="Download Audio">
                  <Download className="w-3 h-3" />
                </button>
              )}
            </>
          )}
        </div>
      </div>

      {isRunning && (
        <div className="mt-1.5 space-y-1">
          <div className="h-1 rounded-full bg-white/10 overflow-hidden">
            <div className={`h-full bg-gradient-to-r from-pink-500 to-purple-600 transition-all duration-500 ${!item.progress ? 'animate-pulse opacity-40 w-full' : ''}`}
              style={item.progress ? { width: `${item.progress}%` } : undefined} />
          </div>
          <div className="flex items-center justify-between">
            <span className="text-[9px] text-zinc-500">{item.stage || 'Processing…'}</span>
            {item.progress !== undefined && item.progress > 0 && (
              <span className="text-[9px] font-bold text-pink-400">{Math.round(item.progress)}%</span>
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
      {isRunning && item.mm3Streaming && item.jobId && (
        <Mm3StreamStatus jobId={item.jobId} interleaved={item.mm3Interleaved ?? null} />
      )}

      {isFailed && item.error && (
        <p className="mt-1 text-[9px] text-red-400 break-words">{item.error}</p>
      )}
    </div>
  );
};

const QueueAddToPlaylistBtn = memo<{ item: AudioQueueItem }>(({ item }) => {
  const playlist = usePlaylist();
  const inPlaylist = playlist.isIn(item.songId || item.id);

  const toggle = () => {
    const resolvedId = item.songId || item.id;
    if (inPlaylist) { playlist.remove(resolvedId); }
    else {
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
    <button onClick={toggle}
      className={`p-0.5 rounded transition-colors ${inPlaylist ? 'text-pink-400 bg-pink-500/10' : 'text-zinc-600 hover:text-pink-400 hover:bg-pink-500/10'}`}
      title={inPlaylist ? 'Remove from playlist' : 'Add to playlist'}>
      {inPlaylist ? <Check className="w-3 h-3" /> : <ListPlus className="w-3 h-3" />}
    </button>
  );
});
