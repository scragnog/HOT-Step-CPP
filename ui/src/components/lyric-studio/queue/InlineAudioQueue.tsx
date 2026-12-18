import { logError } from '@/utils/log';
/**
 * InlineAudioQueue.tsx — Inline audio generation queue display.
 * Shows active, pending, and completed audio generation jobs from the audioGenQueueStore.
 *
 * Order: Active (generating/loading) → Queued (pending) → Completed (succeeded/failed, newest first)
 * Completed items play through the main player (onPlaySong).
 */

import React, { useCallback, useSyncExternalStore } from 'react';
import { useGlobalEvent } from '@/hooks/useGlobalEvent';
import { useTranslation } from 'react-i18next';
import { Music, ListPlus, RotateCcw } from 'lucide-react';
import { confirmAction } from '@/stores/confirmStore';
import { confirmResetQueue } from '@/utils/confirmations';
import {
  useAudioGenQueue,
  clearFinishedFromAudioQueue,
  retryFailedInAudioQueue,
  resetServerQueue,
  getSendToPlaylist,
  setSendToPlaylist,
} from '@/stores/audioGenQueueStore';
import type { AudioQueueItem } from '@/stores/audioGenQueueStore';
import type { Song } from '@/types';
import { downloadTrack } from '@/utils/audio/downloadTrack';
import {
  play as pbPlay,
  togglePlay,
  audioQueueItemToTrack,
  usePlaybackSelector,
} from '@/stores/playbackStore';
import { ToggleSwitch } from '@/components/global-bar/BarSection';
import { Mm3StreamStatus } from '@/components/player/Mm3StreamStatus';
import { groupBatches } from './queueRowsModel';
import { GroupLabel, QueueRows } from './QueueRows';

// ── Send To Playlist toggle reactivity ───────────────────────────────────────
// Uses a storage event listener so the toggle stays in sync if changed elsewhere.

const STORAGE_KEY = 'hs-sendToPlaylist';
const _s2pListeners = new Set<() => void>();
let _s2pSnapshot = getSendToPlaylist();

function _s2pSubscribe(cb: () => void): () => void {
  _s2pListeners.add(cb);
  return () => {
    _s2pListeners.delete(cb);
  };
}
function _s2pGetSnapshot(): boolean {
  return _s2pSnapshot;
}
function _s2pPublish(value: boolean): void {
  if (value === _s2pSnapshot) return;
  _s2pSnapshot = value;
  _s2pListeners.forEach((fn) => fn());
}

function useSendToPlaylist(): [boolean, (v: boolean) => void] {
  const value = useSyncExternalStore(_s2pSubscribe, _s2pGetSnapshot);
  useGlobalEvent('storage', (e) => {
    if (e.key === STORAGE_KEY) _s2pPublish(getSendToPlaylist());
  });
  const toggle = useCallback((v: boolean) => {
    setSendToPlaylist(v);
    _s2pPublish(v);
  }, []);
  return [value, toggle];
}

export const InlineAudioQueue: React.FC = () => {
  const { items } = useAudioGenQueue();
  const { t } = useTranslation();
  const currentSongId = usePlaybackSelector((s) => s.currentTrack?.id ?? null);
  const [sendToPlaylist, setS2P] = useSendToPlaylist();

  const active = items.filter((i) => i.status === 'loading-adapter' || i.status === 'generating');

  const queued = items.filter((i) => i.status === 'pending');
  const finished = items
    .filter((i) => i.status === 'succeeded' || i.status === 'failed')
    .slice()
    .reverse();

  const pendingCount = queued.length;
  const finishedCount = finished.length;
  const failedCount = items.filter((i) => i.status === 'failed').length;

  // The track the player holds is keyed by `songId || id` (audioQueueItemToTrack),
  // so comparing against item.id alone never matched a COMPLETED item — the one
  // case that can be playing. The row then showed Play while it was playing.
  const isPlaying = useCallback(
    (item: AudioQueueItem) => currentSongId != null && currentSongId === (item.songId || item.id),
    [currentSongId],
  );

  const handlePlay = useCallback(
    (item: AudioQueueItem) => {
      if (!item.audioUrl) return;
      // The current track pauses/resumes in place; reloading it would restart it.
      if (isPlaying(item)) {
        togglePlay();
        return;
      }
      pbPlay(audioQueueItemToTrack(item));
    },
    [isPlaying],
  );

  const renderStreamStatus = useCallback(
    (item: AudioQueueItem) =>
      item.jobId ? (
        <Mm3StreamStatus jobId={item.jobId} interleaved={item.mm3Interleaved ?? null} />
      ) : null,
    [],
  );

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
            <button
              onClick={async () => {
                const ok = await confirmAction(
                  confirmResetQueue({ count: active.length + queued.length }),
                );
                if (!ok) return;
                try {
                  await resetServerQueue();
                } catch (err) {
                  logError('InlineAudioQueue', 'Queue reset failed:', err);
                }
              }}
              className="text-[10px] text-red-400/60 hover:text-red-400 transition-colors flex items-center gap-0.5"
              data-tooltip="Force-reset the generation queue"
            >
              <RotateCcw className="w-2.5 h-2.5" />
              Reset
            </button>
          )}
          {failedCount > 0 && (
            <button
              onClick={() => retryFailedInAudioQueue()}
              className="text-[10px] text-zinc-500 hover:text-emerald-400 transition-colors flex items-center gap-0.5"
              data-tooltip="Put failed items back in the queue and run them again"
            >
              <RotateCcw className="w-2.5 h-2.5" />
              Retry {failedCount}
            </button>
          )}
          {finishedCount > 0 && (
            <button
              onClick={clearFinishedFromAudioQueue}
              className="text-[10px] text-zinc-500 hover:text-red-400 transition-colors"
            >
              {t('lyric.clearDone')}
            </button>
          )}
        </div>
      </div>

      {active.length > 0 && (
        <>
          <GroupLabel label="Active" color="text-pink-400" />
          <QueueRows
            rows={groupBatches(active)}
            isPlaying={isPlaying}
            onPlay={handlePlay}
            renderStreamStatus={renderStreamStatus}
          />
        </>
      )}

      {queued.length > 0 && (
        <>
          <GroupLabel label="Queued" color="text-zinc-600 dark:text-zinc-400" />
          <QueueRows
            rows={groupBatches(queued)}
            isPlaying={isPlaying}
            onPlay={handlePlay}
            renderStreamStatus={renderStreamStatus}
          />
        </>
      )}

      {finished.length > 0 && (
        <>
          <GroupLabel label="Completed" color="text-green-400" />
          <QueueRows
            rows={groupBatches(finished)}
            isPlaying={isPlaying}
            onPlay={handlePlay}
            onDownload={handleDownload}
            renderStreamStatus={renderStreamStatus}
          />
        </>
      )}
    </div>
  );
};
