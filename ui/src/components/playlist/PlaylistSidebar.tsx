/**
 * PlaylistSidebar.tsx — Global playlist panel, rendered as a right-side sidebar.
 *
 * Replaces the floating playlist. Lives in App.tsx so it's accessible from any view.
 * Track list rendering adapted from the original FloatingPlaylist.
 */

import React, { useCallback, useMemo, useState } from 'react';
import { reportDownloadError, reportDownloadFailures } from '@/utils/audio/downloadFeedback';
import { useTranslation } from 'react-i18next';
import {
  Play,
  X,
  Trash2,
  ChevronUp,
  ChevronDown,
  Music,
  ListPlus,
  ListMusic,
  Square,
  DownloadCloud,
  Loader2,
} from 'lucide-react';
import { usePlaylist, type PlaylistItem } from '../../stores/playlistStore';
import {
  playFromList,
  togglePlay,
  playlistItemToTrack,
  usePlaybackSelector,
} from '../../stores/playbackStore';
import { downloadTrack, downloadAll } from '@/utils/audio/downloadTrack';
import { useAuth } from '../../context/AuthContext';
import type { Song } from '../../types';
import { useDisguiseMode } from '../../hooks/useDisguiseMode';
import { SongActionsMenu } from '@/components/shared/songs/SongActionsMenu';
import { songFromPlaylistItem } from '@/components/shared/songs/songActions/songShapes';
import { CoverImage } from '@/components/shared/songs/CoverImage';
import { formatClock } from '@/utils/format/format';
import { SwipeableRow } from './SwipeableRow';

interface PlaylistSidebarProps {
  /** Omitted when embedded — the host section owns the header. */
  onClose?: () => void;
  /** Rendered inside a tabbed section: no header row, actions move to the footer. */
  embedded?: boolean;
  /** Enable horizontal swipe gestures on playlist rows (mobile). */
  swipeEnabled?: boolean;
  /** Called when a row is swiped left past the threshold (delete). */
  onSwipeLeft?: (item: PlaylistItem) => void;
  /** Called when a row is swiped right past the threshold (remove). */
  onSwipeRight?: (item: PlaylistItem) => void;
}

export const PlaylistSidebar: React.FC<PlaylistSidebarProps> = ({
  onClose,
  embedded = false,
  swipeEnabled = false,
  onSwipeLeft,
  onSwipeRight,
}) => {
  const playlist = usePlaylist();
  const { t } = useTranslation();
  const currentSongId = usePlaybackSelector((s) => s.currentTrack?.id ?? null);
  const { disguiseArtist, disguiseTitle } = useDisguiseMode();
  const [downloading, setDownloading] = useState(false);
  const { token } = useAuth();

  /** Convert a PlaylistItem to a Song shape for the download utility. */
  const playlistItemToSong = useCallback(
    (item: PlaylistItem): Song => ({
      id: item.id,
      title: item.title || 'Untitled',
      style: item.style || '',
      caption: item.style || '',
      lyrics: '',
      audioUrl: item.audioUrl,
      masteredAudioUrl: item.masteredAudioUrl || '',
      coverUrl: item.coverUrl || '',
      duration: item.duration || 0,
      artistName: item.artistName || '',
      tags: [],
    }),
    [],
  );

  const handleDownloadAll = useCallback(async () => {
    if (downloading || playlist.items.length === 0 || !token) return;
    setDownloading(true);
    try {
      const songs = playlist.items.map(playlistItemToSong);
      const failures = await downloadAll(songs);
      reportDownloadFailures(failures);
    } catch (err) {
      reportDownloadError((err as Error).message);
    } finally {
      setDownloading(false);
    }
  }, [playlist.items, downloading, playlistItemToSong, token]);

  const handlePlay = useCallback(
    (item: PlaylistItem) => {
      const allTracks = playlist.items.map(playlistItemToTrack);
      const clickedTrack = playlistItemToTrack(item);
      // The current track pauses/resumes in place; reloading it would restart it.
      if (clickedTrack.id === currentSongId) {
        togglePlay();
        return;
      }
      playFromList(clickedTrack, allTracks, 'playlist');
    },
    [playlist.items, currentSongId],
  );

  // Play All always (re)installs the playlist as the queue and starts at the top.
  const handlePlayAll = useCallback(() => {
    playFromList(
      playlistItemToTrack(playlist.items[0]),
      playlist.items.map(playlistItemToTrack),
      'playlist',
    );
  }, [playlist.items]);

  const totalDuration = useMemo(
    () => formatClock(playlist.items.reduce((sum, i) => sum + (i.duration || 0), 0)),
    [playlist.items],
  );

  return (
    <div
      className={`flex flex-col h-full ${embedded ? '' : 'bg-zinc-50/80 dark:bg-zinc-950/80 backdrop-blur-sm'}`}
    >
      {/* Header — the embedded form gets its header from the enclosing tab strip */}
      {!embedded && (
        <div className="flex items-center justify-between px-4 py-3 border-b border-zinc-200 dark:border-white/5 flex-shrink-0">
          <div className="flex items-center gap-2">
            <ListMusic className="w-4 h-4 text-pink-400" />
            <span className="text-xs font-bold text-zinc-800 dark:text-zinc-200 uppercase tracking-wider">
              {t('playlist.title')}
            </span>
            {playlist.items.length > 0 && (
              <span className="text-[10px] text-zinc-500 font-normal">
                {playlist.items.length} · {totalDuration}
              </span>
            )}
          </div>
          <div className="flex items-center gap-1">
            {playlist.items.length > 0 && (
              <button
                onClick={handleDownloadAll}
                disabled={downloading}
                className="p-1 rounded-md text-zinc-600 hover:text-emerald-400 hover:bg-emerald-500/10 transition-colors disabled:opacity-40"
                aria-label={downloading ? 'Downloading...' : 'Download all tracks'} data-tooltip={downloading ? 'Downloading...' : 'Download all tracks'}
              >
                {downloading ? (
                  <Loader2 className="w-3 h-3 animate-spin" />
                ) : (
                  <DownloadCloud className="w-3 h-3" />
                )}
              </button>
            )}
            {playlist.items.length > 0 && (
              <button
                onClick={playlist.clear}
                className="p-1 rounded-md text-zinc-600 hover:text-red-400 hover:bg-red-500/10 transition-colors"
                aria-label={t('playlist.clearPlaylist')} data-tooltip={t('playlist.clearPlaylist')}
              >
                <Trash2 className="w-3 h-3" />
              </button>
            )}
            {onClose && (
              <button
                onClick={onClose}
                className="p-1 rounded-md text-zinc-500 hover:text-white hover:bg-white/10 transition-colors"
                aria-label={t('playlist.closePlaylist')} data-tooltip={t('playlist.closePlaylist')}
              >
                <X className="w-3 h-3" />
              </button>
            )}
          </div>
        </div>
      )}

      {playlist.needsImport && (
        <div className="px-3 py-2 border-b border-zinc-200 dark:border-white/10 text-xs text-zinc-600 dark:text-zinc-300">
          <p>Browser playlist found. Import it to save the ordered list on this installation.</p>
          <button
            className="mt-1 text-pink-500 hover:text-pink-400 underline"
            onClick={() => void playlist.importBrowserPlaylist()}
          >
            {playlist.replacingServer
              ? 'Import and replace saved playlist'
              : 'Import browser playlist'}
            {playlist.saveError ? ' (retry)' : ''}
          </button>
        </div>
      )}
      {playlist.saveError && (
        <div
          className="px-3 py-2 border-b border-red-300 dark:border-red-900 text-xs text-red-600 dark:text-red-300"
          role="alert"
        >
          <p>Playlist save failed: {playlist.saveError}. Your local edit is still visible.</p>
          {!playlist.needsImport && (
            <button className="mt-1 underline" onClick={() => void playlist.retryPlaylistSave()}>
              Reload and reapply
            </button>
          )}
        </div>
      )}
      {playlist.saving && (
        <div className="px-3 py-1 text-xs text-zinc-500" role="status">
          Saving playlist…
        </div>
      )}

      {/* Track list */}
      <div className="flex-1 min-h-0 overflow-y-auto scrollbar-hide">
        {playlist.items.length === 0 ? (
          <div className="flex flex-col items-center justify-center h-full text-center px-6 py-8 gap-3">
            <div className="w-14 h-14 rounded-full bg-white dark:bg-zinc-900 flex items-center justify-center border border-zinc-200 dark:border-white/5">
              <Music className="w-6 h-6 text-zinc-700" />
            </div>
            <div>
              <p className="text-xs text-zinc-500 font-medium mb-1">{t('playlist.empty')}</p>
              <p className="text-[10px] text-zinc-600 leading-relaxed max-w-[200px]">
                Click the <ListPlus className="w-3 h-3 inline text-pink-400" /> button next to any
                track to add it here.
              </p>
            </div>
          </div>
        ) : (
          <div className="divide-y divide-white/5">
            {playlist.items.map((item, idx) => {
              const isPlaying = currentSongId === item.id;
              const rowClassName = `group flex items-center gap-2 px-3 py-2 hover:bg-white/[0.04] transition-colors ${isPlaying ? 'bg-pink-500/10' : ''}`;
              const rowContent = (
                <>
                  {/* Track number / play button */}
                  <div className="w-6 flex-shrink-0 flex items-center justify-center">
                    <span
                      className={`text-[10px] font-mono group-hover:hidden ${isPlaying ? 'text-pink-400 font-bold' : 'text-zinc-600'}`}
                    >
                      {idx + 1}
                    </span>
                    <button
                      onClick={() => handlePlay(item)}
                      className="hidden group-hover:flex w-5 h-5 items-center justify-center rounded-full hover:bg-white/10 transition-colors"
                      aria-label={isPlaying ? 'Now Playing' : 'Play'} data-tooltip={isPlaying ? 'Now Playing' : 'Play'}
                    >
                      {isPlaying ? (
                        <Square className="w-2.5 h-2.5 text-pink-400" />
                      ) : (
                        <Play className="w-2.5 h-2.5 text-white ml-0.5" />
                      )}
                    </button>
                  </div>

                  {/* Cover art */}
                  <div className="w-9 h-9 rounded-md overflow-hidden flex-shrink-0 bg-zinc-100 dark:bg-zinc-800 flex items-center justify-center">
                    <CoverImage url={item.coverUrl} seed={item.id} iconSize={14} />
                  </div>

                  {/* Title / Artist */}
                  <div className="flex-1 min-w-0 cursor-pointer" onClick={() => handlePlay(item)}>
                    <p
                      className={`text-[11px] font-medium truncate leading-tight ${isPlaying ? 'text-pink-300' : 'text-zinc-800 dark:text-zinc-200'}`}
                    >
                      {disguiseTitle(item.title || 'Untitled')}
                    </p>
                    {item.artistName && (
                      <p className="text-[9px] text-zinc-500 truncate leading-tight">
                        {disguiseArtist(item.artistName)}
                      </p>
                    )}
                  </div>

                  {/* Actions — appear on hover between title and duration */}
                  <div className="hidden group-hover:flex items-center gap-0 flex-shrink-0">
                    {/* Download moved onto the shared menu; up/down/remove stay
                        out here because they reorder the playlist rather than
                        acting on the song. */}
                    <SongActionsMenu
                      song={songFromPlaylistItem(item)}
                      size={12}
                      className="!p-0.5"
                      onDownload={() =>
                        downloadTrack(
                          { ...songFromPlaylistItem(item), artistName: item.artistName || '' },
                          { artistName: item.artistName || '' },
                        )
                      }
                    />
                    <button
                      onClick={() => playlist.move(item.id, 'up')}
                      disabled={idx === 0}
                      className="p-0.5 text-zinc-600 hover:text-white transition-colors disabled:opacity-20"
                      aria-label={t('playlist.moveUp')} data-tooltip={t('playlist.moveUp')}
                    >
                      <ChevronUp className="w-3 h-3" />
                    </button>
                    <button
                      onClick={() => playlist.move(item.id, 'down')}
                      disabled={idx === playlist.items.length - 1}
                      className="p-0.5 text-zinc-600 hover:text-white transition-colors disabled:opacity-20"
                      aria-label={t('playlist.moveDown')} data-tooltip={t('playlist.moveDown')}
                    >
                      <ChevronDown className="w-3 h-3" />
                    </button>
                    <button
                      onClick={() => playlist.remove(item.id)}
                      className="p-0.5 text-zinc-600 hover:text-red-400 transition-colors ml-0.5"
                      aria-label={t('playlist.remove')} data-tooltip={t('playlist.remove')}
                    >
                      <X className="w-3 h-3" />
                    </button>
                  </div>

                  {/* Duration — always visible, pinned right */}
                  {item.duration && item.duration > 0 && (
                    <span className="text-[9px] text-zinc-600 font-mono flex-shrink-0 tabular-nums w-8 text-right ml-auto">
                      {formatClock(item.duration)}
                    </span>
                  )}
                </>
              );

              if (!swipeEnabled) {
                return (
                  <div key={item.id} className={rowClassName}>
                    {rowContent}
                  </div>
                );
              }

              return (
                <SwipeableRow
                  key={item.id}
                  item={item}
                  onSwipeLeft={onSwipeLeft}
                  onSwipeRight={onSwipeRight}
                >
                  <div className={rowClassName}>{rowContent}</div>
                </SwipeableRow>
              );
            })}
          </div>
        )}
      </div>

      {/* Footer */}
      {playlist.items.length > 0 && (
        <div className="flex items-center justify-between px-4 py-2 border-t border-zinc-200 dark:border-white/5 flex-shrink-0">
          <button
            onClick={handlePlayAll}
            className="flex items-center gap-1.5 text-[10px] font-semibold text-pink-400 hover:text-pink-300 transition-colors"
          >
            <Play className="w-3 h-3" /> {t('playlist.playAll')}
          </button>
          <div className="flex items-center gap-1">
            <span className="text-[9px] text-zinc-600 font-mono">{totalDuration}</span>
            {embedded && (
              <>
                <button
                  onClick={handleDownloadAll}
                  disabled={downloading}
                  className="p-1 rounded-md text-zinc-600 hover:text-emerald-400 hover:bg-emerald-500/10 transition-colors disabled:opacity-40"
                  aria-label={downloading ? 'Downloading...' : 'Download all tracks'} data-tooltip={downloading ? 'Downloading...' : 'Download all tracks'}
                >
                  {downloading ? (
                    <Loader2 className="w-3 h-3 animate-spin" />
                  ) : (
                    <DownloadCloud className="w-3 h-3" />
                  )}
                </button>
                <button
                  onClick={playlist.clear}
                  className="p-1 rounded-md text-zinc-600 hover:text-red-400 hover:bg-red-500/10 transition-colors"
                  aria-label={t('playlist.clearPlaylist')} data-tooltip={t('playlist.clearPlaylist')}
                >
                  <Trash2 className="w-3 h-3" />
                </button>
              </>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
