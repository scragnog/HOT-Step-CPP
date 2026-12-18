// useSongCacheEvents.ts — every way a song row changes outside a mutation.
//
// Split out of `useAppRuntime` (item 103). Completing a render, finishing a
// post-process, reverting it, renaming from the shared menu and a reconnect
// after a dropped stream all patch the same cache entry; keeping them in one
// hook is what makes "one owner per read" true for the library as well.
//
// A shell that keeps its own copy of a song (a details panel) hears every patch
// through `onSongPatch` as well, read through a ref so it may change per render.

import { useCallback, useEffect } from 'react';
import type { QueryClient } from '@tanstack/react-query';
import { logDebug, logWarn } from '@/utils/log';
import { apiClient } from '../../services/httpClient';
import { bridgeEvents } from '../../queries/sseBridge';
import { invalidateSongs, patchLibrary, patchSong } from '../../queries/shell-queue/songs';
import { SONG_VIEWS } from '../../queries/keys';
import { useAppEvent } from '@/hooks/useAppEvent';
import { useLatest } from '@/hooks/useLatest';
import type { AppSettings } from '../appSettings';
import type { Song } from '../../types';

interface SongCacheEventsOptions {
  queryClient: QueryClient;
  settings: AppSettings;
  onSongPatch?: (songId: string, patch: Partial<Song>) => void;
}

export function useSongCacheEvents({ queryClient, settings, onSongPatch }: SongCacheEventsOptions) {
  const patchRef = useLatest(onSongPatch);

  // Song created callback — show it in the library now, then refetch every
  // song view (library, details, recent feeds).
  const handleSongCreated = useCallback(
    (song: Song) => {
      patchLibrary(queryClient, (prev) => [song, ...prev.filter((s) => s.id !== song.id)]);
      void invalidateSongs(queryClient);

      // Auto-extract drum stems + disco data for disco mode if setting enabled
      if (settings.discoKickExtract && song.id && !song.disco_data_url) {
        logDebug('useAppRuntime', `[Disco] Auto-extracting drum stems for song ${song.id}`);
        apiClient
          .post<{ status?: string }>(`/songs/${song.id}/extract-kick`, undefined, { silent: true })
          .then((data) => {
            if (data.status === 'started') {
              logDebug(
                'useAppRuntime',
                `[Disco] Stem extraction + analysis started for ${song.id}`,
              );
            }
          })
          .catch((err) => logWarn('useAppRuntime', '[Disco] Stem extraction failed:', err));
      }
    },
    [settings.discoKickExtract, queryClient],
  );

  useAppEvent('song-created', ({ song }) => {
    if (!song) return;
    handleSongCreated(song);
  });

  // Listen for cover art completion events (fired by SongList context menu)
  useAppEvent('cover-art-updated', ({ songId, coverUrl }) => {
    if (!songId || !coverUrl) return;
    const patch = { coverUrl, cover_url: coverUrl };
    void patchSong(queryClient, songId, patch);
    patchRef.current?.(songId, patch);
  });

  // Listen for post-processing completion (fired by postProcessStore after a
  // "Run Post-Processing" finishes). The song now has a mastered file, which
  // the player prefers and which makes the menu item disable itself.
  useAppEvent('song-postprocessed', ({ songId, masteredAudioUrl }) => {
    if (!songId || !masteredAudioUrl) return;
    const patch = { masteredAudioUrl, mastered_audio_url: masteredAudioUrl };
    void patchSong(queryClient, songId, patch);
    patchRef.current?.(songId, patch);
  });

  // ...and the reverse, when a processed version is thrown away.
  useAppEvent('song-postprocess-reverted', ({ songId }) => {
    if (!songId) return;
    const patch = { masteredAudioUrl: '', mastered_audio_url: '' };
    void patchSong(queryClient, songId, patch);
    patchRef.current?.(songId, patch);
  });

  // A rename from the shared song menu (SongActionsMenu) — already saved.
  useAppEvent('song-renamed', ({ songId, title }) => {
    if (!songId || !title) return;
    void patchSong(queryClient, songId, { title });
    patchRef.current?.(songId, { title });
  });

  // The library is the shared songs query. When the server comes back after a
  // drop (the shared /api/logs stream reopens), refetch every song view: songs
  // may have changed while this tab could not hear about it. The log lines
  // themselves are not parsed here.
  useEffect(
    () =>
      bridgeEvents(queryClient, {
        url: '/api/logs',
        reconnect: true,
        parse: (data: string) => data,
        map: () => undefined,
        reconnectInvalidate: SONG_VIEWS,
      }),
    [queryClient],
  );

  // A measured-metadata failure means a song row's BPM/key fields may have
  // changed server-side; refresh every song view when the server reports it.
  useEffect(
    () =>
      bridgeEvents<{ source?: string; text?: string }>(queryClient, {
        url: '/api/logs',
        map: (line) =>
          line?.source === 'server' && line.text === '[Generate] Measured missing BPM or key'
            ? { invalidate: SONG_VIEWS }
            : undefined,
      }),
    [queryClient],
  );

  return { handleSongCreated };
}
