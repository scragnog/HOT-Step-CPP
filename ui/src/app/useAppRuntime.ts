// useAppRuntime.ts — the headless runtime every shell shares.
//
// Everything here ran inside App.tsx's AppContent before shells existed: queue
// resume and projection, opening live MM3 takes and handing them the play bar,
// song-cache patches from window events, the library refetch on reconnect,
// offline/restart detection, and the settings flags a Create render carries.
// A shell calls this once and renders however it likes. Must sit inside
// AuthProvider and QueryClientProvider; params come from the zustand store.
//
// Split into three runtimes in item 103 — presence, queue and song-cache
// events — plus the streaming-take cards. This file is the composition and the
// settings/create-params surface; it owns no effects of its own, and returns the
// same object shape as before so every shell stayed untouched.

import { useCallback, useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { useAuth } from '../context/AuthContext';
import { usePersistedState } from '@/hooks/usePersistedState';
import { useGlobalParamsStore } from '../stores/globalParamsStore';
import { DEFAULT_SETTINGS, type AppSettings } from './appSettings';
import { useQueueRuntime } from './runtime/useQueueRuntime';
import { useServerPresence } from './runtime/useServerPresence';
import { useSongCacheEvents } from './runtime/useSongCacheEvents';
import { useStreamingSongs } from './runtime/useStreamingSongs';
import type { UpdateRestartAttempt } from '../services/updatesApi';
import type { GenerationParams, Song } from '../types';

export interface AppRuntimeOptions {
  /** A shell that keeps its own copy of a song (a details panel) hears every
   *  cache patch here too. Read through a ref, so it may change every render. */
  onSongPatch?: (songId: string, patch: Partial<Song>) => void;
}

export function useAppRuntime({ onSongPatch }: AppRuntimeOptions = {}) {
  const { token } = useAuth();
  const queryClient = useQueryClient();
  const [settings, setSettings] = usePersistedState<AppSettings>('ace-settings', DEFAULT_SETTINGS);
  const [updateAttempt, setUpdateAttempt] = useState<UpdateRestartAttempt | null>(null);

  const { isOffline, isRestarting, setIsRestarting } = useServerPresence();
  const activeJobCount = useQueueRuntime(token || undefined);
  const { streamingSongs, streamingSong } = useStreamingSongs();
  const { handleSongCreated } = useSongCacheEvents({ queryClient, settings, onSongPatch });

  // Global params from context, merged with the content params a render carries
  // (from CreatePanel) and the settings flags. The Build by section tab starts
  // its session from the same params.
  // Only the assembler is read here; subscribing to individual knobs would
  // re-create enrichCreateParams on every slider move.
  const getGlobalParams = useGlobalParamsStore((s) => s.getGlobalParams);
  const enrichCreateParams = useCallback(
    (contentParams: Partial<GenerationParams>) => ({
      ...getGlobalParams(),
      ...contentParams,
      source: 'create',
      coResident: settings.coResident,
      cacheLmCodes: settings.cacheLmCodes,
      parallelWhisper: settings.parallelWhisper,
      parallelQualityEval: settings.parallelQualityEval,
      parallelCoverArt: settings.parallelCoverArt,
    }),
    [getGlobalParams, settings],
  );

  return {
    settings,
    setSettings,
    isOffline,
    isRestarting,
    setIsRestarting,
    updateAttempt,
    setUpdateAttempt,
    activeJobCount,
    streamingSongs,
    streamingSong,
    handleSongCreated,
    enrichCreateParams,
  };
}
