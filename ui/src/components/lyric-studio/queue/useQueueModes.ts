/**
 * useQueueModes.ts — the data every bulk mode reads, wired once.
 *
 * Split out of `QueuePanel.tsx`. The panel used to open the
 * generation, preset and adapter queries and then hand their results to three
 * mode hooks; that wiring is the same whatever the panel renders, so it lives
 * here and the panel keeps the mode switch and the submission.
 *
 * The mode hooks are called unconditionally: each one is cheap and the queries
 * behind them are `enabled` on the open panel and the mode, so switching modes
 * does not remount anything.
 */

import { useCallback, useMemo } from 'react';
import { useQuery } from '@tanstack/react-query';
import { lmAdaptersOptions } from '@/queries/global-models/options';
import { snapshotOptions } from '@/queries/cover-lyrics/reads';
import { lireekApi } from '@/services/lireekApi';
import type { AlbumPreset, Artist, Generation, LyricsSet, Profile } from '@/services/lireekApi';
import type { QueueMode } from './queueSelectionModel';
import { useAudioBulkQueue } from './useAudioBulkQueue';
import { useFetchLyricsQueue } from './useFetchLyricsQueue';
import { usePresetBulkAssign } from './usePresetBulkAssign';

export interface QueueModesOptions {
  open: boolean;
  mode: QueueMode;
  /** The adapter folder from the params store; a change re-keys the observer. */
  lmAdapterFolder: string;
  artists: Artist[];
  lyricsSets: LyricsSet[];
  profiles: Profile[];
  selected: Set<number>;
  setSelected: React.Dispatch<React.SetStateAction<Set<number>>>;
  token?: string | null;
  showToast?: (msg: string) => void;
  onFetchComplete?: () => void;
}

export function useQueueModes({
  open,
  mode,
  lmAdapterFolder,
  artists,
  lyricsSets,
  profiles,
  selected,
  setSelected,
  token,
  showToast,
  onFetchComplete,
}: QueueModesOptions) {
  const generationQuery = useQuery({
    ...snapshotOptions<Generation[] | { generations: Generation[] }>(
      'lireek',
      '/lireek/generations/all',
    ),
    enabled: open && (mode === 'audio' || mode === 'generate'),
  });
  const gens = useMemo(
    () =>
      Array.isArray(generationQuery.data)
        ? generationQuery.data
        : (generationQuery.data?.generations ?? []),
    [generationQuery.data],
  );
  /** Generations per profile id. */
  const genCounts = useMemo(() => {
    const counts = new Map<number, number>();
    for (const generation of gens)
      counts.set(generation.profile_id, (counts.get(generation.profile_id) ?? 0) + 1);
    return counts;
  }, [gens]);

  const audioLoading = generationQuery.isPending;
  const audio = useAudioBulkQueue({
    gens,
    profiles,
    lyricsSets,
    artists,
    selected,
    setSelected,
    token,
    showToast,
  });

  const presetQuery = useQuery({
    ...snapshotOptions<{ presets: AlbumPreset[] }>('lireek', '/lireek/presets'),
    enabled: open,
  });
  const presetMap = useMemo(
    () => new Map((presetQuery.data?.presets ?? []).map((p) => [p.lyrics_set_id, p])),
    [presetQuery.data],
  );
  const presetsLoading = presetQuery.isFetching;

  const lmQuery = useQuery({
    ...lmAdaptersOptions(lmAdapterFolder),
    enabled: open && mode === 'presets',
  });
  const lmAdapterList = lmQuery.data?.adapters ?? [];

  const fetchLyrics = useFetchLyricsQueue({ token, lyricsSets, showToast, onFetchComplete });

  const { refetch: refetchPresets } = presetQuery;
  const { refetch: refetchGenerations } = generationQuery;
  const loadPresets = useCallback(async () => {
    await refetchPresets();
  }, [refetchPresets]);
  const loadAudioGenerations = useCallback(async () => {
    await refetchGenerations();
  }, [refetchGenerations]);
  const loadGenerationCounts = useCallback(async () => {
    await lireekApi.listAllGenerations();
  }, []);

  const presets = usePresetBulkAssign({
    presetMap,
    selected,
    setSelected,
    showToast,
    onApplied: loadPresets,
  });

  return {
    genCounts,
    genCountsLoading: generationQuery.isPending,
    audioLoading,
    audio,
    presetMap,
    presetsLoading,
    lmAdapterList,
    fetchLyrics,
    presets,
    loadPresets,
    loadAudioGenerations,
    loadGenerationCounts,
  };
}
