// useYue2CaptionSource.ts — THIS album's YuE2 caption source: the training
// dataset the album is built on, its captured tracks, and whether the album's
// preset names an adapter.
//
// The dataset is resolved by the album's lyrics-set id
// (training_datasets.lyrics_set_id server-side) — not the adapter the engine
// happens to be holding, and not the adapter's own run manifest either: both
// break when a run folder moves or its prepared cache is swept, and neither has
// anything to do with the dataset the album is actually built on.
//
// The preset is still fetched, but only to know whether the album has an
// adapter — that decides the default caption mode (Automatic vs Custom), since
// a base-model render has no adapter to be in-distribution for even when the
// album's dataset itself has captions.

import { useCallback, useEffect, useState } from 'react';
import { useAsyncEffect } from '@/hooks/useAsyncEffect';
import type { AlbumPreset } from '@/services/lireekApi';
import { readSnapshot } from '@/queries/cover-lyrics/reads';
import { useBackendStore } from '@/stores/backendStore';
import {
  YUE2_BACKEND_ID,
  ensureYue2CaptionSource,
  yue2PresetAdapterPath,
  type Yue2SourceTrack,
} from '@/utils/lyrics/yue2CaptionSource';

export interface Yue2CaptionSource {
  datasetId: string;
  datasetName: string;
  hasAdapter: boolean;
  tracks: Yue2SourceTrack[];
}

const EMPTY: Yue2CaptionSource = { datasetId: '', datasetName: '', hasAdapter: false, tracks: [] };

export function useYue2CaptionSource(yue2Mode: boolean, lyricsSetId: number): Yue2CaptionSource {
  const catalogue = useBackendStore((s) => s.models[YUE2_BACKEND_ID] ?? null);
  const fetchModels = useBackendStore((s) => s.fetchModels);
  const [tracks, setTracks] = useState<Yue2SourceTrack[]>([]);
  const [dataset, setDataset] = useState<{ id: string; name: string } | null>(null);
  const [hasAdapter, setHasAdapter] = useState(false);

  useEffect(() => {
    if (yue2Mode && !catalogue) void fetchModels(YUE2_BACKEND_ID);
  }, [yue2Mode, catalogue, fetchModels]);

  // Leaving YuE2 mode drops the source it was showing. Render-time, so the
  // MM3 view never paints YuE2 rows, and guarded so it runs once.
  if (!yue2Mode && (dataset !== null || tracks.length > 0 || hasAdapter)) {
    setDataset(null);
    setTracks([]);
    setHasAdapter(false);
  }

  const loadSource = useCallback(
    async (signal: AbortSignal) => {
      if (!yue2Mode || !lyricsSetId) return;
      try {
        const { preset } = await readSnapshot<{ preset: AlbumPreset | null }>(
          'lireek',
          `/lireek/lyrics-sets/${lyricsSetId}/preset`,
          { signal },
          0,
        );
        if (signal.aborted) return;
        setHasAdapter(!!yue2PresetAdapterPath(preset));
      } catch {
        if (signal.aborted) return;
        setHasAdapter(false);
      }
      const src = await ensureYue2CaptionSource({ lyricsSet: lyricsSetId });
      if (signal.aborted) return;
      setDataset(src.datasetId ? { id: src.datasetId, name: src.datasetName } : null);
      setTracks(src.tracks);
    },
    [yue2Mode, lyricsSetId],
  );
  useAsyncEffect(loadSource);

  if (!yue2Mode) return EMPTY;
  return {
    datasetId: dataset?.id ?? '',
    datasetName: dataset?.name ?? '',
    hasAdapter,
    tracks,
  };
}
