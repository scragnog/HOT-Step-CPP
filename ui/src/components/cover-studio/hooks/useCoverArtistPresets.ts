// useCoverArtistPresets.ts — Cover Studio: extracted from CoverStudio.tsx.

import { useEffect, useRef } from 'react';
import { lireekApi, type Artist, type AlbumPreset } from '../../../services/lireekApi';
import { coverLyricWorkflowApi as workflowApi } from '@/queries/cover-lyrics/workflows';
import type { useCoverStudioState } from './useCoverStudioState';
import type { useCoverSheetPrep } from './useCoverSheetPrep';

type Deps = Pick<
  ReturnType<typeof useCoverStudioState> &
  ReturnType<typeof useCoverSheetPrep>,
  'token' | 'gp' | 'setSelectedArtistId' | 'setSelectedPreset' | 'setArtistCaption' | 'sourceKeyRef' | 'captionRequestRef' | 'captionJobRef' | 'fillCaption'
>;

export function useCoverArtistPresets(st: Deps) {
  const {
  token, gp, setSelectedArtistId, setSelectedPreset, setArtistCaption, sourceKeyRef,
  captionRequestRef, captionJobRef, fillCaption,
  } = st;
  // ── Apply preset to global UI (adapter bar + mastering reference) ──
  const applyPresetToGlobal = (preset: AlbumPreset | null) => {
    // Only sync the adapter path — never override user's manual scale/group-scale settings
    if (preset?.adapter_path) {
      gp.setAdapter(preset.adapter_path);
    }
    if (preset?.reference_track_path) {
      gp.setMasteringReference(preset.reference_track_path);
    }
  };

  // ── Artist preset loading ──
  const presetRequestRef = useRef(0);
  useEffect(
    () => () => {
      presetRequestRef.current++;
    },
    [],
  );
  const loadArtistPresets = async (artist: Artist) => {
    const request = ++presetRequestRef.current;
    const source = sourceKeyRef.current;
    const current = () => request === presetRequestRef.current && sourceKeyRef.current === source;
    try {
      const [{ lyrics_sets: allSets }, { presets }] = await Promise.all([
        lireekApi.listLyricsSets(),
        lireekApi.listAllPresets(),
      ]);
      const lyrics_sets = allSets.filter((ls) => ls.artist_id === artist.id);
      const bySet = new Map(presets.map((p) => [p.lyrics_set_id, p]));
      const results = lyrics_sets.map((ls) => ({
        lsId: ls.id,
        album: ls.album || String(ls.id),
        preset: bySet.get(ls.id) ?? null,
      }));
      if (!current()) return;
      // Find caption — waterfall: generations → profiles → LLM
      await fillCaption(artist.id, lyrics_sets, current);
      if (!current()) return;
      // Pick adapter preset — use first album with adapter (don't override cover settings)
      const withAdapter = results.find((p) => p.preset?.adapter_path);
      if (withAdapter?.preset) {
        setSelectedPreset(withAdapter.preset);
        applyPresetToGlobal(withAdapter.preset);
      } else {
        setSelectedPreset(results[0]?.preset || null);
      }
    } catch {
      if (current()) {
        setSelectedPreset(null);
        setArtistCaption('');
      }
    }
  };

  const handleSelectArtist = async (artist: Artist) => {
    captionRequestRef.current++;
    if (captionJobRef.current && token)
      void workflowApi.cancel(captionJobRef.current).catch(() => {});
    setSelectedArtistId(artist.id);
    await loadArtistPresets(artist);
  };


  return {
    applyPresetToGlobal, presetRequestRef, handleSelectArtist,
  };
}
