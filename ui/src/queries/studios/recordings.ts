// recordings.ts — the read behind Lyric Studio's Recordings tab.
//
// The tab used to own this loop in an effect: for every lyric generation, read
// its audio rows, then resolve a job status for each row that has no stored
// URL, and group the result. That is a server read with a cache identity of its
// own, so it lives here and the component observes it with
// useQuery.
//
// Key identity: the generation ids plus the filter, album and refresh inputs.
// Titles/captions ride along in the queryFn's closure because they are the same
// rows the ids name; a title-only edit does not change which recordings exist.

import { queryOptions } from '@tanstack/react-query';
import { queryClient } from '@/queries/client';
import { serverKey } from '@/queries/keys';
import { generationStatusOptions } from '@/queries/shell-queue/queue';
import { lireekApi, type AudioGeneration, type Generation } from '@/services/lireekApi';
import { logDebug, logError, logWarn } from '@/utils/log';
import type { Song } from '@/types';

export interface SongGroup {
  generation: Generation;
  audioGens: AudioGeneration[];
  songs: Song[];
}

export interface RecordingsQuery {
  filterGenerationId?: number | null;
  lyricsSetId?: number | null;
  /** Cache-bust inputs: the parent's refresh and the tab's local one. */
  refreshKey?: number;
  localRefreshKey?: number;
}

export const recordingsOptions = (generations: Generation[], query: RecordingsQuery = {}) =>
  queryOptions({
    queryKey: serverKey('studios/recordings', {
      auth: true,
      filters: {
        ids: generations
          .map((g) => g.id)
          .sort((a, b) => a - b)
          .join(','),
        filter: query.filterGenerationId ?? null,
        set: query.lyricsSetId ?? null,
        refresh: query.refreshKey ?? 0,
        local: query.localRefreshKey ?? 0,
      },
    }),
    queryFn: ({ signal }) => loadRecordingGroups(generations, query, signal),
  });

async function loadRecordingGroups(
  generations: Generation[],
  query: RecordingsQuery,
  signal: AbortSignal,
): Promise<SongGroup[]> {
  const filterGenerationId = query.filterGenerationId ?? null;
  const lyricsSetId = query.lyricsSetId ?? null;
  let gens = filterGenerationId
    ? generations.filter((g) => g.id === filterGenerationId)
    : generations;
  // Songs from other albums rendered as this one ("Render as"/"Render from").
  if (lyricsSetId && !filterGenerationId) {
    try {
      const { generations: foreign } = await lireekApi.getRenderedAs(lyricsSetId, { signal });
      gens = [...gens, ...foreign];
    } catch {
      /* older server: own songs only */
    }
  }

  const results: SongGroup[] = [];
  // Counted, not logged per row: a stale album can hold dozens of these, and one
  // warning per job drowned the page (">1500 lines" reports on big libraries).
  let unresolved = 0;
  for (const gen of gens) {
    try {
      const res = await lireekApi.getAudioGenerations(gen.id, lyricsSetId ?? undefined, { signal });
      if (res.audio_generations.length === 0) continue;
      const songs: Song[] = [];
      for (const ag of res.audio_generations) {
        // Prefer the URL Lireek already stored.
        if (ag.audio_url) {
          songs.push({
            id: ag.hotstep_job_id || `ag-${ag.id}`,
            title: gen.title || 'Untitled',
            style: gen.caption || '',
            caption: gen.caption || '',
            lyrics: gen.lyrics || '',
            coverUrl: ag.cover_url || '',
            duration: gen.duration || 0,
            tags: [],
            audioUrl: ag.audio_url,
            masteredAudioUrl: ag.mastered_audio_url || '',
            created_at: ag.created_at,
          });
          continue;
        }
        // Fallback: ask the job for its finished audio, then remember it.
        try {
          const status = await queryClient.query({
            ...generationStatusOptions(ag.hotstep_job_id, { signal }),
            staleTime: 0,
          });
          if (status?.status === 'succeeded' && status.result?.audioUrls) {
            for (const audioUrl of status.result.audioUrls) {
              songs.push({
                id: ag.hotstep_job_id,
                title: gen.title || 'Untitled',
                style: gen.caption || '',
                caption: gen.caption || '',
                lyrics: gen.lyrics || '',
                coverUrl: '',
                duration: status.result.duration || 0,
                tags: [],
                audioUrl,
                masteredAudioUrl: status.result.masteredAudioUrl || '',
                noAdapterAudioUrl: status.result.noAdapterAudioUrl || '',
                created_at: ag.created_at,
              });
            }
          }
          const firstUrl = status.result?.audioUrls?.[0];
          if (firstUrl) {
            lireekApi.resolveAudioGeneration(ag.hotstep_job_id, firstUrl).catch(() => {});
          }
        } catch {
          unresolved++;
          logDebug('RecordingsTab', `could not resolve job ${ag.hotstep_job_id}`);
        }
      }
      if (songs.length > 0)
        results.push({ generation: gen, audioGens: res.audio_generations, songs });
    } catch (err) {
      if (signal.aborted) return results;
      logError('RecordingsTab', `Failed to get audio gens for gen ${gen.id}:`, err);
    }
  }
  if (unresolved > 0) logWarn('RecordingsTab', `could not resolve ${unresolved} recording job(s)`);
  return results;
}
