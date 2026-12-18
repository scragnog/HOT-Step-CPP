// songs.ts — library reads and writes, plus the snake_case → camelCase row
// normalizer every song response passes through.
import type { Song, UnifiedRecentSong } from '@/types';
import { songParams } from '@/utils/songs/params';
import type { FadeCurve, FadeKind } from '../../../../server/src/contracts/fade';
import { apiClient, type ReadOptions } from '../httpClient';
import { del, get, patch, post } from './client';

/** A song row as the server sends it: mostly snake_case, with the older
 *  camelCase aliases the normalizer still accepts. Known fields are typed;
 *  the index signature keeps newer server columns from breaking the shape. */
export interface SongWire {
  id: string;
  title?: string;
  lyrics?: string;
  style?: string;
  caption?: string;
  audio_url?: string;
  audioUrl?: string;
  cover_url?: string;
  coverUrl?: string;
  duration?: string | number;
  bpm?: number;
  key_scale?: string;
  time_signature?: string;
  tags?: string[];
  is_public?: boolean;
  dit_model?: string;
  backend?: string;
  generation_params?: string | Record<string, unknown>;
  generationParams?: Record<string, unknown>;
  metadata_overrides?: Song['metadata_overrides'];
  created_at?: string;
  mastered_audio_url?: string;
  masteredAudioUrl?: string;
  noadapter_audio_url?: string;
  noAdapterAudioUrl?: string;
  latent_url?: string;
  latentUrl?: string;
  quality_scores?: Song['quality_scores'];
}

/** Map DB snake_case fields to camelCase for component consumption */
export function normalizeSong(s: SongWire): Song {
  const gp = (() => {
    if (s.generationParams) return s.generationParams;
    // Through `songParams`, which owns the "corrupt column" policy: the old
    // `JSON.parse` here threw on one bad row and took the whole list with it.
    if (s.generation_params) return songParams(s);
    return undefined;
  })();

  return {
    id: s.id,
    title: s.title || '',
    lyrics: s.lyrics || '',
    style: s.style || '',
    caption: s.caption || s.style || '',
    audioUrl: s.audio_url || s.audioUrl || '',
    audio_url: s.audio_url,
    coverUrl: s.cover_url || s.coverUrl,
    cover_url: s.cover_url,
    duration: s.duration || 0,
    bpm: s.bpm,
    key_scale: s.key_scale,
    time_signature: s.time_signature,
    tags: s.tags || [],
    is_public: s.is_public,
    dit_model: s.dit_model,
    backend: s.backend,
    generation_params: s.generation_params,
    generationParams: gp as Song['generationParams'],
    metadata_overrides: s.metadata_overrides,
    created_at: s.created_at,
    createdAt: s.created_at ? new Date(s.created_at) : undefined,
    masteredAudioUrl: s.mastered_audio_url || s.masteredAudioUrl || '',
    mastered_audio_url: s.mastered_audio_url,
    noAdapterAudioUrl: s.noadapter_audio_url || s.noAdapterAudioUrl || '',
    noadapter_audio_url: s.noadapter_audio_url,
    latentUrl: s.latent_url || s.latentUrl || '',
    latent_url: s.latent_url,
    quality_scores: s.quality_scores,
  };
}

// ── Songs ────────────────────────────────────────────────────
export const songApi = {
  list: async (opts?: ReadOptions) => {
    const data = await get<{ songs: SongWire[] }>('/songs', opts);
    return { songs: data.songs.map(normalizeSong) };
  },
  get: async (id: string, opts?: ReadOptions) => {
    const data = await get<{ song: SongWire }>(`/songs/${id}`, opts);
    return { song: normalizeSong(data.song) };
  },
  create: (song: Partial<Song>) => post<{ song: Song }>('/songs', song),
  update: async (id: string, data: Partial<Song>) => {
    const resp = await patch<{ song: SongWire }>(`/songs/${id}`, data);
    return { song: normalizeSong(resp.song) };
  },
  delete: (id: string) => del<{ success: boolean }>(`/songs/${id}`),
  deleteAll: () => del<{ success: boolean; deletedCount: number }>('/songs'),
  bulkDelete: (ids: string[]) =>
    post<{ success: boolean; deletedCount: number }>('/songs/bulk-delete', { ids }),
  nukeGenerations: () =>
    post<{
      success: boolean;
      songsDeleted: number;
      filesDeleted: number;
      lireekAudioGensDeleted: number;
    }>('/songs/nuke-generations', {}),
  // Trim mode's crop (player/TrimControls) renders its own inline error line, so
  // it is silent — that line is the sole notifier on failure (R2). Sole consumer.
  crop: (id: string, inPoint: number, outPoint: number, audioUrl?: string) =>
    post<{ cropped: boolean; newDuration: number }>(
      `/songs/${id}/crop`,
      { inPoint, outPoint, audioUrl },
      { silent: true },
    ),
  // Fade mode (player/FadeControls) shows its own inline error, like crop.
  fade: (
    id: string,
    body: { kind: FadeKind; lengthSec: number; curve: FadeCurve; audioUrl?: string },
  ) => post<{ faded: boolean; lengthSec: number }>(`/songs/${id}/fade`, body, { silent: true }),
  getRecentSongs: (source?: string, limit = 50, opts?: ReadOptions) =>
    get<{ songs: UnifiedRecentSong[] }>(
      `/songs/recent?limit=${limit}${source && source !== 'all' ? `&source=${source}` : ''}`,
      opts,
    ),
  /**
   * Import audio files from disk into the library. Each becomes a song row
   * backed by a raw WAV, which is what post-processing, stems and export all
   * expect — nothing here touches the generation engine.
   *
   * A file that cannot be read comes back in `errors` while the rest still
   * import; only an all-failed request rejects.
   */
  /** XHR under the hood (apiClient.upload): an album of FLACs is a long
   *  upload, and a progress bar is the difference between "working" and
   *  "hung". */
  importTracks: async (
    files: File[],
    opts?: { description?: string; onProgress?: (fraction: number) => void },
  ): Promise<{ songs: Song[]; errors: { file: string; error: string }[] }> => {
    const raw = await apiClient.upload<{
      songs?: SongWire[];
      errors?: { file: string; error: string }[];
    }>(
      '/songs/import',
      files.map((file) => ({ field: 'audio', file })),
      {
        // Before the files, so it is parsed early whatever the server does with it.
        fields: opts?.description ? { description: opts.description } : undefined,
        onProgress: opts?.onProgress,
      },
    );
    return {
      songs: (raw.songs || []).map(normalizeSong),
      errors: raw.errors || [],
    };
  },
};
