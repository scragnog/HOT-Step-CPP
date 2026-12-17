// library.ts — songs, the render queue, and starting and stopping renders.

import { useMemo } from 'react';
import { useQuery } from '@tanstack/react-query';
import { useAuth } from '../context/AuthContext';
import { songsOptions, recentSongsOptions } from '../queries/shell-queue/songs';
import {
  forceFailQueueItem,
  getAudioQueueOwner,
  removeFromAudioQueue,
  useAudioGenQueueSelector,
  type AudioQueueItem,
} from '../stores/audioGenQueueStore';
import { activeRuntime } from '../app/skinContext';
import type { Song, UnifiedRecentSong } from '../types';
import type { CreateIntent } from '../../../server/src/contracts/resolution';
import type { GenerateRequest, QueueState, SkinIntent, SkinQueueItem, SkinSong } from './types';

const NO_SONGS: SkinSong[] = [];
const NO_PARAMS: Readonly<Record<string, unknown>> = {};

const gpOf = (s: Song): Record<string, unknown> =>
  (s.generationParams ?? s.generation_params ?? {}) as Record<string, unknown>;
const seedOf = (gp: Record<string, unknown>): string =>
  gp.seed === undefined || gp.seed === null ? '' : String(gp.seed);

const fromSong = (s: Song): SkinSong => ({
  id: s.id,
  title: s.title,
  caption: s.caption || s.style || '',
  lyrics: s.lyrics || '',
  audioUrl: s.audioUrl || s.audio_url || '',
  coverUrl: s.coverUrl || s.cover_url || '',
  duration: Number(s.duration) || 0,
  artistName: s.artistName || '',
  createdAt: String(s.createdAt ?? s.created_at ?? ''),
  backend: s.backend ?? '',
  seed: seedOf(gpOf(s)),
  generationParams: gpOf(s),
});
/** The recent-songs feed carries no generation record: it is joined from the library by id (empty until it has loaded). */
const fromRecent = (s: UnifiedRecentSong, lib?: SkinSong): SkinSong => ({
  id: s.id,
  title: s.title,
  caption: s.caption || s.style || '',
  lyrics: s.lyrics || '',
  audioUrl: s.mastered_audio_url || s.audio_url || '',
  coverUrl: s.cover_url || '',
  duration: s.duration || 0,
  artistName: s.artist_name || '',
  createdAt: s.created_at || '',
  backend: lib?.backend ?? '',
  seed: lib?.seed ?? '',
  generationParams: lib?.generationParams ?? NO_PARAMS,
});

/** The whole library, newest first. */
export function useSongs(): { songs: SkinSong[]; loading: boolean } {
  const { token } = useAuth();
  const q = useQuery({ ...songsOptions(), enabled: !!token });
  const songs = useMemo(() => q.data?.songs.map(fromSong) ?? NO_SONGS, [q.data]);
  return { songs, loading: q.isLoading };
}

/** The latest 50 renders from one source: 'all' (default), 'create', 'lyric-studio' or 'cover-studio'. */
export function useRecentSongs(source = 'all'): { songs: SkinSong[]; loading: boolean } {
  const { token } = useAuth();
  const q = useQuery({ ...recentSongsOptions(source), enabled: !!token });
  const { songs: library } = useSongs();
  const songs = useMemo(() => {
    const byId = new Map(library.map((s) => [s.id, s]));
    return q.data?.songs.map((s) => fromRecent(s, byId.get(s.id))) ?? NO_SONGS;
  }, [q.data, library]);
  return { songs, loading: q.isLoading };
}

const STATE: Record<AudioQueueItem['status'], QueueState> = {
  pending: 'waiting',
  'loading-adapter': 'running',
  generating: 'running',
  succeeded: 'done',
  failed: 'failed',
};

/** The render queue, oldest first. `active` counts waiting and running items. */
export function useQueue(): { items: SkinQueueItem[]; active: number } {
  const raw = useAudioGenQueueSelector((s) => s.items);
  return useMemo(() => {
    const items = raw.map<SkinQueueItem>((i) => ({
      id: i.id,
      title: i.generation?.title || 'Untitled',
      state: STATE[i.status] ?? 'running',
      stage: i.stage ?? '',
      progress: i.progress ?? 0,
      error: i.error ?? '',
      songId: i.songId ?? '',
    }));
    return {
      items,
      active: items.filter((i) => i.state === 'waiting' || i.state === 'running').length,
    };
  }, [raw]);
}

/** Start a Create render. Returns at once; follow it with useQueue(). Call it from a click
 *  (the first call asks for notification permission, which needs a user gesture). */
export function generate(req: GenerateRequest): void {
  if (!activeRuntime) throw new Error('generate() needs a shell rendered by ShellHost');
  activeRuntime.generate({ ...req });
}

/** Enqueue a Create intent exactly as built (see intentKit()): nothing is merged under it, so
 *  what the shell sends is what the server resolves. Resolves to the queue item id once the
 *  server has accepted it; follow it with useQueue(). Call it from a click. */
export function generateIntent(intent: SkinIntent): Promise<string> {
  if (!activeRuntime) throw new Error('generateIntent() needs a shell rendered by ShellHost');
  return activeRuntime.generateIntent(intent as CreateIntent);
}

/** Stop a queue item, or drop it if it never started. */
export function cancel(queueItemId: string): void {
  forceFailQueueItem(queueItemId);
  if (getAudioQueueOwner() !== 'server') removeFromAudioQueue(queueItemId);
}
