// playlistSink.ts — "Send To Playlist", and the sink the app wires in.
//
// Part of row 13's remaining non-state extraction. The playlist store installs
// the sink once from the shell; importing addToPlaylist into the queue made the
// queue depend on the playlist's storage, so the app wires the two stores
// together.

import type { AudioQueueItem } from '@/types/audioQueue';
import { writeJson } from '@/utils/storage/storageJson';
import type { PlaylistItem } from '../playlistStore';
import { readJson } from '@/utils/storage/storageJson';

type PlaylistSink = (item: PlaylistItem) => void;

let playlistSink: PlaylistSink | null = null;

export function setPlaylistSink(sink: PlaylistSink | null): void {
  playlistSink = sink;
}

const SEND_TO_PLAYLIST_KEY = 'hs-sendToPlaylist';

/** Read the "Send To Playlist" toggle from localStorage. */
export function getSendToPlaylist(): boolean {
  return readJson<unknown>(SEND_TO_PLAYLIST_KEY, false) === true;
}

/** Write the "Send To Playlist" toggle to localStorage. */
export function setSendToPlaylist(enabled: boolean): void {
  writeJson(SEND_TO_PLAYLIST_KEY, enabled);
}

/** If the toggle is on, auto-add the completed item to the playlist. */
export function maybeAutoAddToPlaylist(item: AudioQueueItem): void {
  if (!getSendToPlaylist()) return;
  const resolvedId = item.songId || item.id;
  playlistSink?.({
    id: resolvedId,
    title: item.generation.title || 'Untitled',
    audioUrl: item.audioUrl || '',
    masteredAudioUrl: item.masteredAudioUrl || '',
    noAdapterAudioUrl: item.noAdapterAudioUrl || '',
    artistName: item.artistName || '',
    coverUrl: item.coverUrl || item.artistImageUrl || '',
    duration: item.audioDuration || 0,
  });
}
