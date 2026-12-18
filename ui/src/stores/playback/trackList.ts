// trackList.ts — the playlist that survives a reload.
//
// Ledger 204.3. Only playable fields are kept: a restored list needs URLs, not
// lyrics and captions, and a full queue of them would blow the storage quota.

import { readJson, removeKey, writeJson } from '@/utils/storage/storageJson';
import type { PlaybackSource, PlaybackTrack } from './types';

const TRACKLIST_KEY = 'playback-tracklist';
const MAX_PERSISTED_TRACKS = 50;

export interface PersistedTrackList {
  trackList: PlaybackTrack[];
  trackIndex: number;
  source: PlaybackSource;
}

export function loadTrackList(): PersistedTrackList | null {
  const parsed = readJson<Partial<PersistedTrackList> | null>(TRACKLIST_KEY, null);
  return parsed && Array.isArray(parsed.trackList) ? (parsed as PersistedTrackList) : null;
}

export function saveTrackList(tl: PersistedTrackList): void {
  // Strip heavy text fields (lyrics/caption/generationParams) — URLs are cheap,
  // and a restored list only needs to be playable, not fully hydrated.
  const slim: PlaybackTrack[] = tl.trackList.slice(0, MAX_PERSISTED_TRACKS).map((t) => ({
    id: t.id,
    title: t.title,
    audioUrl: t.audioUrl,
    masteredAudioUrl: t.masteredAudioUrl,
    noAdapterAudioUrl: t.noAdapterAudioUrl,
    kickStemUrl: t.kickStemUrl,
    snareStemUrl: t.snareStemUrl,
    hihatStemUrl: t.hihatStemUrl,
    discoDataUrl: t.discoDataUrl,
    artistName: t.artistName,
    coverUrl: t.coverUrl,
    duration: t.duration,
    style: t.style,
  }));
  if (!writeJson(TRACKLIST_KEY, { ...tl, trackList: slim })) {
    // Quota exceeded — clear the key and retry with just the current track
    removeKey(TRACKLIST_KEY);
    writeJson(TRACKLIST_KEY, { ...tl, trackList: slim.slice(0, 1) });
  }
}
