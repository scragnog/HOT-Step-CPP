import { logWarn } from '@/utils/log';
import { emit, on } from '@/utils/appEvents';
import { readSong } from '../../queries/shell-queue/queue';
import { fetchAudioBlob } from '../../services/api';
import { rt, _emit, _claimSongDelivery } from './runtime';

function _syncMastered(songId: string, masteredAudioUrl: string): void {
  let touched = false;
  for (const item of rt.state.items) {
    if (item.songId === songId || item.id === songId) {
      item.masteredAudioUrl = masteredAudioUrl;
      touched = true;
    }
  }
  if (touched) _emit();
}

on('song-postprocessed', (detail) => {
  if (detail?.songId && detail.masteredAudioUrl) _syncMastered(detail.songId, detail.masteredAudioUrl);
});

on('song-postprocess-reverted', (detail) => {
  if (detail?.songId) _syncMastered(detail.songId, '');
});

// Apply menu renames immediately; server snapshots also read current song titles.
on('song-renamed', (detail) => {
  if (!detail?.songId || !detail.title) return;
  let touched = false;
  rt.state.items = rt.state.items.map((item) => {
    if (item.songId !== detail.songId && item.id !== detail.songId) return item;
    touched = true;
    return { ...item, generation: { ...item.generation, title: detail.title } };
  });
  if (touched) _emit();
});

export async function _notifySongCreated(songId: string): Promise<void> {
  try {
    const { song } = await readSong(songId);
    if (song) {
      if (_claimSongDelivery(songId)) emit('song-created', { song });
      // This IS the row the restore sweep would have asked for.
      rt.hydratedSongIds.add(songId);
      const item = rt.state.items.find((i) => i.songId === songId);
      if (item) {
        let dirty = false;
        // Backfill coverUrl into the queue item so the playback track uses cover art
        const coverUrl = song.coverUrl || song.cover_url;
        if (coverUrl && !item.coverUrl) {
          item.coverUrl = coverUrl;
          dirty = true;
        }
        // The song ROW is the authority on which takes exist: it stores the raw
        // render and its master in separate columns, which is what the playbar's
        // unmastered/mastered switch keys off. Backfilling from it means a queue
        // card offers the same switch as every other place the track is played,
        // whatever the job result happened to report.
        const mastered = song.masteredAudioUrl || song.mastered_audio_url;
        if (mastered && !item.masteredAudioUrl) {
          item.masteredAudioUrl = mastered;
          dirty = true;
        }
        const noAdapter = song.noAdapterAudioUrl || song.noadapter_audio_url;
        if (noAdapter && !item.noAdapterAudioUrl) {
          item.noAdapterAudioUrl = noAdapter;
          dirty = true;
        }
        // The raw render too: a job result that reported the master as its audio
        // would otherwise leave both sides of the switch on the same file.
        const raw = song.audioUrl || song.audio_url;
        if (raw && raw !== item.audioUrl) {
          item.audioUrl = raw;
          dirty = true;
        }
        // Per-take length, from the row that measured it off the WAV header.
        const dur = Number(song.duration);
        if (Number.isFinite(dur) && dur > 0 && dur !== item.audioDuration) {
          item.audioDuration = dur;
          dirty = true;
        }
        if (dirty) _emit();
      }
    }
  } catch {
    // Non-fatal — the song is saved, it'll appear on next reload
    logWarn(
      'audioGenQueueStore',
      '[AudioQueue] Could not fetch song for library notification:',
      songId,
    );
  }
}

// ── Audio duration probing ───────────────────────────────────────────────────

/** Probe an audio URL with a hidden Audio element to get the real duration.
 *  Fetches the file as a blob first to avoid race conditions when served
 *  via tunnels/proxies where the file may not be fully ready yet. */
export async function _probeAudioDuration(itemId: string, url: string): Promise<void> {
  let blobUrl: string | undefined;
  try {
    const blob = await fetchAudioBlob(url);
    if (!blob) return;
    blobUrl = URL.createObjectURL(blob);

    const audio = new Audio();
    audio.preload = 'metadata';

    audio.onloadedmetadata = () => {
      const dur = audio.duration;
      if (dur && isFinite(dur) && dur > 0) {
        const item = rt.state.items.find((i) => i.id === itemId);
        if (item) {
          item.audioDuration = Math.round(dur);
          _emit();
        }
      }
      cleanup();
    };

    audio.onerror = () => {
      cleanup();
    };

    audio.src = blobUrl;

    function cleanup() {
      audio.src = '';
      audio.onloadedmetadata = null;
      audio.onerror = null;
      if (blobUrl) {
        URL.revokeObjectURL(blobUrl);
        blobUrl = undefined;
      }
    }
  } catch {
    // Non-fatal — duration simply won't be updated
    if (blobUrl) URL.revokeObjectURL(blobUrl);
  }
}
