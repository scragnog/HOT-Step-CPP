import { logDebug, logError, logWarn } from '@/utils/log';
import { readSong } from '../../queries/shell-queue/queue';
import type { AudioQueueItem } from '@/types/audioQueue';
import { IDB_KEY, LEGACY_LS_KEY, idbGetQueue, idbSetQueue, sanitizeRestoredItems, type StoredQueue } from './db';
import { createMigrationRun } from './migrationRun';
import { rt, _emit, queueOwner } from './runtime';
import { _startServerProjection } from './serverProjection';
import { readJsonOrNull } from '@/utils/storage/storageJson';

async function _restoreFromIDB(): Promise<void> {
  try {
    // Try IDB first
    let data = await idbGetQueue<StoredQueue>(IDB_KEY);

    // One-time migration from localStorage → IDB
    if (!data) {
      const parsed = readJsonOrNull<{ items?: AudioQueueItem[]; completionCounter?: number }>(
        LEGACY_LS_KEY,
      );
      if (parsed) {
        data = { items: parsed.items || [], completionCounter: parsed.completionCounter || 0 };
        // Keep the legacy source until an explicit, verified server import.
        try {
          await idbSetQueue(IDB_KEY, data);
          logDebug(
            'audioGenQueueStore',
            'Migrated',
            data.items.length,
            'items from localStorage to IndexedDB',
          );
        } catch (e) {
          logWarn('audioGenQueueStore', 'localStorage migration failed:', e);
        }
      }
    }

    if (data && data.items && data.items.length > 0) {
      rt.state = {
        items: sanitizeRestoredItems(data.items),
        completionCounter: data.completionCounter || 0,
        // Never restored from storage. resumeQueue() decides it fresh on every
        // page load, from what it actually finds waiting.
        awaitingResume: 0,
      };
      // Notify UI of restored state
      rt.state = { ...rt.state, items: [...rt.state.items] };
      rt.listeners.forEach((fn) => fn());
    }
  } catch (e) {
    logError('audioGenQueueStore', 'IDB restore failed:', e);
  }
}

export const _idbReady: Promise<void> = _restoreFromIDB().then(() => {
  void _hydrateFinishedItems();
});

const migrationRun = createMigrationRun({
  idbReady: () => _idbReady,
  owner: () => queueOwner(),
  setToken: (token) => {
    rt.lastToken = token;
  },
  startProjection: (token) => _startServerProjection(token),
});

/** One-shot import of a v1.3.x browser queue. The run itself lives in
 *  `audioQueue/migrationRun.ts`. */
export async function migrateAudioQueue(
  token: string,
  choice: 'hold' | 'resume' | 'discard' = 'hold',
  download = true,
) {
  return migrationRun.migrateAudioQueue(token, choice, download);
}

/** Recover an interrupted migration. See `audioQueue/migrationRun.ts`. */
export function retryQueueMigration(token: string): Promise<void> {
  return migrationRun.retryQueueMigration(token);
}



/** Pull a finished queue item's missing fields off its song ROW.
 *
 *  A queue item only ever knew what the JOB result told it, and the job result
 *  reported one mastered URL and one duration for a whole render — nothing at
 *  all on MM3, which used to fold the master into audioUrls. So a finished card
 *  played WITHOUT the unmastered/mastered switch that the identical track gets
 *  from Recent Songs or the Library, and every take of an ensemble claimed the
 *  same length. The row has all of it, per song, and it is the same row those
 *  other two views read — so asking it is what makes the three agree. */
async function _hydrateItemFromSong(item: AudioQueueItem): Promise<boolean> {
  const songId = item.songId;
  if (!songId || rt.hydratedSongIds.has(songId)) return false;
  rt.hydratedSongIds.add(songId);
  try {
    const { song } = await readSong(songId);
    if (!song) return false;
    let dirty = false;
    const mastered = song.masteredAudioUrl || song.mastered_audio_url;
    if (mastered && mastered !== item.masteredAudioUrl) {
      item.masteredAudioUrl = mastered;
      dirty = true;
    }
    const noAdapter = song.noAdapterAudioUrl || song.noadapter_audio_url;
    if (noAdapter && noAdapter !== item.noAdapterAudioUrl) {
      item.noAdapterAudioUrl = noAdapter;
      dirty = true;
    }
    const raw = song.audioUrl || song.audio_url;
    if (raw && raw !== item.audioUrl) {
      item.audioUrl = raw;
      dirty = true;
    }
    const dur = Number(song.duration);
    if (Number.isFinite(dur) && dur > 0 && dur !== item.audioDuration) {
      item.audioDuration = dur;
      dirty = true;
    }
    const coverUrl = song.coverUrl || song.cover_url;
    if (coverUrl && !item.coverUrl) {
      item.coverUrl = coverUrl;
      dirty = true;
    }
    return dirty;
  } catch {
    // The row may be gone (deleted from the Library) — leave the item as it is.
    rt.hydratedSongIds.delete(songId);
    return false;
  }
}

/** Reconcile the finished items a restored queue came back with. Newest first
 *  and bounded, because this runs on every page load and the interesting items
 *  are the ones still on screen. */
async function _hydrateFinishedItems(limit = 80): Promise<void> {
  const todo = rt.state.items
    .filter((i) => i.status === 'succeeded' && i.songId && !rt.hydratedSongIds.has(i.songId))
    .slice(-limit)
    .reverse();
  if (todo.length === 0) return;
  let dirty = false;
  // Four at a time: enough to finish a full queue quickly, few enough that a
  // page load does not fire eighty simultaneous reads at the server.
  const workers = Array.from({ length: Math.min(4, todo.length) }, async () => {
    for (;;) {
      const item = todo.pop();
      if (!item) return;
      if (await _hydrateItemFromSong(item)) dirty = true;
    }
  });
  await Promise.all(workers);
  if (dirty) _emit();
}

