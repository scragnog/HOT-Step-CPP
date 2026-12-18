import { useSyncExternalStore, useEffect } from 'react';
import { generateApi } from '../services/api';
import type { CreateIntent } from '../../../server/src/contracts/resolution';
import { readAudioQueue, readSong } from '../queries/shell-queue/queue';
import { audioQueueApi } from '@/services/audioQueueApi';
import { ACTIVE_POLL_MS } from '@/queries/contract';
import { readStringOrNull, writeString } from '@/utils/storage/storageJson';
import { onStorageKey } from '@/utils/storage/storageEvents';
import { useBackendStore } from './backendStore';
import { yue2PickAtEnqueue, YUE2_BACKEND_ID } from '@/utils/lyrics/yue2CaptionSource';
import { queryClient } from '@/queries/client';
import { logError } from '@/utils/log';
import { decideQueueOwnerAction } from './audioQueue/ownerDecision';
import { OWNER_KEY, BACKUP_KEY, PENDING_IMPORT_KEY } from './audioQueue/migrationRun';
import { rt, _emit, _getSnapshot, _subscribe, _genId, _claimSongDelivery, queueOwner } from './audioQueue/runtime';
import type { AudioGenQueueState, QueueOwner } from './audioQueue/runtime';
import { migrateAudioQueue, retryQueueMigration, _idbReady } from './audioQueue/restore';
import { refreshServerProjection, _startServerProjection, failedRenders } from './audioQueue/serverProjection';
import { hasActiveQueueWork, useAudioQueueOwner, useAudioGenQueueSelector } from './audioQueue/hooks';
import type { AudioQueueItem, AudioQueueStatus } from '@/types/audioQueue';

export { OWNER_KEY, BACKUP_KEY, PENDING_IMPORT_KEY };
export { migrateAudioQueue, retryQueueMigration };
export { applyServerItems, refreshServerProjection, refreshFailedRenders } from './audioQueue/serverProjection';
export {
  captureWrittenSongIntent,
  removeFromAudioQueue,
  forceFailQueueItem,
  clearFinishedFromAudioQueue,
  retryFailedInAudioQueue,
  addManualQueueItem,
  updateManualQueueItem,
  completeManualQueueItem,
  failManualQueueItem,
  resetServerQueue,
} from './audioQueue/manualApi';
export { setPlaylistSink, getSendToPlaylist, setSendToPlaylist } from './audioQueue/playlistSink';
export { hasActiveQueueWork, useAudioQueueOwner, useAudioGenQueueSelector };
export type { AudioQueueItem, AudioQueueStatus, AudioGenQueueState };
export type { QueueOwner };

// ── Resume tracking ──────────────────────────────────────────────────────────


/** Rows whose server item is 'held', waiting on the user's Resume or Discard.
 *
 *  Kept out of AudioQueueStatus deliberately: a sixth status would have to be
 *  handled by every render site that switches on it, and a missed one shows a
 *  blank row. These items stay 'pending'. */

/** True while restored items are waiting on the user's answer. */
export function isHeldQueueItem(id: string): boolean {
  return rt.heldIds.has(id);
}



// ── Test helpers / owner ─────────────────────────────────────────────────────

export function getAudioQueueOwner(): QueueOwner {
  return queueOwner();
}

/** Test-only: resets every module-level singleton this file keeps (state,
 *  the resume/owner-decision call-once guards, timers) so each test in the
 *  migration test suite starts from a cold load. Never called by the app —
 *  production has exactly one page lifetime per import. */
export function _queueItemsForTests(): AudioQueueItem[] {
  return rt.state.items;
}

export function _resetAudioQueueForTests(items: AudioQueueItem[] = []): void {
  rt.state = { items, completionCounter: 0, awaitingResume: 0 };
  rt.manualIds.clear();
  rt.resumeCalled = false;
  rt.lastToken = null;
  rt.ownerDecision = null;
  rt.heldIds.clear();
  rt.serverProjectionBusy = false;
  rt.serverProjectionAgain = false;
  rt.applyChain = Promise.resolve();
  rt.deliveredSongIds.clear();
  failedRenders.reset();
  queryClient.clear();
}

onStorageKey(OWNER_KEY, (event) => {
  if (event.newValue === 'server' && rt.lastToken) {
    _startServerProjection(rt.lastToken);
  }
});

// ── Simple generation API (for Create page) ─────────────────────────────────

/** A Create render's YuE2 pick, captured now (#319): the picker's defaults
 *  with any save still in flight, so a Generate clicked mid-save renders what
 *  the picker shows. A one-shot Generate (it always carries an intent) takes
 *  the picker over a pick its params inherited by reusing a song, since the
 *  picker is Create's only adapter control. A build save keeps its session's
 *  own dials and fills the rest from the picker. */
export function withCreateYue2Pick(
  request: Record<string, unknown>,
  oneShot: boolean,
): Record<string, unknown> {
  const backend =
    typeof request.backend === 'string'
      ? request.backend
      : useBackendStore.getState().activeBackendId;
  if (backend !== YUE2_BACKEND_ID) return request;
  const own = request.yue2Pick as Record<string, string | number> | undefined;
  const live = yue2PickAtEnqueue(null);
  return { ...request, yue2Pick: oneShot || !own ? live : { ...live, ...own } };
}

/**
 * Enqueue a Create render on the server queue and call onSongCreated for each
 * song it produces. The server resolves the request: `intent` when the caller
 * has one (CreatePanel), else a plain Create intent over `params`, which also
 * supply the row's title, caption and lyrics. `oneShot` picks the YuE2 rule in
 * withCreateYue2Pick; a build save or a shell's finished intent passes false to keep its own dials.
 * Resolves to the queue item id once the server has accepted the request.
 */
export async function enqueueSimpleGen(
  params: Record<string, unknown>,
  token: string,
  onSongCreated?: (song: Awaited<ReturnType<typeof readSong>>['song']) => void,
  intent?: CreateIntent,
  oneShot = !!intent,
): Promise<string> {
  const title = (params.title as string) || 'Untitled';
  const id = _genId();
  const item: AudioQueueItem = {
    id,
    generation: {
      id: 0,
      profile_id: 0,
      provider: 'create',
      model: '',
      title,
      caption: (params.caption as string) || '',
      lyrics: (params.lyrics as string) || '',
      created_at: new Date().toISOString(),
    },
    artistId: 0,
    artistName: '',
    preset: null,
    profileId: 0,
    lyricsSetId: 0,
    globalParams: params,
    status: 'generating',
    stage: 'Submitting…',
  };
  await ensureQueueOwnerDecided(token);
  if (queueOwner() !== 'server') throw new Error('Audio queue migration is in progress');
  const preview = await generateApi.previewIntent(intent ?? { kind: 'create', params });
  const request = withCreateYue2Pick(preview.request as Record<string, unknown>, oneShot);
  await audioQueueApi.enqueue(id, request, { view: item });
  rt.lastToken = token;
  await refreshServerProjection();
  if (onSongCreated) {
    void (async () => {
      for (;;) {
        await new Promise((resolve) => setTimeout(resolve, 1500));
        // Rides the projection's reads: a list younger than one poll is reused.
        const server = (await readAudioQueue(ACTIVE_POLL_MS)).items.find(
          (entry) => entry.idempotencyKey === id,
        );
        if (!server || ['failed', 'cancelled', 'interrupted'].includes(server.status)) return;
        if (server.status !== 'succeeded') continue;
        const ids = (server.result?.songIds as string[] | undefined) ?? [];
        for (const songId of ids) {
          // Claim only once the row is in hand: a failed read leaves the
          // song for the projection's own delivery.
          try {
            const { song } = await readSong(songId);
            if (_claimSongDelivery(songId)) onSongCreated(song);
          } catch {
            /* projection still updates library */
          }
        }
        return;
      }
    })();
  }
  return id;
}

/** One-time, silent owner decision on load. No pending items goes straight to
 *  server-owned — nothing to lose. Pending items (a v1.3.x browser queue, or a
 *  profile rolled back to the browser in v1.4.x) are imported via the `resume`
 *  choice, no download and no held-for-review step. A stuck `'migrating'`
 *  retries via `retryQueueMigration`. Either way, a failure leaves the banner
 *  as the only sign anything happened. Idempotent and safe to call from both
 *  `resumeQueue()` and the banner. */
export function ensureQueueOwnerDecided(token: string): Promise<void> {
  if (!rt.ownerDecision) {
    rt.ownerDecision = (async () => {
      await _idbReady;
      const hasPending = rt.state.items.some(
        (item) => item.status !== 'succeeded' && item.status !== 'failed',
      );
      const action = decideQueueOwnerAction(readStringOrNull(OWNER_KEY), hasPending);
      if (action === 'none') return;
      if (action === 'set-server') {
        writeString(OWNER_KEY, 'server');
        _emit();
        return;
      }
      if (action === 'retry') {
        try {
          await retryQueueMigration(token);
        } catch (e) {
          logError('audioGenQueueStore', 'migration retry failed, staying fenced:', e);
        }
        return;
      }
      try {
        await migrateAudioQueue(token, 'resume', false);
      } catch (e) {
        logError('audioGenQueueStore', 'automatic migration failed:', e);
      }
    })();
  }
  return rt.ownerDecision;
}

export async function resumeQueue(token: string): Promise<void> {
  if (rt.resumeCalled) return;
  rt.resumeCalled = true;
  rt.lastToken = token;
  await ensureQueueOwnerDecided(token);
  if (queueOwner() === 'server') _startServerProjection(token);
}

/** User answered the restored-queue prompt with Resume: release the server's
 *  held items. */
export function resumeRestoredQueue(token?: string): void {
  if (rt.state.awaitingResume === 0 || queueOwner() !== 'server') return;
  const t = token ?? rt.lastToken;
  if (!t) return;
  const ids = rt.state.items
    .filter((item) => rt.heldIds.has(item.id) && item.serverQueueId)
    .map((item) => item.serverQueueId!);
  void audioQueueApi.resumeHeld(ids).then(() => refreshServerProjection());
}

/** User answered the restored-queue prompt with Discard. Drop only the items
 *  that were held. Anything added since is untouched. */
export function discardRestoredQueue(): void {
  if (rt.state.awaitingResume === 0 || queueOwner() !== 'server' || !rt.lastToken) return;
  const ids = rt.state.items
    .filter((item) => rt.heldIds.has(item.id) && item.serverQueueId)
    .map((item) => item.serverQueueId!);
  void Promise.all(
    ids.map((id) => audioQueueApi.cancel(id).then(() => audioQueueApi.dismiss(id))),
  ).then(() => refreshServerProjection());
}


export function useAudioGenQueue(token?: string): AudioGenQueueState {
  useEffect(() => {
    // No items guard — rt.state is empty at this point because IDB restore is
    // async. resumeQueue itself awaits _idbReady before checking for work.
    if (token) {
      resumeQueue(token);
    }
  }, [token]);

  return useSyncExternalStore(_subscribe, _getSnapshot, _getSnapshot);
}

/** Resume queue on mount (if items exist).  Does NOT subscribe to queue state. */
export function useResumeQueue(token?: string): void {
  useEffect(() => {
    if (token) {
      resumeQueue(token);
    }
  }, [token]);
}

/** The current queue owner, reactive to migration/rollback transitions. The
 *  projection hook uses it to enable itself only while the server owns the
 *  queue. */
