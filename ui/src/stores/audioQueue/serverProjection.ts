import { logWarn } from '@/utils/log';
import { readAudioQueue, readGenerationStatus } from '../../queries/shell-queue/queue';
import { projectServerItem, projectTakeSiblings } from './projection';
import { createFailedRenderQueue } from './failedRenders';
import { isPresent } from '@/utils/guards';
import type { AudioIntentItem } from '../../../../server/src/contracts/audioQueue';
import type { AudioQueueItem } from '@/types/audioQueue';
import { rt, _emit, _claimSongDelivery, queueOwner } from './runtime';
import { _captureMm3Stream, _syncTakeSiblings } from './takes';
import { _notifySongCreated } from './songSync';
import { maybeAutoAddToPlaylist } from './playlistSink';


/** Reconcile one server snapshot into the local rows. The Query projection
 *  hook calls this for every successful read; manual refresh calls it too.
 *  Applies are serialized so two snapshots cannot both compare against the
 *  same pre-completion rows. */
export function applyServerItems(items: AudioIntentItem[]): Promise<void> {
  const run = rt.applyChain.then(() => applyServerItemsNow(items));
  rt.applyChain = run;
  return run;
}

async function applyServerItemsNow(items: AudioIntentItem[]): Promise<void> {
  try {
    const previous = new Map(rt.state.items.map((item) => [item.id, item]));
    // A studio's own row (addManualQueueItem) lives only in this tab until its
    // render reaches the server queue: a Cover workflow queued behind another
    // has no intent until the first finishes. Keep it until a server item
    // carries its job or workflow, or every refresh wipes a queued row.
    const claimed = new Set(
      items.flatMap((server) => [server.jobId, server.meta?.workflowJobId]).filter(isPresent),
    );
    const local = rt.state.items.filter(
      (item) =>
        rt.manualIds.has(item.id) &&
        !item.serverQueueId &&
        !claimed.has(item.jobId) &&
        !claimed.has(item.workflowJobId),
    );
    rt.state.items = items
      .flatMap((server) => {
        const id = (server.meta?.view as AudioQueueItem | undefined)?.id ?? server.id;
        const item = projectServerItem(server, previous.get(id));
        return [item, ...projectTakeSiblings(item, server, previous)];
      })
      .concat(local, failedRenders.rows());
    rt.heldIds.clear();
    for (const server of items)
      if (server.status === 'held') {
        const item = rt.state.items.find((entry) => entry.serverQueueId === server.id);
        if (item) rt.heldIds.add(item.id);
      }
    rt.state.awaitingResume = rt.heldIds.size;
    for (const server of items) {
      if (!server.jobId || !['submitted', 'submitting'].includes(server.status)) continue;
      const item = rt.state.items.find((entry) => entry.serverQueueId === server.id);
      if (!item) continue;
      try {
        const job = await readGenerationStatus(server.jobId);
        item.progress =
          job.progress === undefined
            ? item.progress
            : Math.min(100, (job.progress > 1 ? job.progress / 100 : job.progress) * 100);
        item.stage = job.stage || item.stage;
        _captureMm3Stream(item, job);
        if (job.batch?.lead) {
          item.batchId = job.batch.lead;
          item.batchKind = job.batch.kind;
        }
        _syncTakeSiblings(item, job);
      } catch {
        /* server queue owns retry and interruption state */
      }
    }
    for (const item of rt.state.items) {
      if (item.status !== 'succeeded' || previous.get(item.id)?.status === 'succeeded') continue;
      rt.state.completionCounter++;
      maybeAutoAddToPlaylist(item);
      if (item.songId) _notifySongCreated(item.songId);
    }
    _emit();
  } catch (err) {
    logWarn('audioGenQueueStore', '[AudioQueue] Server projection apply failed:', err);
  }
}

/** Read the server queue now and reconcile it. Reads are Query-cached, so a
 *  command that refreshes while the projection hook is already fetching joins
 *  that request. Cadence belongs to the hook; this is the event-driven path. */
export async function refreshServerProjection(): Promise<void> {
  if (queueOwner() !== 'server') return;
  if (rt.serverProjectionBusy) {
    rt.serverProjectionAgain = true;
    return;
  }
  rt.serverProjectionBusy = true;
  try {
    const { items } = await readAudioQueue();
    await applyServerItems(items);
  } catch (err) {
    logWarn('audioGenQueueStore', '[AudioQueue] Server projection refresh failed:', err);
  } finally {
    rt.serverProjectionBusy = false;
    if (rt.serverProjectionAgain) {
      rt.serverProjectionAgain = false;
      void refreshServerProjection();
    }
  }
}

/** Ownership changed or the app resumed: enable the projection hook and take
 *  one read now. The cadence itself is Query's refetchInterval. */
export function _startServerProjection(token: string): void {
  rt.lastToken = token;
  _emit();
  void refreshServerProjection();
  void refreshFailedRenders();
}

export const failedRenders = createFailedRenderQueue({
  ownerIsServer: () => queueOwner() === 'server',
  removeFailed: (keys) => {
    const gone = (row: AudioQueueItem) =>
      !!row.failedRender && keys.includes(row.failedRender.key);
    rt.state.items = rt.state.items.filter((row) => !gone(row));
    _emit();
  },
  replaceFailed: (rows) => {
    rt.state.items = rt.state.items.filter((row) => !row.failedRender).concat(rows);
    _emit();
  },
  refreshProjection: () => void refreshServerProjection(),
});

/** Re-read the render jobs and rebuild their failed rows. Called on load and
 *  whenever a render job the UI follows finishes; not on every poll, since it
 *  reads whole jobs. */
export async function refreshFailedRenders(): Promise<void> {
  await failedRenders.refresh();
}
