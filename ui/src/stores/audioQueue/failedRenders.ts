/**
 * audioQueueFailedRenders.ts — Lyric Studio renders that never reached the
 * audio queue.
 *
 * A render can fail before the server queues any audio: the song or preset
 * changed before its job ran, or it never resolved at all. No queue row carries
 * that error, so these rows come from the render jobs themselves and survive a
 * reload the same way. Dismissing one is this browser's choice and is kept in
 * `localStorage`; the job is left as it is.
 *
 * The store owns the rows and the subscription, so this module takes a host
 * instead of importing the store: it projects and retries, the store applies
 * and emits. Split out of `audioGenQueueStore.ts` so
 * that file keeps transitions rather than a second job read.
 */
import { logWarn } from '@/utils/log';
import type { AudioQueueItem } from '@/types/audioQueue';
import { lyricWorkflowApi } from '../../services/lyricWorkflowApi';
import { failedRenderRows } from './projection';
import { readJson, writeJson } from '@/utils/storage/storageJson';

const DISMISSED_RENDERS_KEY = 'lireek-failed-renders-dismissed-v1';
/** POST /lireek/workflow-renders takes 1 to 200 intents. */
const RENDER_BATCH_MAX = 200;

/** The store side of the split: the only three writes this module needs. */
export interface FailedRenderHost {
  ownerIsServer(): boolean;
  /** Drop the queue rows that carry one of these failed-render keys. */
  removeFailed(keys: string[]): void;
  /** Replace every failed-render row with a freshly projected set. */
  replaceFailed(rows: AudioQueueItem[]): void;
  /** Re-read the server queue after a retry landed. */
  refreshProjection(): void;
}

export interface FailedRenderQueue {
  rows(): AudioQueueItem[];
  refresh(): Promise<void>;
  retry(selected: AudioQueueItem[]): number;
  dismiss(keys: string[]): void;
  reset(): void;
}

export function createFailedRenderQueue(host: FailedRenderHost): FailedRenderQueue {
  let rows: AudioQueueItem[] = [];
  /** Rows whose resubmission is in flight; a second Retry click skips them. */
  const retrying = new Set<string>();

  function dismissed(): string[] {
    return readJson<string[]>(DISMISSED_RENDERS_KEY, []);
  }

  function dismiss(keys: string[]): void {
    if (!keys.length) return;
    // ponytail: newest 500 kept; the job list they filter holds 200 jobs at most.
    writeJson(DISMISSED_RENDERS_KEY, [...dismissed(), ...keys].slice(-500));
    const gone = (row: AudioQueueItem) => !!row.failedRender && keys.includes(row.failedRender.key);
    rows = rows.filter((row) => !gone(row));
    host.removeFailed(keys);
  }

  /** Re-read the render jobs and rebuild their failed rows. Called on load and
   *  whenever a render job the UI follows finishes; not on every poll, since it
   *  reads whole jobs. */
  async function refresh(): Promise<void> {
    if (!host.ownerIsServer()) return;
    try {
      const { jobs } = await lyricWorkflowApi.listRenders();
      const dismissedKeys = new Set(dismissed());
      rows = jobs.flatMap((job) => failedRenderRows(job, dismissedKeys));
      host.replaceFailed(rows);
    } catch (err) {
      logWarn('audioQueueFailedRenders', 'failed render read failed:', err);
    }
  }

  /** Submit failed renders again. The server captures each intent afresh, so a
   *  song or preset that changed renders as it is now. */
  function retry(selected: AudioQueueItem[]): number {
    const todo = selected.filter(
      (row) => row.failedRender?.intent && !retrying.has(row.failedRender.key),
    );
    for (let at = 0; at < todo.length; at += RENDER_BATCH_MAX) {
      const chunk = todo.slice(at, at + RENDER_BATCH_MAX);
      const keys = chunk.map((row) => row.failedRender!.key);
      for (const key of keys) retrying.add(key);
      const submitted = lyricWorkflowApi.submitRenders(
        chunk.map((row) => row.failedRender!.intent!),
      );
      void submitted
        .catch(() => {})
        .finally(() => {
          for (const key of keys) retrying.delete(key);
        });
      void submitted
        // Dismissed only once the server holds the new job: a refused submit
        // queued nothing, so its rows stay for another Retry.
        .then((job) => {
          dismiss(keys);
          return lyricWorkflowApi.follow(job.id, { onEvent: () => {} });
        })
        .catch((err) =>
          logWarn('audioQueueFailedRenders', 'failed render retry did not finish:', err),
        )
        .finally(() => {
          host.refreshProjection();
          void refresh();
        });
    }
    return todo.length;
  }

  return {
    rows: () => rows,
    refresh,
    retry,
    dismiss,
    reset() {
      rows = [];
      retrying.clear();
    },
  };
}
