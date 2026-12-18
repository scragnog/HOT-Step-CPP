/**
 * streaming/queue.ts — the bulk lyric queue and the job follower that drives
 * it. The follower writes progress into the shared live pane, so a batched run
 * streams into the same panel a single operation does.
 *
 * Split out of `lyricStreamStore.ts`.
 */
import {
  lyricWorkflowApi,
  type LyricBatchRequest,
  type LyricBatchResult,
} from '@/services/lyricWorkflowApi';
import type { WorkflowJob } from '../../../../server/src/contracts/workflow';
import { errorMessage } from '@/utils/format/errorMessage';
import { emit, state, type QueueItem, type QueueItemType } from './core';
import { appendChunk, finishStream, resetStream, setPhase } from './stream';

let queueRunning = false;
let lastToken: string | null = null;
let concurrency = 1;
const following = new Set<string>();

function nextId(): string {
  return `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
}

export function addToQueue(item: Omit<QueueItem, 'id' | 'status'>, token: string): void {
  lastToken = token;
  state.queue.push({ ...item, id: nextId(), status: 'pending' });
  emit();
  processQueue();
}

/** `concurrency`: how many artists the batch runs side by side. */
export function addBulkToQueue(
  items: Omit<QueueItem, 'id' | 'status'>[],
  token: string,
  concurrencyLimit?: number,
): void {
  lastToken = token;
  if (concurrencyLimit) concurrency = concurrencyLimit;
  for (const item of items) {
    state.queue.push({ ...item, id: nextId(), status: 'pending' });
  }
  emit();
  processQueue();
}

export function removeFromQueue(id: string): void {
  const item = state.queue.find((q) => q.id === id);
  if (
    item?.jobId &&
    lastToken &&
    item.status === 'running' &&
    !state.queue.some((q) => q.id !== id && q.jobId === item.jobId && q.status === 'running')
  ) {
    void lyricWorkflowApi.cancel(item.jobId);
  }
  state.queue = state.queue.filter((q) => q.id !== id);
  emit();
}

export function clearQueue(): void {
  state.queue = state.queue.filter((q) => q.status === 'running' || q.status === 'pending');
  emit();
}

async function processQueue(): Promise<void> {
  if (queueRunning) return;
  if (!lastToken) return;
  queueRunning = true;
  const pending = state.queue.filter((q) => q.status === 'pending');
  if (pending.length === 0) {
    queueRunning = false;
    return;
  }
  const expanded = pending.flatMap((item) => Array.from({ length: item.count || 1 }, () => item));
  const requests: LyricBatchRequest[] = pending.map((item) => ({
    type: item.type,
    targetId: item.targetId,
    provider: item.provider,
    model: item.model,
    userSubject: item.userSubject,
    noThink: item.noThink,
    count: item.count || 1,
  }));
  try {
    const job = await lyricWorkflowApi.submitBatch(requests, { concurrency });
    for (const item of pending) {
      item.jobId = job.id;
      item.status = 'running';
    }
    emit();
    following.add(job.id);
    try {
      await followQueueJob(job, expanded);
    } finally {
      following.delete(job.id);
    }
  } catch (err) {
    for (const item of pending) {
      item.status = 'error';
      item.error = errorMessage(err);
    }
    emit();
  } finally {
    queueRunning = false;
    if (state.queue.some((q) => q.status === 'pending')) void processQueue();
  }
}

/** Reattach after a page reload. The service replays the bounded event log. */
export async function restoreLyricQueue(token: string): Promise<void> {
  lastToken = token;
  const { jobs } = await lyricWorkflowApi.list();
  for (const job of jobs) {
    if (job.status !== 'pending' && job.status !== 'running') continue;
    if (following.has(job.id)) continue;
    const raw =
      (
        job.input as {
          items?: Array<{
            type: QueueItemType | 'fetch' | 'render';
            sourceId?: number;
            provider?: string;
            model?: string;
          }>;
        }
      ).items || [];
    if (!raw.length || raw.some((item) => !['profile', 'generate', 'refine'].includes(item.type)))
      continue;
    const items = raw.map((item) => ({
      id: nextId(),
      type: item.type as QueueItemType,
      targetId: item.sourceId!,
      label: `${item.type}: ${item.sourceId}`,
      provider: item.provider || '',
      model: item.model,
      status: 'running' as const,
      jobId: job.id,
    }));
    state.queue.push(...items);
    emit();
    following.add(job.id);
    void followQueueJob(job, items).finally(() => {
      following.delete(job.id);
    });
  }
}

async function followQueueJob(job: WorkflowJob, expanded: QueueItem[]): Promise<void> {
  let shown: number | null = null;
  const status = await lyricWorkflowApi.follow(job.id, {
    onSnapshot: (snapshot, gap) => {
      if (gap) setPhase('Earlier progress was trimmed; waiting for current status');
      if (snapshot.status === 'interrupted') {
        for (const item of expanded) {
          item.status = 'error';
          item.error = 'Interrupted by server restart';
        }
        emit();
      }
    },
    onEvent: (event) => {
      const data = event.data as {
        index?: number;
        phase?: string;
        text?: string;
        error?: string;
      } | null;
      const item = data?.index === undefined ? null : expanded[data.index];
      // Songs can run in parallel; the live pane follows one at a time.
      // Events from jobs captured before chunks carried an index always show.
      const mine = data?.index === undefined || data.index === shown;
      if (event.type === 'item-start' && item && shown === null) {
        shown = data!.index!;
        resetStream(item.label);
      }
      if (event.type === 'phase' && data?.phase && mine) setPhase(data.phase);
      if (event.type === 'chunk' && data?.text && mine) appendChunk(data.text);
      const ended = (event.type === 'item-result' || event.type === 'item-error') && item;
      if (event.type === 'item-result' && item) {
        item.countCompleted = (item.countCompleted || 0) + 1;
        if (item.countCompleted >= (item.count || 1) && item.status !== 'error')
          item.status = 'done';
      }
      if (event.type === 'item-error' && item) {
        item.status = 'error';
        item.error = data?.error || 'Item failed';
        item.countCompleted = (item.countCompleted || 0) + 1;
      }
      if (ended) {
        if (data!.index === shown) {
          finishStream();
          shown = null;
        }
        emit();
      }
    },
  });
  if (status === 'succeeded') {
    const final = await lyricWorkflowApi.get(job.id);
    const results = (final.job.result as LyricBatchResult | null)?.results || [];
    for (const result of results) {
      const item = expanded[result.index];
      if (!item) continue;
      if (result.status === 'error') {
        item.status = 'error';
        item.error = result.error;
      } else if (item.status !== 'error') item.status = 'done';
      item.countCompleted = Math.max(item.countCompleted || 0, item.count || 1);
    }
    emit();
  }
  if (status !== 'succeeded') {
    for (const item of expanded)
      if (item.status === 'running') {
        item.status = 'error';
        item.error = `Workflow ${status}`;
      }
    emit();
  }
}
