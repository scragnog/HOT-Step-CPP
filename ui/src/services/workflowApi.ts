// workflowApi.ts — client for /api/workflows: durable workflow jobs and
// revisioned documents (server/src/routes/workflows.ts).
//
// JSON goes through the shared client (httpClient.ts → axiosClient.ts), so a
// stale-revision 409 comes back as ApiError with currentRevision/reason — the
// old WorkflowRequestError class was folded into it. followJob uses fetch for
// authenticated streams and the JSON client for polls. Both resume after the
// last event delivered and report a gap if the server trimmed the history.

import { getGenerationTimeoutMinutes } from '@/utils/audio/generationTimer';
import { getAuthToken } from './axiosClient';
import { ApiError, HttpStatus } from './apiError';
import { apiClient, type ClientOptions } from './httpClient';
import type {
  WorkflowDocument, WorkflowEvent, WorkflowJob, WorkflowJobStatus, WorkflowReplay,
} from '../../../server/src/contracts/workflow';

export type {
  DocumentImportReceipt, DocumentProvenance, DocumentScope, TypedDocument, UnsupportedDocumentVersion,
} from '../../../server/src/contracts/workflow';

/** A JSON request that throws ApiError carrying the stale revision or
 *  unsupported-version reason. Shared by the typed-document domain clients,
 *  whose routes live outside /api/workflows. `url` may carry the `/api` base;
 *  it is stripped because the shared client adds its own. */
export async function revisionedRequest<T>(url: string, method = 'GET', body?: unknown, opts: ClientOptions = {}): Promise<T> {
  return apiClient.request<T>(method, url.replace(/^\/api/, ''), body, opts);
}

const call = <T>(path: string, method = 'GET', body?: unknown, opts?: ClientOptions): Promise<T> =>
  revisionedRequest<T>(`/api/workflows${path}`, method, body, opts);

const id = (v: string) => encodeURIComponent(v);
const FINAL = new Set<WorkflowJobStatus>(['succeeded', 'failed', 'cancelled', 'interrupted']);

export const workflowApi = {
  submitAudio: (kind: string, idempotencyKey: string, input: Record<string, unknown>, opts?: ClientOptions) =>
    call<{ job: WorkflowJob; created: boolean }>('/jobs', 'POST',
      { kind, idempotencyKey, input, generationTimeoutMinutes: getGenerationTimeoutMinutes() }, opts),
  submit: (kind: string, idempotencyKey: string, input: Record<string, unknown>, opts?: ClientOptions) =>
    call<{ job: WorkflowJob; created: boolean }>('/jobs', 'POST', { kind, idempotencyKey, input }, opts),
  list: (filter: { kind?: string; status?: WorkflowJobStatus } = {}) =>
    call<{ jobs: WorkflowJob[] }>(`/jobs?${new URLSearchParams(filter as Record<string, string>)}`),
  get: (jobId: string, after = 0, opts?: ClientOptions) =>
    call<WorkflowReplay>(`/jobs/${id(jobId)}?after=${after}`, 'GET', undefined, opts),
  cancel: (jobId: string) => call<{ job: WorkflowJob }>(`/jobs/${id(jobId)}/cancel`, 'POST', {}),
  retry: (jobId: string) => call<{ job: WorkflowJob }>(`/jobs/${id(jobId)}/retry`, 'POST', {}),

  createDocument: (kind: string, data: Record<string, unknown>) =>
    call<{ document: WorkflowDocument }>('/documents', 'POST', { kind, data }),
  listDocuments: (kind: string) => call<{ documents: WorkflowDocument[] }>(`/documents?kind=${id(kind)}`),
  getDocument: (docId: string) => call<{ document: WorkflowDocument }>(`/documents/${id(docId)}`),
  /** Throws ApiError with status 409 and currentRevision when stale. */
  updateDocument: (docId: string, expectedRevision: number, data: Record<string, unknown>, opts?: ClientOptions) =>
    call<{ document: WorkflowDocument }>(`/documents/${id(docId)}`, 'PUT', { expectedRevision, data }, opts),
  removeDocument: (docId: string, expectedRevision: number) =>
    call<{ removed: true }>(`/documents/${id(docId)}?expectedRevision=${expectedRevision}`, 'DELETE'),
};

export interface FollowHandlers {
  /** The job's state on every (re)connect. `gap` means events since the last
   *  one seen were dropped: rebuild the view from `job`. */
  onSnapshot?: (job: WorkflowJob, gap: boolean) => void;
  /** Each event, once, in order. */
  onEvent: (event: WorkflowEvent) => void;
  /** A connection dropped; it will be retried. */
  onError?: (error: unknown) => void;
}

// Leave HTTP/1.1 connections available for the terminal, navigation and playback.
const MAX_JOB_STREAMS = 2;
const POLL_MS = 2500;
let activeStreams = 0;

async function readJobStream(jobId: string, after: number, handlers: FollowHandlers, signal?: AbortSignal) {
  const token = getAuthToken();
  const response = await fetch(`/api/workflows/jobs/${id(jobId)}/events?after=${after}`, {
    headers: token ? { Authorization: `Bearer ${token}` } : {}, signal,
  });
  if (!response.ok || !response.body) {
    const value = await response.json().catch(() => ({}));
    throw new ApiError(response.status, value.error || `Cannot follow job (${response.status})`, value);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let at;
      while ((at = buffer.indexOf('\n\n')) >= 0) {
        const line = buffer.slice(0, at).split('\n').find(l => l.startsWith('data: '));
        buffer = buffer.slice(at + 2);
        if (!line) continue;
        const frame = JSON.parse(line.slice(6));
        if (frame.type === 'snapshot') handlers.onSnapshot?.(frame.job, frame.gap);
        else if (frame.type === 'event') handlers.onEvent(frame.event);
      }
    }
  } finally {
    // A parse or handler error can leave the response open.
    await reader.cancel().catch(() => {});
  }
}

function waitForNextRead(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise(resolve => {
    function finish() {
      clearTimeout(timer);
      signal?.removeEventListener('abort', finish);
      resolve();
    }
    const timer = setTimeout(finish, ms);
    if (signal?.aborted) finish();
    else signal?.addEventListener('abort', finish, { once: true });
  });
}

/** Follow a job until it finishes or `signal` aborts. Resolves with the
 *  final status, or null when aborted. `after` resumes from a known event.
 *  Renders poll. Other jobs stream when a slot is free and poll otherwise. */
export async function followJob(jobId: string, handlers: FollowHandlers,
  opts: { after?: number; signal?: AbortSignal; retryMs?: number; mode?: 'stream' | 'poll' } = {}): Promise<WorkflowJobStatus | null> {
  const { signal, retryMs = 1000 } = opts;
  let last = opts.after ?? 0;
  let delay = retryMs;
  let connected = false;
  const deliver = (event: WorkflowEvent) => {
    if (event.seq <= last || signal?.aborted) return false;
    last = event.seq;
    handlers.onEvent(event);
    return true;
  };

  while (!signal?.aborted) {
    const stream = opts.mode !== 'poll' && activeStreams < MAX_JOB_STREAMS;
    if (stream) activeStreams++;
    try {
      if (stream) {
        let finalStatus: WorkflowJobStatus | null = null;
        await readJobStream(jobId, last, {
          onSnapshot(job, gap) {
            handlers.onSnapshot?.(job, gap);
            if (FINAL.has(job.status) && job.lastSeq <= last) finalStatus = job.status;
          },
          onEvent(event) {
            if (!deliver(event)) return;
            const status = (event.data as { status?: WorkflowJobStatus } | null)?.status;
            // A retry follows an earlier final status with a new attempt.
            if (event.type === 'status' && status) finalStatus = FINAL.has(status) ? status : null;
          },
        }, signal);
        if (finalStatus) return signal?.aborted ? null : finalStatus;
        connected = false;
        delay = retryMs;
      } else {
        const { job, events, gap } = await workflowApi.get(jobId, last, { signal });
        if (signal?.aborted) return null;
        // An idle poll must not invalidate the song library and lyric queries.
        if (!connected || gap || job.lastSeq > last || FINAL.has(job.status)) handlers.onSnapshot?.(job, gap);
        for (const event of events) deliver(event);
        // The snapshot describes the current attempt, even when the replay
        // contains a previous attempt's failure.
        if (FINAL.has(job.status)) return signal?.aborted ? null : job.status;
        connected = true;
        delay = POLL_MS;
      }
    } catch (err) {
      if (signal?.aborted) return null;
      if (err instanceof ApiError && (err.status === HttpStatus.notFound ||
        err.status === HttpStatus.unauthorized || err.status === HttpStatus.badRequest)) throw err;
      handlers.onError?.(err);
      connected = false;
      delay = Math.min(delay * 2, 10_000);
    } finally {
      if (stream) activeStreams--;
    }
    await waitForNextRead(delay, signal);
  }
  return null;
}
