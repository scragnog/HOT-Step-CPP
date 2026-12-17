// client.ts — Training transport, worker selection and the base-path rules.
//
// `request()` follows the "Train on" selection and is for JOB CONTROL ONLY:
// start/cancel/status of a job running there. `localRequest()` always talks to
// this machine's own index (run records, previews, ladder review, scores,
// cleanup, finish). trainingApi.ts carries the full rationale.
import { apiClient, type ReadOptions } from '../httpClient';
import { readStringOrNull, removeKey, writeString } from '@/utils/storage/storageJson';
import { parseJson } from '@/utils/json';

export type { ReadOptions };

/** `silent` rides here too: a caller that renders the command's failure
 *  itself (an inline error line) opts out of the global toast per call. */
export interface TrainingTarget {
  worker?: string | null;
  silent?: boolean;
}
export interface TrainingReadOptions extends TrainingTarget, ReadOptions {}

const WORKER_KEY = 'hotstep.trainingWorker';
export const LOCAL_BASE = '/api/training';
const workerBase = (name: string | null) =>
  name ? `/api/workers/${encodeURIComponent(name)}/api/training` : LOCAL_BASE;
let trainingWorker: string | null = readStringOrNull(WORKER_KEY) || null;
let API_BASE = workerBase(trainingWorker);
/** The base for a captured worker, or the current selection when undefined. */
export const trainingBase = (worker?: string | null) =>
  worker === undefined ? API_BASE : workerBase(worker);

export const getTrainingWorker = () => trainingWorker;
export function setTrainingWorker(name: string | null): void {
  trainingWorker = name;
  API_BASE = workerBase(name);
  if (name) writeString(WORKER_KEY, name);
  else removeKey(WORKER_KEY);
}

// ── request helpers ───────────────────────────────────────────────────────

// All JSON traffic goes through the shared axios instance (axiosClient.ts):
// failures arrive as ApiError from the global interceptor, and the bearer is
// injected from the session accessor. `init` keeps the legacy RequestInit
// shape so call sites don't change; bodies are the JSON strings jsonBody()
// makes, parsed back to objects for the adapter to re-serialize identically.
/** Transport flags ride alongside the legacy RequestInit shape: `timeout` and
 *  `silent` (skip the global failure toast — for calls whose caller renders
 *  the error itself). */
type TrainingInit = RequestInit & { timeout?: number; silent?: boolean };

function initToArgs(init?: TrainingInit): { method: string; body?: unknown } {
  const method = (init?.method ?? 'GET').toUpperCase();
  const body =
    init?.body == null
      ? undefined
      : typeof init.body === 'string'
        ? parseJson<unknown>(init.body, undefined)
        : init.body;
  return { method, body };
}

export async function request<T>(
  path: string,
  init?: TrainingInit,
  target?: TrainingReadOptions,
): Promise<T> {
  const { method, body } = initToArgs(init);
  return apiClient.request<T>(method, path, body, {
    signal: target?.signal,
    timeout: init?.timeout,
    baseURL: trainingBase(target?.worker),
    silent: init?.silent ?? target?.silent,
  });
}

/** Same as `request`, but always this machine — never "Train on". Use for
 *  run records, ladder review, finished-run previews, rung/album scores,
 *  cleanup and finish. See the API_BASE comment above. */
export async function localRequest<T>(
  path: string,
  init?: TrainingInit,
  opts?: ReadOptions,
): Promise<T> {
  const { method, body } = initToArgs(init);
  return apiClient.request<T>(method, path, body, {
    signal: opts?.signal,
    timeout: init?.timeout,
    baseURL: LOCAL_BASE,
    silent: init?.silent,
  });
}

export function jsonBody(body: unknown): RequestInit {
  return { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body ?? {}) };
}

// ── Workers transport (/api/workers, always this PC's server) ──────────────

async function workersRequest<T>(
  path: string,
  init?: TrainingInit,
  opts?: ReadOptions,
): Promise<T> {
  const { method, body } = initToArgs(init);
  return apiClient.request<T>(method, path, body, {
    signal: opts?.signal,
    timeout: init?.timeout,
    baseURL: '/api/workers',
    silent: init?.silent,
  });
}

export { workersRequest };
