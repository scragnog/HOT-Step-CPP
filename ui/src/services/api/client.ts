// client.ts — the API base and the four verb helpers every domain module uses.
import { apiClient, type ClientOptions, type ReadOptions } from '../httpClient';

// get/post/patch/del delegate to the shared client (httpClient.ts) — same
// signatures and error shape (ApiError, a plain Error subclass with status +
// body) every caller in this folder expects. Every read takes a trailing
// `opts?: ReadOptions` so a query function can pass its AbortSignal; writes
// take the wider ClientOptions when they need silent/timeout overrides.

export const BASE = '/api';

// get/post/patch/del delegate to the shared client (httpClient.ts) — same
// signatures and error shape (ApiError, a plain Error subclass with status +
// body) every caller in this file already expects. Every read takes a trailing
// `opts?: ReadOptions` so a query function can pass its AbortSignal; writes
// take the wider ClientOptions when they need silent/timeout overrides.
export const get = <T>(path: string, opts?: ReadOptions): Promise<T> =>
  apiClient.get<T>(path, { signal: opts?.signal });
export const post = <T>(path: string, body?: unknown, opts?: ClientOptions): Promise<T> =>
  apiClient.post<T>(path, body, opts);
export const patch = <T>(path: string, body: unknown, opts?: ClientOptions): Promise<T> =>
  apiClient.patch<T>(path, body, opts);
export const del = <T>(path: string, opts?: ClientOptions): Promise<T> =>
  apiClient.delete<T>(path, opts);
