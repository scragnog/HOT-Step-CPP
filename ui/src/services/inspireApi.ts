import { apiClient, type ClientOptions, type ReadOptions } from './httpClient';
import { SLOW_ROUTE_TIMEOUT_MS } from './axiosClient';
import { newId } from '@/utils/id';
// inspireApi.ts — Frontend API client for the Insta-Gen LLM endpoints.
//
// The classic submit-and-poll /inspire job flow is gone: Insta-Gen runs the
// durable workflows in `instaWorkflowApi` at the bottom of this file, and the
// panel types its preview with `InspireResult` below.

export interface InspireResult {
  caption: string;
  lyrics: string;
  title?: string;
  bpm: number;
  duration: number;
  keyScale: string;
  timeSignature: string;
  vocalLanguage: string;
}

// ── External LLM lyric generation ──────────────────────────────────

export interface LlmInspireParams {
  provider: string;
  model?: string;
  genres: string[];
  subject: string;
  language?: string;
  systemPrompt?: string; // Optional client-side prompt override
}

export interface LlmInspireResult {
  lyrics: string;
  caption: string;
  title?: string;
  bpm?: number;
  key?: string;
  timeSignature?: string;
  duration?: number;
  structured: boolean; // true if LLM returned full JSON metadata
  provider: string;
  model: string;
}

export interface InspireProvider {
  id: string;
  name: string;
  available: boolean;
  models: string[];
  default_model: string;
}

/** Generate lyrics via an external LLM provider (synchronous call) */
export async function runLlmInspire(
  params: LlmInspireParams,
  opts?: ClientOptions,
): Promise<LlmInspireResult> {
  return apiClient.post<LlmInspireResult>('/inspire/llm', params, {
    timeout: SLOW_ROUTE_TIMEOUT_MS,
    ...opts,
  });
}

/** Fetch available LLM providers for the Insta-Gen provider dropdown */
export async function fetchInspireProviders(opts?: ReadOptions): Promise<InspireProvider[]> {
  return apiClient.get<InspireProvider[]>('/inspire/llm/providers', opts);
}

/** Ask the LLM to generate a random song subject for the given genres */
export async function generateRandomSubject(
  params: { provider: string; model?: string; genres?: string[] },
  opts?: ClientOptions,
): Promise<string> {
  const data = await apiClient.post<{ subject?: string }>('/inspire/llm/subject', params, {
    timeout: SLOW_ROUTE_TIMEOUT_MS,
    ...opts,
  });
  return data.subject || '';
}

// ── InstaGen system prompt CRUD ──────────────────────────────────

export interface InstagenPromptData {
  name: string;
  default_content: string;
  custom: string | null;
}

/** Fetch the current InstaGen system prompt (custom + default) */
export async function fetchInstagenPrompt(opts?: ReadOptions): Promise<InstagenPromptData> {
  return apiClient.get<InstagenPromptData>('/inspire/llm/prompt', opts);
}

/** Save a custom InstaGen system prompt */
export async function saveInstagenPrompt(value: string): Promise<void> {
  await apiClient.put('/inspire/llm/prompt', { value });
}

/** Reset the InstaGen system prompt to its default */
export async function resetInstagenPrompt(): Promise<void> {
  await apiClient.delete('/inspire/llm/prompt');
}

// Durable Insta-Gen workflows. The preview document is the authority for
// edits; approval names its exact revision.
import {
  studioWorkflowApi as workflowApi,
  followStudioJob as followJob,
} from '@/queries/studios/workflows';
export { followJob };

export interface InstaWorkflowInput {
  caption: string;
  genres: string[];
  lyricMode: 'instrumental' | 'lyrics' | 'lyrics-ai';
  subject: string;
  randomSubject: boolean;
  provider: string;
  model: string;
  vocalLanguage: string;
  thinking: boolean;
  engineParams: Record<string, unknown>;
  expectedBackend: string;
  coResident: boolean;
  cacheLmCodes: boolean;
}

// The Insta-Gen panel displays every one of these failures itself (its inline
// error line covers the submit leg and the SSE job follow alike), so the JSON
// legs stay silent — one notifier per failure.
export const instaWorkflowApi = {
  preview: (input: InstaWorkflowInput, key = newId()) =>
    workflowApi.submit('insta-preview', key, input, { silent: true }),
  direct: (input: InstaWorkflowInput, key = newId()) =>
    workflowApi.submit('insta-direct', key, input, { silent: true }),
  approve: (documentId: string, revision: number, key = `approve:${documentId}:${revision}`) =>
    workflowApi.submit('insta-approve', key, { documentId, revision }, { silent: true }),
  get: workflowApi.get,
  list: workflowApi.list,
  cancel: workflowApi.cancel,
  getDocument: workflowApi.getDocument,
  updateDocument: workflowApi.updateDocument,
};
