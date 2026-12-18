// generate.ts — generation submit/status/cancel, intent previews and the
// timeout stamp every request carries.
import type { GenerationJob, GenerationParams } from '@/types';
import { getGenerationTimeoutMinutes } from '@/utils/audio/generationTimer';
import { readMedia } from '../mediaTransport';
import type {
  ResolveIntent,
  ResolvePreviewResponse,
} from '../../../../server/src/contracts/resolution';
import type { ReadOptions } from '../httpClient';
import { SLOW_ROUTE_TIMEOUT_MS } from '@/services/axiosClient';
import { get, post } from './client';

// ── Generation ──────────────────────────────────────────────

/** Stamp the user's configured generation timeout onto an outbound request.
 *
 *  The server clamps `generationTimeoutMinutes` and falls back to 45 min when
 *  the field is absent (routes/generate.ts pollUntilDone). Only the Create
 *  queue used to set it, so Cover Studio, Repaint Studio, InstaGen and Song
 *  Builder all silently ran on the 45 min default no matter what Settings said
 *  (issue #97). Stamping it here means every caller of submit() gets it, and a
 *  new studio can't reintroduce the same gap.
 *
 *  A caller that already set the field keeps its own value. */
function withTimeout(params: GenerationParams): GenerationParams {
  if ('generationTimeoutMinutes' in params && typeof params.generationTimeoutMinutes === 'number')
    return params;
  return { ...params, generationTimeoutMinutes: getGenerationTimeoutMinutes() } as GenerationParams;
}

/** The same default for an intent the server resolves, in its params and, for
 *  a written song, its app settings. Values the intent already has stay. */
export function withIntentTimeout<T extends ResolveIntent>(intent: T): T {
  const timeout = getGenerationTimeoutMinutes();
  const params =
    typeof intent.params.generationTimeoutMinutes === 'number'
      ? intent.params
      : { ...intent.params, generationTimeoutMinutes: timeout };
  return intent.kind === 'written-song'
    ? {
        ...intent,
        params,
        settings: {
          ...intent.settings,
          app: {
            ...intent.settings?.app,
            generationTimeoutMinutes:
              typeof intent.settings?.app?.generationTimeoutMinutes === 'number'
                ? intent.settings.app.generationTimeoutMinutes
                : timeout,
          },
        },
      }
    : { ...intent, params };
}

/** A rendered file (`/audio/...`, outside `/api`) as a blob, or null when the
 *  server does not have it. */
export async function fetchAudioBlob(url: string): Promise<Blob | null> {
  const res = await readMedia(url);
  return res.ok ? res.blob() : null;
}

export const generateApi = {
  preview: (intent: ResolveIntent) => post<ResolvePreviewResponse>('/resolve/preview', intent),
  previewIntent: (intent: ResolveIntent): Promise<ResolvePreviewResponse> =>
    generateApi.preview(withIntentTimeout(intent)),
  submit: (params: GenerationParams) =>
    post<{ jobId: string; status: string }>('/generate', withTimeout(params)),
  /** YuE2 score preview: plan the lead sheet only and return it, no audio.
   *  `seed` is the one the plan used, so the follow-up render can pin it.
   *  Slow-route timeout (#430): a model load plus a plan that runs to the token
   *  cap passes 60 s on a 12 GB card, and the default timeout then dropped the
   *  connection, which cancels the plan and reads as an unreachable server. */
  yue2Plan: (params: Partial<GenerationParams>) =>
    post<{
      abc: string;
      seed: number;
      end_reason: string;
      health: {
        verdict: string;
        reason: string;
        bars: number;
        estSeconds?: number;
        sections: string[];
      };
    }>('/generate/yue2/plan', params, { timeout: SLOW_ROUTE_TIMEOUT_MS }),
  status: (jobId: string, opts?: ReadOptions) =>
    get<GenerationJob>(`/generate/status/${jobId}`, opts),
  cancel: (jobId: string) => post<{ success: boolean }>(`/generate/cancel/${jobId}`),
  cancelAll: () => post<{ success: boolean; cancelled: number }>('/generate/cancel-all'),
  queueStatus: (opts?: ReadOptions) =>
    get<{
      depth: number;
      running: boolean;
      current: {
        id: string;
        status: string;
        stage: string;
        progress: number;
        age: number;
        aceJobId?: string;
      } | null;
      pending: number;
    }>('/generate/queue', opts),
  resetQueue: () =>
    post<{ success: boolean; cancelled: number; drained: number }>('/generate/reset-queue'),
};
