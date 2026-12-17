// postprocess.ts — re-running the post-processing chain over a rendered song
// and re-transcribing its lyrics.
import { ApiError, HttpStatus, apiClient, type ReadOptions } from '../httpClient';
import { SLOW_ROUTE_TIMEOUT_MS } from '../axiosClient';

// ── Retranscribe Lyrics ─────────────────────────────────────
export interface PostProcessJobStatus {
  jobId: string;
  songId?: string;
  status: 'pending' | 'running' | 'succeeded' | 'failed';
  stage: string;
  error?: string;
  masteredAudioUrl?: string;
}

/**
 * Run the post-processing chain over an already-rendered song.
 *
 * `params` is the full getGlobalParams() payload built with the master PP
 * toggle forced on — deliberately not a hand-picked subset of PP keys, so a
 * knob added later cannot go quietly missing on this path. The server forces
 * the master switch itself and replaces the fields that belong to the song
 * (instrumental, caption, seed) rather than trusting the current form.
 *
 * Refused with 409 when the song already has a mastered version: the chain is
 * not idempotent and a second pass overcooks it.
 */
export async function runSongPostProcessing(
  songId: string,
  params: Record<string, unknown>,
): Promise<{ jobId: string; status: string; stage: string; stages: string[] }> {
  try {
    // Silent: the post-process dock mirror renders its own inline error line.
    return await apiClient.post(`/songs/${songId}/postprocess`, params, { silent: true });
  } catch (err) {
    if (err instanceof ApiError) {
      const data = (err.body ?? {}) as { alreadyProcessed?: boolean; masteredAudioUrl?: string };
      // The already-processed refusal carries the truth about this song, and the
      // caller uses it to fix its own stale copy. Losing that detail to a bare
      // Error string is what left the UI insisting a mastered track was
      // unmastered — so it rides along on the ApiError itself.
      throw Object.assign(err, {
        alreadyProcessed: !!data.alreadyProcessed,
        masteredAudioUrl: data.masteredAudioUrl as string | undefined,
      });
    }
    throw err;
  }
}

/** Poll a post-processing re-run. Omit jobId to find whatever is in flight for
 *  the song, which is how a reloaded tab re-attaches to a running pass. */
export async function getSongPostProcessingStatus(
  songId: string,
  jobId?: string,
  opts?: ReadOptions,
): Promise<PostProcessJobStatus | null> {
  const qs = jobId ? `?jobId=${encodeURIComponent(jobId)}` : '';
  try {
    return await apiClient.get<PostProcessJobStatus>(`/songs/${songId}/postprocess${qs}`, {
      signal: opts?.signal,
    });
  } catch (err) {
    if (err instanceof ApiError && err.status === HttpStatus.notFound) return null; // nothing in flight
    throw err;
  }
}

/**
 * Throw away a song's post-processed version — the raw render is untouched.
 *
 * The escape hatch for the no-double-cook rule: refusing a second pass is
 * right, but a track has to be able to get out of a bad first one.
 */
export function revertSongPostProcessing(
  songId: string,
): Promise<{ removed: boolean; songId: string }> {
  // Silent: same owner as runSongPostProcessing — the dock mirror's inline line.
  return apiClient.delete(`/songs/${songId}/postprocess`, { silent: true });
}

/** Re-runs Whisper transcription — the server runs it inline, so a full track
 *  can take minutes. */
export function retranscribeLyrics(
  songId: string,
  options?: {
    model?: string;
    language?: string;
    beamSize?: number;
    signal?: AbortSignal;
    force?: boolean;
  },
): Promise<{ success: boolean; lineCount: number; wordCount: number; model?: string }> {
  const { signal, ...body } = options || {};
  // Silent: the retranscribe store owns the single toast for this route, so the
  // global interceptor must not add a second one with the same sentence.
  return apiClient.post(`/songs/${songId}/retranscribe`, body, {
    timeout: SLOW_ROUTE_TIMEOUT_MS,
    silent: true,
    ...(signal ? { signal } : {}),
  });
}
