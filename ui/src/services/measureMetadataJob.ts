// measureMetadataJob.ts — one BPM/key measurement, off the dialog.
//
// The run outlives the sheet: it polls /analyze/jobs and writes progress into
// the query cache, so closing the dialog and reopening the track still shows a
// running measurement or its result. It lives in services/ because a component
// may not read the cache imperatively with `client.query()`
// (docs/dev/tanstack-query.md, the P8 appendix).

import type { QueryClient } from '@tanstack/react-query';
import type { TFunction } from 'i18next';
import { apiClient } from '@/services/httpClient';
import { songOptions } from '@/queries/shell-queue/songs';
import { measuredMetadata } from '@/utils/library/measuredMetadata';
import type {
  MetadataMeasurementBackends,
  MetadataMeasurementJobStatus,
  MetadataMeasurementResult,
} from '../../../server/src/contracts/preferences';
import type { Song } from '@/types';

export type Measurement = {
  selection: MetadataMeasurementBackends;
  progress?: Extract<MetadataMeasurementJobStatus, { status: 'queued' | 'running' }>;
  result?: {
    song: Song;
    patch: NonNullable<ReturnType<typeof measuredMetadata>>;
    bpmBackend: MetadataMeasurementResult['bpmBackend'];
    keyBackend: MetadataMeasurementResult['keyBackend'];
  };
};

/** The cache key this job writes into, derived the same way the dialog reads it. */
export function measurementKeyFor(songId: string): unknown[] {
  return [...songOptions(songId).queryKey, 'metadata-measurement'];
}

/**
 * Measure one track and return its finished result.
 *
 * Progress lands in the cache under the measurement key; the caller decides
 * what to tell the user, because only it knows whether the sheet is still open.
 */
export async function runMeasurement(args: {
  client: QueryClient;
  songId: string;
  backends: MetadataMeasurementBackends;
  t: TFunction;
}): Promise<NonNullable<Measurement['result']>> {
  const { client, songId, backends, t } = args;
  const songQuery = songOptions(songId);
  const measurementKey = measurementKeyFor(songId);
  const fresh = await client.query({
    queryKey: measurementKey,
    retry: false,
    gcTime: 30 * 60_000,
    // Keep polling if the dialog unmounts. The result stays in the cache
    // so reopening this track lets the user review and confirm it.
    queryFn: async (): Promise<Measurement> => {
      client.setQueryData<Measurement>(measurementKey, { selection: backends });
      const { song } = await client.query({ ...songQuery, staleTime: 0 });
      const audioUrl = song.audioUrl || song.audio_url;
      if (!audioUrl)
        throw new Error(t('metadata.measureNoAudio', 'This track has no audio to measure.'));
      const { id } = await apiClient.post<{ id: string }>(
        '/analyze/jobs',
        { audioUrl, ...backends },
        { silent: true },
      );
      for (;;) {
        const job = await apiClient.get<MetadataMeasurementJobStatus>('/analyze/jobs/' + id, {
          silent: true,
        });
        if (job.status === 'failed') throw new Error(job.error);
        if (job.status === 'done') {
          const patch = measuredMetadata(job.result);
          if (!patch)
            throw new Error(
              t('metadata.measureNoResult', 'No BPM or key could be measured. No metadata was saved.'),
            );
          return {
            selection: backends,
            result: {
              song,
              patch,
              bpmBackend: job.result.bpmBackend,
              keyBackend: job.result.keyBackend,
            },
          };
        }
        client.setQueryData<Measurement>(measurementKey, {
          selection: backends,
          progress: job,
        });
        await new Promise((resolve) => setTimeout(resolve, 1000));
      }
    },
  });
  if (!fresh.result) throw new Error(t('metadata.measureNoResult', 'No BPM or key could be measured. No metadata was saved.'));
  return fresh.result;
}
