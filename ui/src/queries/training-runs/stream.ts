// stream.ts — the training job's SSE subscription.
//
// Split out of hooks.ts: the bridge owns reconnect and terminal teardown, and
// it changes for stream reasons, not for selection or read reasons.

import { useEffect } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import * as api from '@/services/trainingApi';
import { bridgeRunEvents, type RunBridgeOptions } from './events';
import { trainingQueries } from '@/queries/training-data/queries';
import { activeJob, type Worker } from './queries';
import { subscribeEventSource } from '@/services/sharedEventSource';
import { parseJson } from '@/utils/json';

/** The stream is shared with the chart/log reducers. Replayed terminal
 * frames invalidate once per job; they never start a command or audition.
 * Once the cached job reaches a terminal status the bridge tears down so the
 * EventSource does not reconnect and replay forever. */
export function useRunEvents(
  jobId: string | null | undefined,
  worker: Worker,
  options?: RunBridgeOptions,
) {
  const client = useQueryClient();
  const projectStore = options?.projectStore === true;
  // Disabled observer: reads whatever the projection (or a fetch) has already
  // written into the cache without triggering its own request.
  const status = useQuery({
    ...trainingQueries.job(worker, jobId ?? ''),
    enabled: false,
    select: (j: api.TrainingJobSummary | undefined) => j?.status,
  }).data;
  const terminal = api.isTerminalStatus(status);
  useEffect(() => {
    if (!jobId || terminal) return;
    return bridgeRunEvents(
      client,
      jobId,
      worker,
      (url, subscriber, opts) =>
        subscribeEventSource(url, subscriber, {
          ...opts,
          isTerminal: (data) => {
            const event = parseJson<api.TrainingStreamEvent | null>(data, null);
            return !!event && event.type === 'status' && !activeJob({ status: event.status });
          },
        }),
      { projectStore },
    );
  }, [client, jobId, worker, projectStore, terminal]);
}
