// settings.ts — Settings and shared-dialog snapshots: server health/version,
// the .env form's source values, GPUs, stem storage, the data folder and the
// file browser's directory listings.

import { queryOptions } from '@tanstack/react-query';
import { adapterApi, healthApi, profileApi, reportLogsApi, settingsApi } from '../../services/api';
import { audioQueueApi } from '../../services/audioQueueApi';
import { dataFolderApi } from '../../services/dataFolderApi';
import {
  workspaceArchiveApi,
  type ArchiveImportJob,
  type ArchiveJob,
} from '../../services/workspaceArchiveApi';
import { updatesApi, type UpdateRestartAttempt } from '../../services/updatesApi';
import { completedUpdate, updatesViewState } from '../../stores/updatesViewState';
import { getStemStats } from '../../services/stemStudioApi';
import { serverKey, sharedKeys } from '../keys';
import { pollWhile } from '../contract';
import type { EngineWorkersResponse } from '../../../../server/src/contracts/settings';
import { byNumber } from '@/utils/sort';

export const healthOptions = () =>
  queryOptions({
    queryKey: serverKey('shell-queue/health'),
    queryFn: ({ signal }) => healthApi.check({ signal }),
  });

/** Seeds the editable .env form. Asked fresh each time the form loads, so
 *  it never starts from values another tab or a restart has replaced. */
export const envOptions = () =>
  queryOptions({
    queryKey: serverKey('shell-queue/env'),
    queryFn: ({ signal }) => settingsApi.getEnv({ signal }),
    staleTime: 0,
  });

export const gpusOptions = () =>
  queryOptions({
    queryKey: sharedKeys.gpus(),
    queryFn: ({ signal }) => settingsApi.getGpus({ signal }),
  });

/** Live worker status. Polled while observed (react-query pauses it in a hidden tab). */
export const ENGINE_WORKERS_POLL_MS = 3000;
export const engineWorkersOptions = () =>
  queryOptions({
    queryKey: sharedKeys.engineWorkers(),
    queryFn: ({ signal }) => settingsApi.getEngineWorkers({ signal }),
    staleTime: 0,
    refetchInterval: pollWhile<EngineWorkersResponse>(() => true, ENGINE_WORKERS_POLL_MS),
  });

/** Log tails for the Report an issue tab; fresh each visit so the report shows the latest lines. */
export const reportLogsOptions = () =>
  queryOptions({
    queryKey: serverKey('shell-queue/report-logs'),
    queryFn: ({ signal }) => reportLogsApi.snapshot({ signal }),
    staleTime: 0,
  });

/** Newest failed audio queue item, for the Report an issue tab. Auth. */
export const reportFailedJobOptions = () =>
  queryOptions({
    queryKey: serverKey('shell-queue/report-failed-job', { auth: true }),
    queryFn: async ({ signal }) => {
      const { items } = await audioQueueApi.list({ signal });
      return (
        items.filter((i) => i.status === 'failed').sort(byNumber((x) => x.updatedAt, 'desc'))[0] ??
        null
      );
    },
    staleTime: 0,
  });

/** One engine's saved parameter profiles. Scoped by backend: a profile belongs
 *  to the engine it was saved on. */
export const profilesOptions = (backend: string) =>
  queryOptions({
    queryKey: serverKey('shell-queue/profiles', { backend }),
    queryFn: ({ signal }) => profileApi.list(backend, { signal }),
  });

export const stemStatsOptions = () =>
  queryOptions({
    queryKey: serverKey('shell-queue/stem-stats'),
    queryFn: ({ signal }) => getStemStats({ signal }),
    staleTime: 0,
  });

/** The data folder and any pending move. Fresh on every visit: a scheduled
 *  move changes it, and a restart applies it. */
export const dataFolderOptions = () =>
  queryOptions({
    queryKey: serverKey('shell-queue/data-folder'),
    queryFn: ({ signal }) => dataFolderApi.location({ signal }),
    staleTime: 0,
  });

/** The data folder as a pending import will leave it. Called only while an
 *  import is being verified, so it has its own key (the verification id) and no
 *  cache: the answer is read once and the caller decides when to ask again. */
export const workspaceArchiveVerifyOptions = (verifyImport: string) =>
  queryOptions({
    queryKey: serverKey('shell-queue/data-folder', { filters: { verifyImport } }),
    queryFn: ({ signal }) => dataFolderApi.location({ signal }),
  });

/** The workspace export job; polled while it holds or runs. */
export const workspaceArchiveJobOptions = () =>
  queryOptions({
    queryKey: serverKey('shell-queue/workspace-archive-job'),
    queryFn: ({ signal }) => workspaceArchiveApi.job({ signal }),
    staleTime: 0,
    refetchInterval: pollWhile<{ job: ArchiveJob | null }>(
      (d) => d?.job?.state === 'holding' || d?.job?.state === 'running',
      1000,
    ),
  });

/** The workspace import job; polled while it runs. The server restarts when it finishes, so the poll then fails and backs off. */
export const workspaceArchiveImportJobOptions = () =>
  queryOptions({
    queryKey: serverKey('shell-queue/workspace-archive-import-job'),
    queryFn: ({ signal }) => workspaceArchiveApi.importJob({ signal }),
    staleTime: 0,
    refetchInterval: pollWhile<{ job: ArchiveImportJob | null }>(
      (d) => d?.job?.state === 'running',
      1000,
    ),
  });

/** Bytes per category, blockers and (when given) the destination's checks. Fresh per ask. */
export const workspaceArchivePreviewOptions = (destination: string) =>
  queryOptions({
    queryKey: serverKey('shell-queue/workspace-archive-preview', { filters: { destination } }),
    queryFn: ({ signal }) => workspaceArchiveApi.preview(destination, { signal }),
    staleTime: 0,
  });

/** An explicit adapter-folder scan (a read-only POST). Fresh per click.
 *  Owned by global-models; re-exported so settings-area consumers keep one
 *  import surface. */
export { adapterScanOptions } from '@/queries/global-models/options';

/** One directory listing in the file browser. Fresh each time it is opened,
 *  since files come and go; the cache only joins repeated requests. */
export const browseOptions = (dir: string, filter?: string) =>
  queryOptions({
    queryKey: sharedKeys.browse(dir, filter),
    queryFn: ({ signal }) => adapterApi.browse(dir, filter, { signal }),
    staleTime: 0,
  });

/** The server's cached update notice. Never calls GitHub; a manual check
 *  writes its result straight into this entry. */
export const updatesStatusOptions = () =>
  queryOptions({
    queryKey: serverKey('shell-queue/updates'),
    queryFn: ({ signal }) => updatesApi.status({ signal }),
    staleTime: 0,
    refetchInterval: (q) => {
      const s = q.state.data;
      return s && updatesViewState(s).active ? 1000 : s?.checking ? 2000 : false;
    },
  });

/** Restart probes continue through network failures and 503, including hidden tabs. */
export const updateReconnectOptions = (attempt: UpdateRestartAttempt) =>
  queryOptions({
    queryKey: serverKey('shell-queue/update-reconnect', { id: String(attempt.startedAt) }),
    queryFn: async ({ signal }) => {
      await updatesApi.health({ signal });
      return completedUpdate(await updatesApi.status({ signal }), attempt);
    },
    staleTime: 0,
    retry: false,
    refetchInterval: (q) => (q.state.data ? false : 1000),
    refetchIntervalInBackground: true,
  });
