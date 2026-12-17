// system.ts — models, health, shutdown, settings, logs, profiles and the model
// manager. The shell needs these before any studio is opened.
import type { ModelRegistry } from '@/types';
import type { HealthResponse } from '../../../../server/src/contracts/health';
import type { RestartResponse, ShutdownResponse } from '../../../../server/src/contracts/shutdown';
import type { ReportLogsResponse } from '../../../../server/src/contracts/reportLogs';
import type {
  EngineWorkersResponse,
  EnvResponse,
  EnvUpdateResponse,
  GpusResponse,
} from '../../../../server/src/contracts/settings';
import type {
  ProfileFile,
  ListProfilesResponse,
  SaveProfileResponse,
  RenameProfileResponse,
  DeleteProfileResponse,
} from '../../../../server/src/contracts/profiles';
import type { DownloadStartResponse } from '../../../../server/src/contracts/modelManager';
import type { ReadOptions } from '../httpClient';
import { BASE, del, get, patch, post } from './client';

// ── Health ──────────────────────────────────────────────────
export const healthApi = {
  check: (opts?: ReadOptions) => get<HealthResponse>('/health', opts),
};

// ── Shutdown ────────────────────────────────────────────────
export const shutdownApi = {
  quit: () => post<ShutdownResponse>('/shutdown', {}, { silent: true }),
  /** Ask the server to restart itself (applies restart-required .env keys).
   *  The connection is torn down as the server goes, so a rejected promise is
   *  the expected outcome — silent, and callers swallow it. */
  restart: () => post<RestartResponse>('/shutdown/restart', {}, { silent: true }),
};
// ── Settings / .env ─────────────────────────────────────────
export const settingsApi = {
  /** Read current .env values for exposed keys */
  getEnv: (opts?: ReadOptions) => get<EnvResponse>('/settings/env', opts),
  /** Update .env values (partial — only send changed keys). Silent: the
   *  settings env form renders this failure itself (its status line), so a
   *  transport toast would be a second copy of the same error. */
  updateEnv: (values: Record<string, string>) =>
    post<EnvUpdateResponse>('/settings/env', { values }, { silent: true }),
  /** Detect available GPUs via nvidia-smi. `uuid` is what the picker stores in
   *  CUDA_VISIBLE_DEVICES — the index is display-only, because nvidia-smi and
   *  CUDA number GPUs differently (issue #153). */
  getGpus: (opts?: ReadOptions) => get<GpusResponse>('/settings/gpus', opts),
  /** Per-worker engine status for the experimental multi-GPU section. */
  getEngineWorkers: (opts?: ReadOptions) =>
    get<EngineWorkersResponse>('/settings/engine-workers', opts),
};

export const reportLogsApi = {
  snapshot: (opts?: ReadOptions) => get<ReportLogsResponse>('/logs/snapshot', opts),
};

// ── Parameter Profiles ──────────────────────────────────────
// ParamProfile is shared with the server (server/src/contracts/profiles.ts),
// re-exported under this file's existing public name for it.
export type ParamProfile = ProfileFile;

// Profiles are per engine: `backend` is the backend id they belong to.
export const profileApi = {
  /** List one engine's saved profiles (full data inline) */
  list: (backend: string, opts?: ReadOptions) =>
    get<ListProfilesResponse>(`/profiles?backend=${encodeURIComponent(backend)}`, opts),
  /** Save or overwrite a named profile. Silent: ProfilesModal renders the
   *  mutation failure in its own error line. */
  save: (backend: string, name: string, data: Record<string, unknown>) =>
    post<SaveProfileResponse>('/profiles', { name, data, backend }, { silent: true }),
  /** Rename a profile (data unchanged). Silent: ProfilesModal's error line. */
  rename: (backend: string, name: string, newName: string) =>
    patch<RenameProfileResponse>(
      `/profiles/${encodeURIComponent(name)}?backend=${encodeURIComponent(backend)}`,
      { newName },
      { silent: true },
    ),
  /** Delete a profile. Silent: ProfilesModal's error line. */
  remove: (backend: string, name: string) =>
    del<DeleteProfileResponse>(
      `/profiles/${encodeURIComponent(name)}?backend=${encodeURIComponent(backend)}`,
      { silent: true },
    ),
};

// ── Model Manager ───────────────────────────────────────────
export const modelManagerApi = {
  /** Get full model registry with installed status */
  registry: (opts?: ReadOptions) => get<ModelRegistry>('/model-manager/registry', opts),
  /** Start downloading a model file. Optional hfToken is forwarded to
   *  huggingface.co as a Bearer token (gated repos only). */
  download: (fileId: string, hfToken?: string) =>
    post<DownloadStartResponse>(
      '/model-manager/download',
      hfToken ? { fileId, hfToken } : { fileId },
    ),
  /** Cancel an active download */
  cancel: (jobId: string) => post<{ ok: boolean }>(`/model-manager/download/${jobId}/cancel`),
  /** Resume a paused/failed download */
  resume: (jobId: string) => post<DownloadStartResponse>(`/model-manager/download/${jobId}/resume`),
  /** Delete an installed model file */
  deleteFile: (filename: string) =>
    del<{ ok: boolean }>(`/model-manager/files/${encodeURIComponent(filename)}`),
  /** SSE endpoint URL for download progress */
  downloadsStreamUrl: `${BASE}/model-manager/downloads`,
};
