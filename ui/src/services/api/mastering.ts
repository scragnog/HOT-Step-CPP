// mastering.ts — reference mastering, adapter discovery and the VST3 chain.
import type {
  UploadReferenceResponse,
  ListReferencesResponse,
  DeleteReferenceResponse,
  RunMasteringResponse,
} from '../../../../server/src/contracts/mastering';
import type {
  BrowseResponse,
  ScanResponse,
  LmAdaptersResponse,
} from '../../../../server/src/contracts/adapters';
import type {
  VstPlugin,
  ChainEntry,
  ScanPluginsResponse,
  GetChainResponse,
  UpdateChainResponse,
  GuiResponse,
  MonitorStartResponse,
  MonitorStopResponse,
  MonitorSwitchResponse,
  MonitorStatusResponse,
  MonitorSeekResponse,
} from '../../../../server/src/contracts/vst';
import { apiClient, type ReadOptions } from '../httpClient';
import { SLOW_ROUTE_TIMEOUT_MS } from '../axiosClient';
import { del, get, post } from './client';

// ── Mastering ───────────────────────────────────────────────
export const masteringApi = {
  /** Upload a reference track (XHR under the hood, for progress). */
  uploadReference: (file: File) =>
    apiClient.upload<UploadReferenceResponse>('/mastering/upload-reference', [
      { field: 'file', file },
    ]),
  /** List uploaded reference tracks */
  listReferences: (opts?: ReadOptions) =>
    get<ListReferencesResponse>('/mastering/references', opts),
  /** Delete a reference track */
  deleteReference: (name: string) => del<DeleteReferenceResponse>(`/mastering/references/${name}`),
  /** Run mastering on an existing song — blocks server-side for minutes. */
  run: (songId: string, referenceName: string) =>
    post<RunMasteringResponse>(
      '/mastering/run',
      { songId, referenceName },
      { timeout: SLOW_ROUTE_TIMEOUT_MS },
    ),
};

// ── Adapters ────────────────────────────────────────────────
export const adapterApi = {
  /** Browse directory — returns entries (dirs + filtered files). Slow on
   *  network filesystems, so it gets the slow-route timeout. */
  browse: (dirPath: string, filter?: string, opts?: ReadOptions) =>
    apiClient.get<BrowseResponse>(
      `/adapters/browse?path=${encodeURIComponent(dirPath)}${filter ? `&filter=${encodeURIComponent(filter)}` : ''}`,
      { ...opts, timeout: SLOW_ROUTE_TIMEOUT_MS },
    ),
  /** Scan folder for .safetensors files. A POST, but a pure read; a recursive
   *  scan of a large library can take minutes. Silent: AdaptersDropdown's scan
   *  command renders the failure in its own inline line, so the transport must
   *  not also toast. */
  scan: (folder: string, opts?: ReadOptions) =>
    apiClient.post<ScanResponse>(
      '/adapters/scan',
      { folder },
      { signal: opts?.signal, timeout: SLOW_ROUTE_TIMEOUT_MS, silent: true },
    ),
  /** Planner-LM adapters (local HOT-Step feature). Scans `folder` when given,
   *  else every per-size root (lm-06b/lm-17b/lm-4b) plus the legacy flat lm/.
   *  `lmSize` comes from the parent folder (new layout) or the legacy -<size>
   *  name suffix; `trigger` is the embedded trigger word when present. */
  lmList: (folder?: string, opts?: ReadOptions) =>
    get<LmAdaptersResponse>(
      `/adapters/lm${folder ? `?folder=${encodeURIComponent(folder)}` : ''}`,
      opts,
    ),
};

// ── VST3 Post-Processing ────────────────────────────────────
// VstPlugin and ChainEntry are shared with the server
// (server/src/contracts/vst.ts); re-exported under VstChainEntry, this
// file's existing public name for it.
export type { VstPlugin };
export type VstChainEntry = ChainEntry;

export const vstApi = {
  /** Scan for installed VST3 plugins */
  scan: (opts?: ReadOptions) => get<ScanPluginsResponse>('/vst/scan', opts),
  /** Get current chain config */
  getChain: (opts?: ReadOptions) => get<GetChainResponse>('/vst/chain', opts),
  /** Update chain config */
  updateChain: (plugins: VstChainEntry[]) =>
    apiClient.put<UpdateChainResponse>('/vst/chain', { plugins }),
  /** Launch plugin GUI */
  openGui: (pluginPath: string, uid?: string) => post<GuiResponse>('/vst/gui', { pluginPath, uid }),
  /** Chain uids whose editor window process is still running */
  openGuis: (opts?: ReadOptions) => get<{ uids: string[] }>('/vst/gui/open', opts),
  /** Start real-time monitor */
  monitorStart: (trackPath: string) =>
    post<MonitorStartResponse>('/vst/monitor/start', { trackPath }),
  /** Stop monitor */
  monitorStop: () => post<MonitorStopResponse>('/vst/monitor/stop', {}),
  /** Switch monitor to a different track */
  monitorSwitch: (trackPath: string) =>
    post<MonitorSwitchResponse>('/vst/monitor/switch', { trackPath }),
  /** Get monitor status */
  monitorStatus: (opts?: ReadOptions) => get<MonitorStatusResponse>('/vst/monitor/status', opts),
  /** Seek monitor to a position */
  monitorSeek: (position: number) => post<MonitorSeekResponse>('/vst/monitor/seek', { position }),
};
