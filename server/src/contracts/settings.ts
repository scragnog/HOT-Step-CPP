// contracts/settings.ts — wire shapes for /api/settings (server/src/routes/settings.ts).
//
// Keep this file free of imports from server services: the UI typecheck
// compiles it, and service modules pull in config.ts and Node-only packages.

export interface EnvResponse {
  /** Exposed .env keys only; unset keys are backfilled with their resolved default. */
  values: Record<string, string>;
  /** Keys that need a restart to take effect — the UI badges them. */
  restartKeys: string[];
}

export interface EnvUpdateResponse {
  updated: string[];
  restartRequired: boolean;
}

/** `services/gpuDevices.ts` uses this as `NvidiaGpu`. */
export interface GpuInfo {
  /** nvidia-smi index — PCI bus order, NOT the CUDA device index. */
  index: number;
  /** "GPU-xxxxxxxx-...." — stable, order-independent, accepted by CUDA_VISIBLE_DEVICES. */
  uuid: string;
  name: string;
  memoryMB: number;
}

export interface GpusResponse { gpus: GpuInfo[] }

/** One row per engine worker (multi-GPU is experimental). `workers[0]` is the
 *  primary; a single row means the opt-in is empty or matched no detected card.
 *  `services/engineWorkers.ts` uses this as `EngineWorkerStatus`. */
export interface EngineWorkerInfo {
  /** "w0" is the primary; secondaries are w1, w2... in opt-in order. */
  readonly id: string;
  readonly index: number;
  readonly primary: boolean;
  /** Pinned card, or null for the primary under an empty opt-in (Settings/Auto pick). */
  readonly gpuUuid: string | null;
  readonly port: number;
  readonly url: string;
  /** Engine log file name in the session log folder. */
  readonly logFile: string;
  /** Live state, written by aceEngineProcess.ts. */
  pid: number | null;
  ready: boolean;
  status: string;
  /** Bumped on every unexpected exit; a job polling across a change is lost. */
  crashSeq: number;
  /** ggml device from the worker's last "[Load] ... backend:" line. */
  device: string | null;
  /** Calls in flight under runWithWorker(); restartWorker() needs 0. */
  busy: number;
}

export interface EngineWorkersResponse {
  workers: EngineWorkerInfo[];
  /** Restart now would be refused: a call is bound to some worker. */
  busy: boolean;
}
