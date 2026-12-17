// types.ts — All shared TypeScript types for HOT-Step CPP
//
// Keep types granular and composable. Import only what you need.

export * from './types/generation';
export * from './types/song';

// User profile shape is shared with the server (server/src/contracts/auth.ts)
// so it can't drift from what GET /api/auth/* actually returns.
import type { AuthUser } from '../../server/src/contracts/auth';
export type { AuthUser as User } from '../../server/src/contracts/auth';

/** Auth state from auto-login */
export interface AuthState {
  user: AuthUser | null;
  token: string | null;
}

/** Available models from ace-server /props */
export interface AceModels {
  models: {
    lm: string[];
    embedding: string[];
    dit: string[];
    vae: string[];
  };
  adapters: string[];
  /** Planner-LM adapters from adapters/lm/ (local HOT-Step feature) */
  lmAdapters?: string[];
  config: {
    max_batch: number;
    mp3_bitrate: number;
  };
  defaults: Record<string, unknown>;
}

// BrowseEntry and AdapterFile are shared with the server
// (server/src/contracts/adapters.ts) instead of a second hand-kept copy.
export type { BrowseEntry, AdapterFile } from '../../server/src/contracts/adapters';

// Model registry types (RegistryFile, StarterPack, DownloadJob) and the
// ModelRegistry response shape are shared with the server — they used to be
// a second, independently hand-kept copy here, and had already drifted
// (missing repoPath/sha256/companions, and the registry response's own
// variant/cudaMajor fields). See server/src/contracts/modelManager.ts.
export type {
  RegistryFile,
  DownloadJob,
  ModelRegistryResponse as ModelRegistry,
} from '../../server/src/contracts/modelManager';
