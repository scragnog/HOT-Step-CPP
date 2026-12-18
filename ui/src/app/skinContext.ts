// skinContext.ts — how the host's runtime reaches skin-api. A skin never reads this directly.

import type { CreateIntent } from '../../../server/src/contracts/resolution';

export interface SkinRuntime {
  shellId: string;
  /** Start a Create render from content fields. Merges the global controls and settings flags. */
  generate: (content: Record<string, unknown>) => void;
  /** Enqueue a finished Create intent as built (nothing merged under it). Resolves to the queue item id. */
  generateIntent: (intent: CreateIntent) => Promise<string>;
}

/** The runtime of the mounted shell, for plain functions such as generate(). Set by ShellHost. */
export let activeRuntime: SkinRuntime | null = null;
export const setActiveRuntime = (rt: SkinRuntime | null): void => {
  activeRuntime = rt;
};
