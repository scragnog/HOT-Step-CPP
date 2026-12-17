import { useSyncExternalStore } from 'react';
import type { AbEngine } from './types';

/** Playhead time from an A/B engine, re-rendering on every emitted frame. */
export function useAbTime(
  engine: Pick<AbEngine, 'subscribeTimeStore' | 'getLastTime'>,
): number {
  return useSyncExternalStore(engine.subscribeTimeStore, engine.getLastTime);
}
