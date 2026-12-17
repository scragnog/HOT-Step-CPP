import type { AudioQueueItem } from '@/types/audioQueue';
import { readStringOrNull } from '@/utils/storage/storageJson';
import { OWNER_KEY } from './migrationRun';

export interface AudioGenQueueState {
  items: AudioQueueItem[];
  completionCounter: number;
  awaitingResume: number;
}

export type QueueOwner = 'browser' | 'migrating' | 'server';

/** 'browser' is the never-decided state: no key, or a v1.3.x/rolled-back
 *  'browser' value, which the load-time decision imports like any other. */
export function queueOwner(): QueueOwner {
  const value = readStringOrNull(OWNER_KEY);
  return value === 'server' || value === 'migrating' ? value : 'browser';
}

export const rt = {
  state: { items: [], completionCounter: 0, awaitingResume: 0 } as AudioGenQueueState,
  manualIds: new Set<string>(),
  listeners: new Set<() => void>(),
  nextId: 0,
  resumeCalled: false,
  heldIds: new Set<string>(),
  lastToken: null as string | null,
  hydratedSongIds: new Set<string>(),
  deliveredSongIds: new Set<string>(),
  serverProjectionBusy: false,
  serverProjectionAgain: false,
  applyChain: Promise.resolve() as Promise<void>,
  ownerDecision: null as Promise<void> | null,
};

export function _emit(): void {
  rt.state = { ...rt.state, items: [...rt.state.items] };
  rt.listeners.forEach((fn) => fn());
}

export function _getSnapshot(): AudioGenQueueState {
  return rt.state;
}

export function _subscribe(listener: () => void): () => void {
  rt.listeners.add(listener);
  return () => rt.listeners.delete(listener);
}

export function _genId(): string {
  return `aq-${Date.now()}-${rt.nextId++}`;
}

export function _claimSongDelivery(songId: string): boolean {
  if (rt.deliveredSongIds.has(songId)) return false;
  rt.deliveredSongIds.add(songId);
  return true;
}
