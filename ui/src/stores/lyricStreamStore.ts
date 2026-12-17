/**
 * lyricStreamStore.ts — public surface of the lyric-LLM streaming + queue
 * singleton. (Named for what streams: MM3's audio deck is `mm3StreamStore`.)
 *
 * Lives outside a React component's lifecycle so SSE connections and queue state
 * survive navigation between panels. The implementation is split by concern
 * under `stores/lyricStream/`:
 *
 *   core.ts    the one state object, its listeners and the two emitters
 *   stream.ts  the live text pane and the three standalone operations
 *   queue.ts   the bulk queue and the job follower that drives it
 *
 * Every import path stays `@/stores/lyricStreamStore`.
 *
 * Components subscribe via `useStreamingStore()`.
 */

import { useCallback, useSyncExternalStore } from 'react';
import { getSnapshot, subscribe, type StreamingState } from './lyricStream/core';

export type { QueueItem, QueueItemType, StreamingState } from './lyricStream/core';
export {
  addBulkToQueue,
  addToQueue,
  clearQueue,
  removeFromQueue,
  restoreLyricQueue,
} from './lyricStream/queue';
export {
  doSkipThinking,
  startStreamBuildProfile,
  startStreamGenerate,
  startStreamRefine,
} from './lyricStream/stream';

/**
 * Subscribe to the stream state, or to one field of it.
 *
 * A bare call re-renders on every chunk; `useStreamingStore(s => s.queue)` only
 * on a queue change, which is what a panel reading the queue wants. The
 * selector must return a primitive or a reference the store already owns —
 * useSyncExternalStore compares snapshots with Object.is, so a fresh object
 * per call would loop.
 */
export function useStreamingStore(): StreamingState;
export function useStreamingStore<T>(selector: (s: StreamingState) => T): T;
export function useStreamingStore<T>(selector?: (s: StreamingState) => T): T | StreamingState {
  const getSelectedSnapshot = useCallback(
    () => (selector ? selector(getSnapshot()) : getSnapshot()),
    [selector],
  );
  return useSyncExternalStore(subscribe, getSelectedSnapshot, getSelectedSnapshot);
}
