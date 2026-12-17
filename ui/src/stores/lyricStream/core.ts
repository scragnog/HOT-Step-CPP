/**
 * streaming/core.ts — the streaming singleton's state, listeners and emitters.
 *
 * Split out of `lyricStreamStore.ts`. Both the live text pane
 * (`stream.ts`) and the bulk queue (`queue.ts`) mutate this one state object, so
 * it lives here rather than in either sibling: `state` is a live binding, and
 * every write is followed by `emit()` or `emitThrottled()`.
 */

export type QueueItemType = 'profile' | 'generate' | 'refine';

export interface QueueItem {
  id: string;
  type: QueueItemType;
  targetId: number;
  label: string;
  provider: string;
  // Mutable queue row: `restoreLyricQueue` copies the job's optional fields in
  // and the follow loop clears `error`/`jobId` on a terminal frame, so
  // present-and-undefined is part of the shape.
  model?: string | undefined;
  status: 'pending' | 'running' | 'done' | 'error';
  error?: string | undefined;
  count?: number | undefined;
  countCompleted?: number | undefined;
  userSubject?: string | undefined;
  /** Suppress LLM reasoning for this run (see CallOptions.noThink server-side). */
  noThink?: boolean | undefined;
  jobId?: string | undefined;
}

export interface StreamingState {
  text: string;
  phase: string;
  done: boolean;
  visible: boolean;
  currentLabel: string;
  queue: QueueItem[];
}

// Cap streaming text to prevent unbounded memory growth from thinking models
export const MAX_STREAM_TEXT = 200_000; // ~200KB trailing window

export let state: StreamingState = {
  text: '',
  phase: '',
  done: false,
  visible: false,
  currentLabel: '',
  queue: [],
};

const listeners = new Set<() => void>();

/** Immediate emit — used for infrequent state changes (queue status, stream start/finish) */
export function emit(): void {
  state = { ...state };
  listeners.forEach((fn) => fn());
}

/**
 * Throttled emit — used during streaming to batch React re-renders.
 * Without this, every chunk (hundreds/sec) triggers a full re-render,
 * creating a render storm that exhausts browser memory.
 */
let emitScheduled = false;
export function emitThrottled(): void {
  if (emitScheduled) return;
  emitScheduled = true;
  requestAnimationFrame(() => {
    emitScheduled = false;
    emit();
  });
}

export function getSnapshot(): StreamingState {
  return state;
}

export function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}
