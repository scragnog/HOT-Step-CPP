// useEditHistory.ts — the editor's undo stack, kept apart from the rendering
// and from the saving. A change calls `record()` once, mutates through
// `setLines`, and undo/redo step whole snapshots. One drag is one record call,
// which is why the editor calls it on the first pointer move rather than every
// move: the granularity of history is a UI decision, so it stays in the UI.
//
// The two stacks are mirrored in refs. `undo` has to read the entry that is
// current when the pointer lands, and — the reason this matters — it must not
// write `lines` from inside a `setPast` updater. React runs that updater during
// render and a `setLines` called there is a side effect in render: React 19
// drops it, so Undo stayed enabled, emptied the stack, and left the sheet
// exactly as it was. Every mutation below updates the refs and then publishes
// them, so undo, redo and a burst of pointer-driven records all see the same
// history.
//
// The stacks outlive the modal. Closing the editor after an autosave and
// reopening the same track used to start from an empty history, so the one
// misplacement noticed after closing had no undo. With a `scope` — the track's
// audio key — the top of both stacks is kept in one versioned browser key and
// restored when the file on screen is still the sheet the history was built
// from. `at` is that sheet: a re-alignment, a retranscription or another window
// changing the file makes the stored stack a guess about a different sheet, so
// it is dropped rather than offered.
//
// The return is `{ data, ...handlers }`: `data` is what the screen reads,
// everything else is something it may call. A component takes the handler slice
// it needs and cannot touch the rest, so `const { data, ...history } =
// useEditHistory(...)` is the whole contract. The types below are inferred from
// this function, never declared by hand, so the two cannot drift.

import { useCallback, useEffect, useRef, useState } from 'react';
import { createVersionedStore } from '@/storage/versionedStore';
import { MAX_HISTORY, type EditLine } from './timingModel';

type LinesUpdater = EditLine[] | ((prev: EditLine[]) => EditLine[]);

/** How many snapshots survive a reload. The top of each stack is the useful part. */
const STORED_HISTORY = 10;

interface StoredHistory {
  /** The track's audio scope: one track's stack never answers for another's. */
  scope: string;
  /** The sheet the stacks were recorded against, so a changed file is rejected. */
  at: EditLine[];
  past: EditLine[][];
  future: EditLine[][];
}

const historyStore = createVersionedStore<StoredHistory>({
  namespace: 'lyric-editor-history',
  version: 1,
  migrate: (value) => {
    if (!value || typeof value !== 'object') return null;
    const raw = value as Partial<StoredHistory>;
    if (
      typeof raw.scope !== 'string' ||
      !Array.isArray(raw.at) ||
      !Array.isArray(raw.past) ||
      !Array.isArray(raw.future)
    )
      return null;
    return { scope: raw.scope, at: raw.at, past: raw.past, future: raw.future };
  },
});

/** Whether the file the editor opened on is the sheet a stored stack describes. */
function sameSheet(a: EditLine[], b: EditLine[]): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

/** The stored stacks, or empty ones when they describe a different sheet. */
function restore(scope: string | undefined, initial: EditLine[]) {
  const saved = scope ? historyStore.read() : null;
  if (!saved || saved.scope !== scope || !sameSheet(saved.at, initial)) {
    return { past: [] as EditLine[][], future: [] as EditLine[][] };
  }
  return {
    past: saved.past.slice(-MAX_HISTORY),
    future: saved.future.slice(0, MAX_HISTORY),
  };
}

export interface EditHistoryOptions {
  /** The track's audio key. Omit to keep the history in memory only. */
  scope?: string;
}

export function useEditHistory(initial: EditLine[], options: EditHistoryOptions = {}) {
  const [lines, setLinesState] = useState<EditLine[]>(initial);
  // Lazy initialisers rather than a ref written during render: the restore is
  // one read of a versioned key, and both stacks come from the same value.
  const [past, setPast] = useState<EditLine[][]>(() => restore(options.scope, initial).past);
  const [future, setFuture] = useState<EditLine[][]>(() => restore(options.scope, initial).future);
  const scopeRef = useRef(options.scope);
  const linesRef = useRef(lines);
  const pastRef = useRef(past);
  const futureRef = useRef(future);

  /**
   * Update the ref in the same call as the state, so `record()` taken on the
   * next pointer event snapshots what is on screen, not what React last
   * rendered.
   */
  const setLines = useCallback((updater: LinesUpdater) => {
    setLinesState((prev) => {
      const next = typeof updater === 'function' ? updater(prev) : updater;
      linesRef.current = next;
      return next;
    });
  }, []);

  /**
   * Mirror the stacks to the browser after every change. `linesRef` is the
   * sheet on screen, which by the next save is the sheet on disk.
   */
  useEffect(() => {
    const scope = scopeRef.current;
    if (!scope) return;
    if (past.length === 0 && future.length === 0) return;
    historyStore.write({
      scope,
      at: linesRef.current,
      past: past.slice(-STORED_HISTORY),
      future: future.slice(0, STORED_HISTORY),
    });
  }, [past, future]);

  const record = useCallback(() => {
    const next = [...pastRef.current, linesRef.current];
    pastRef.current = next.length > MAX_HISTORY ? next.slice(next.length - MAX_HISTORY) : next;
    futureRef.current = [];
    setPast(pastRef.current);
    setFuture(futureRef.current);
  }, []);

  const undo = useCallback(() => {
    const entries = pastRef.current;
    if (entries.length === 0) return;
    const prev = entries[entries.length - 1];
    pastRef.current = entries.slice(0, -1);
    futureRef.current = [linesRef.current, ...futureRef.current].slice(0, MAX_HISTORY);
    linesRef.current = prev;
    setPast(pastRef.current);
    setFuture(futureRef.current);
    setLinesState(prev);
  }, []);

  const redo = useCallback(() => {
    const entries = futureRef.current;
    if (entries.length === 0) return;
    const next = entries[0];
    futureRef.current = entries.slice(1);
    pastRef.current = [...pastRef.current, linesRef.current].slice(-MAX_HISTORY);
    linesRef.current = next;
    setPast(pastRef.current);
    setFuture(futureRef.current);
    setLinesState(next);
  }, []);

  /**
   * Take a new array as one undoable step: the file after an Apply, or a
   * Reload. `reset` is for a first load, where there is nothing to go back to;
   * this is for a replacement the person might want back.
   */
  const replace = useCallback((next: EditLine[]) => {
    pastRef.current = [...pastRef.current, linesRef.current].slice(-MAX_HISTORY);
    futureRef.current = [];
    linesRef.current = next;
    setPast(pastRef.current);
    setFuture(futureRef.current);
    setLinesState(next);
  }, []);

  /** Start over from a fresh file: new lines, no history. */
  const reset = useCallback((next: EditLine[]) => {
    linesRef.current = next;
    pastRef.current = [];
    futureRef.current = [];
    setLinesState(next);
    setPast(pastRef.current);
    setFuture(futureRef.current);
    // The stored stack belonged to the sheet being replaced (a sidecar that
    // landed after the modal opened), so it must not come back on the next open.
    // Only this track's entry is cleared: the key is shared from song to song,
    // and a reset here must not take the stack of the track opened last.
    if (scopeRef.current && historyStore.read()?.scope === scopeRef.current) historyStore.remove();
  }, []);

  return {
    data: {
      lines,
      linesRef,
      canUndo: past.length > 0,
      canRedo: future.length > 0,
    },
    setLines,
    record,
    undo,
    redo,
    reset,
    replace,
  };
}

/** The hook's whole return, so its shape is never written twice. */
type EditHistory = ReturnType<typeof useEditHistory>;
/** What a component may call: the handlers, without the data. */
export type EditHistoryHandlers = Omit<EditHistory, 'data'>;
