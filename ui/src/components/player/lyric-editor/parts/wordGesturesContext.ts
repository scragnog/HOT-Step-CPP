// wordGesturesContext.ts — the gesture handlers behind a ref.
//
// A chip is a drag target, and the handlers it calls are rebuilt whenever the
// selection, the zoom or the lines change. Passing the object down as a prop
// would make every chip a re-render target on every playhead tick, because
// `useWordGestures` returns a fresh object each render. The timeline keeps the
// current handlers in a ref (`useLatest`, so the write happens in the commit
// phase) and hands that ref down instead: it never changes identity, so a tick
// reaches no chip, and a handler called from a chip is always the latest one.
import { createContext, useContext } from 'react';
import type { WordGestures } from '../useWordGestures';

/** The live handlers, written by the timeline after every commit. */
export const WordGesturesContext = createContext<React.RefObject<WordGestures> | null>(null);

/**
 * The current gesture handlers. Throws outside the timeline, because a chip
 * with no way to drag would be a button that silently does nothing.
 */
export function useWordGesturesRef(): React.RefObject<WordGestures> {
  const ref = useContext(WordGesturesContext);
  if (!ref) throw new Error('a word chip renders inside LyricEditorTimeline only');
  return ref;
}
