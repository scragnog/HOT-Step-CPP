// useSongCardSize.ts — the song grid's card size and the view transition that
// animates a column-count change.

import { useCallback, useRef, type RefObject } from 'react';
import { flushSync } from 'react-dom';
import { usePersistedState, writePersistedState } from '@/hooks/usePersistedState';

const CARD_SIZE_KEY = 'hs-songGridCardSize';
export const CARD_SIZE = { min: 120, max: 320, default: 150 };

export function useSongCardSize(): {
  cardSize: number;
  gridRef: RefObject<HTMLDivElement | null>;
  setCardSize: (size: number) => void;
} {
  const [cardSize] = usePersistedState<number>(CARD_SIZE_KEY, CARD_SIZE.default);
  const gridRef = useRef<HTMLDivElement>(null);
  // Cards only change size when the column count does (they stretch to fill
  // the row), and then every card moves at once. A view transition animates
  // that reflow; it starts only when the count actually changes, so slider
  // steps that change nothing cannot cut a running animation short.
  const setCardSize = useCallback(
    (size: number) => {
      const apply = () => flushSync(() => writePersistedState(CARD_SIZE_KEY, size));
      const grid = gridRef.current;
      const reduce = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
      if (!grid || reduce || !document.startViewTransition) {
        apply();
        return;
      }
      const GAP = 12; // gap-3
      const cols = (min: number) => Math.max(1, Math.floor((grid.clientWidth + GAP) / (min + GAP)));
      if (cols(size) === cols(cardSize)) {
        apply();
        return;
      }
      document.startViewTransition(apply);
    },
    [cardSize],
  );
  return { cardSize, gridRef, setCardSize };
}
