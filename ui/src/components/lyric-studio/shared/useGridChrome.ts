// useGridChrome.ts — card state shared by AlbumGrid and ArtistGrid.
//
// The rendering half (the "Add …" popover) is gridChrome.tsx; these are the
// hooks, kept out of that file so fast refresh still treats it as a
// components-only module.

import { useState, type RefCallback, type RefObject } from 'react';

/** Cover images that failed to load, by entity id, so each card can fall back
 *  to its gradient without retrying the same broken URL every render. */
export function useImageErrors(): {
  failed: ReadonlySet<number>;
  markFailed: (id: number) => void;
} {
  const [failed, setFailed] = useState<ReadonlySet<number>>(() => new Set());
  return {
    failed,
    markFailed: (id: number) => setFailed((prev) => new Set(prev).add(id)),
  };
}

/**
 * Ref for a card's context menu. The menu is sized against the grid (not the
 * card, which is scaled up on hover) and kept inside the card's width, then
 * re-measured whenever the grid or the card resizes.
 */
export function useGridMenuPosition(
  gridRef: RefObject<HTMLDivElement | null>,
): RefCallback<HTMLDivElement> {
  return (menu: HTMLDivElement | null) => {
    const grid = gridRef.current;
    const card = menu?.parentElement;
    if (!menu || !grid || !card) return;
    const position = () => {
      const bounds = grid.getBoundingClientRect();
      const cardBounds = card.getBoundingClientRect();
      const scale = cardBounds.width / card.offsetWidth;
      const width = bounds.width / scale;
      menu.style.minWidth = `${Math.min(160, width)}px`;
      menu.style.maxWidth = `${width}px`;
      const left = (bounds.left - cardBounds.left) / scale;
      menu.style.left = `${Math.max(left, Math.min(card.offsetWidth - menu.offsetWidth - 8, left + width - menu.offsetWidth))}px`;
    };
    position();
    const observer = new ResizeObserver(position);
    observer.observe(grid);
    observer.observe(card);
    return () => observer.disconnect();
  };
}
