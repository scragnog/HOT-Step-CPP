// useMediaQuery.ts — subscribe to a CSS media query from React. Split out of
// shared/overlays/BottomSheet.tsx so that file exports components only
// (react-refresh/only-export-components); it is not sheet behaviour, and the
// player and the song menu both need the phone breakpoint.

import { useEffect, useState } from 'react';

/** True while the media query matches; follows changes. */
export function useMediaQuery(query: string): boolean {
  const [matches, setMatches] = useState(
    () => typeof window !== 'undefined' && !!window.matchMedia && window.matchMedia(query).matches,
  );
  useEffect(() => {
    if (!window.matchMedia) return;
    const mq = window.matchMedia(query);
    const on = () => setMatches(mq.matches);
    on();
    mq.addEventListener('change', on);
    return () => mq.removeEventListener('change', on);
  }, [query]);
  return matches;
}

/** Phone layout: matches the app's max-[1023px] breakpoint. */
export const useIsMobile = () => useMediaQuery('(max-width: 1023px)');

/** Portrait tablet. The three-column studios cannot fit their panes here, so
 *  they behave like their narrow layout. Named once: Stem Builder, Stem Studio
 *  and Repaint Studio each carried a copy of the query and its listener. */
const PORTRAIT_TABLET_QUERY = '(orientation: portrait) and (min-width: 1024px)';
export const useIsPortraitTablet = () => useMediaQuery(PORTRAIT_TABLET_QUERY);

/** Desktop landscape: the width at which mobile sheets and drawers close,
 *  because the control that opened them is hidden. */
export const LANDSCAPE_DESKTOP_QUERY = '(min-width: 1024px) and (orientation: landscape)';
