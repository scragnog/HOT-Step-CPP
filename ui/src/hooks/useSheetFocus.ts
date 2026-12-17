// useSheetFocus.ts — the focus and Escape contract every sheet and drawer owes.
//
// While a sheet is open: focus its panel, close on Escape, and put focus back
// on whatever opened it when it goes away. The mobile parameter sheet and the
// sidebar drawer each hand-rolled this sequence; the restore step is the easy
// one to get wrong (the opener may have unmounted, or be a plain div), so it
// lives here once.

import { useEffect, type RefObject } from 'react';
import { useEscapeKey } from './useEscapeKey';

/** `open` when the sheet is showing; `onClose` runs on Escape. */
export function useSheetFocus(
  open: boolean,
  panelRef: RefObject<HTMLElement | null>,
  onClose: () => void,
): void {
  useEscapeKey(onClose, open);

  useEffect(() => {
    if (!open) return;
    const opener = document.activeElement as HTMLElement | null;
    panelRef.current?.focus();
    return () => {
      // The opener can be gone by now (a view change behind the sheet).
      if (opener && document.contains(opener)) opener.focus();
    };
  }, [open, panelRef]);
}
