import { useRef } from 'react';
import type { MouseEvent } from 'react';

/** A drag from inside a dialog can produce a click on its backdrop. */
export function useBackdropDismiss(onDismiss: () => void) {
  const pressedBackdrop = useRef(false);
  return {
    onMouseDown: (event: MouseEvent<HTMLDivElement>) => {
      pressedBackdrop.current = event.target === event.currentTarget;
    },
    onClick: (event: MouseEvent<HTMLDivElement>) => {
      event.stopPropagation();
      const dismiss = pressedBackdrop.current && event.target === event.currentTarget;
      pressedBackdrop.current = false;
      if (dismiss) onDismiss();
    },
  };
}
