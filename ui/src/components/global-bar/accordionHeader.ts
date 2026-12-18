// accordionHeader.ts — the keyboard/click contract for an accordion header that
// holds controls of its own.
//
// The header is a div, not a button, so nothing nests inside a button; Enter and
// Space toggle only when the header itself has focus, not a control inside it.
// Five accordions in the generation panel share this, so it is one module rather
// than five copies of the same handler.

import type React from 'react';

export const accordionHeader = (open: boolean, toggle: () => void) => ({
  role: 'button' as const,
  tabIndex: 0,
  'aria-expanded': open,
  onClick: toggle,
  onKeyDown: (e: React.KeyboardEvent) => {
    if (e.target === e.currentTarget && (e.key === 'Enter' || e.key === ' ')) {
      e.preventDefault();
      toggle();
    }
  },
});
