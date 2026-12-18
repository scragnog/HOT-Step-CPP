// Drawer.tsx — the one side sheet.
//
// Specified by docs/dev/frontend-overlays.md. A side sheet is a
// different shape from a dialog: full height, anchored to one edge, and it
// usually holds a scrolling column of controls rather than a question. The
// mobile parameter sheet hand-rolled the portal, the backdrop, the z-index,
// the Escape handler and the focus restore; this owns that chrome once.
//
// Mount-only, like `Modal`: the caller renders it conditionally, so there is no
// open/close state to keep in sync (`{open && <Drawer …>}`).
//
// Behaviour comes from `useSheetFocus` — focus into the panel, Escape closes,
// focus returns to the opener. The entrance animation is the existing
// `.drawer-slide-in-*` CSS, which is why the panel needs no "shown" state to
// trigger a transition frame.
//
// Bottom sheets are `BottomSheet` (slide up, drag to dismiss); centred dialogs
// are `Modal`; an anchored popover is neither and belongs to the menu row.

import React, { useRef, type ReactNode } from 'react';
import ReactDOM from 'react-dom';
import { useSheetFocus } from '@/hooks/useSheetFocus';
import { Z } from '@/constants/zLayers';

export interface DrawerProps {
  /** Runs on Escape and on a backdrop click. */
  onClose: () => void;
  /** id of the heading that names the sheet, for aria-labelledby. */
  labelledBy?: string;
  /** Used instead of `labelledBy` when the sheet has no heading of its own. */
  ariaLabel?: string;
  /** Which edge the panel hangs from. Default `right`. */
  side?: 'right' | 'left';
  /** The panel's box, when the sheet is not the standard one. The chrome
   *  (height, background, border, shadow) always comes from the shell. */
  panelClassName?: string;
  /** A command is in flight: Escape and the backdrop do nothing. */
  busy?: boolean;
  children: ReactNode;
}

/** Full height, full width on phones, capped at 420px on anything wider —
 *  the width the parameter sheet had before it adopted this shell. */
const DEFAULT_PANEL = 'w-full max-w-[420px] h-full flex flex-col';

export const Drawer: React.FC<DrawerProps> = ({
  onClose,
  labelledBy,
  ariaLabel,
  side = 'right',
  panelClassName = '',
  busy = false,
  children,
}) => {
  const panelRef = useRef<HTMLDivElement>(null);
  useSheetFocus(true, panelRef, () => {
    if (!busy) onClose();
  });

  return ReactDOM.createPortal(
    <div
      className={`fixed inset-0 ${Z.drawer} flex`}
      role="dialog"
      aria-modal="true"
      aria-labelledby={labelledBy}
      aria-label={ariaLabel}
    >
      <div
        data-portal-layer
        className="drawer-backdrop-in absolute inset-0 bg-black/50"
        onClick={(e) => {
          e.stopPropagation();
          if (!busy) onClose();
        }}
      />
      <div
        data-portal-layer
        ref={panelRef}
        tabIndex={-1}
        onClick={(e) => e.stopPropagation()}
        className={`outline-none relative ${
          side === 'right' ? 'ml-auto drawer-slide-in-right' : 'mr-auto drawer-slide-in-left'
        } ${DEFAULT_PANEL} bg-white dark:bg-zinc-900 shadow-2xl shadow-black/40 ${panelClassName}`}
      >
        {children}
      </div>
    </div>,
    document.body,
  );
};

