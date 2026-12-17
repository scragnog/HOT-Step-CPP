// AnchoredPopover.tsx — a panel positioned against the element that opened it.
//
// The second of the two overlay primitives (docs/dev/frontend-overlays.md): a
// dialog owns the screen and traps focus; this follows its trigger, closes on
// Escape and on an outside press, and never takes focus. The chrome is the
// shell's; the caller supplies the panel's own classes.

import React, { useCallback, useRef, useState } from 'react';
import ReactDOM from 'react-dom';
import { useClickOutside } from '@/hooks/useClickOutside';
import { useEscapeKey } from '@/hooks/useEscapeKey';
import { useGlobalEvent } from '@/hooks/useGlobalEvent';
import { Z } from '@/constants/zLayers';
import { cappedPanelHeight, placePopover, type PopoverSide } from './popoverPlacement';

/** The gap kept between the panel and the viewport edge, on every axis. */
const VIEWPORT_MARGIN = 8;

/** The shell's surface: background, border, radius, shadow. A caller with its
 *  own surface family (the kit) replaces it whole rather than trying to
 *  override single utilities, which the cascade would not honour. */
const SURFACE =
  'rounded-lg bg-white dark:bg-zinc-900 border border-zinc-200 dark:border-white/10 shadow-xl';

export interface AnchoredPopoverProps {
  /** The element the panel follows. A press inside it does not close the panel. */
  anchorRef: React.RefObject<HTMLElement | null>;
  open: boolean;
  onClose: () => void;
  /** Preferred side; flips when the panel does not fit there. */
  side?: PopoverSide;
  /** Gap between the trigger and the panel. */
  offset?: number;
  /** Cap the panel's height to the room on its side of the trigger, so long
   *  content scrolls inside the panel instead of running off the screen. */
  capHeight?: boolean;
  /** A ceiling on the capped height, in px. A select list wants a short panel
   *  even in a tall window; the room still wins when it is smaller. */
  maxHeight?: number;
  /** The panel is at least this wide and at least as wide as the trigger; when
   *  it is wider than the trigger it grows to the left, keeping its right edge
   *  on the trigger's. */
  panelWidth?: number;
  /** Carry the trigger's nearest `data-tint` onto the panel. A portal lives on
   *  <body>, outside the tint scope, so the kit's tint has to travel with it. */
  inheritTint?: boolean;
  /** The panel's surface classes, replacing the shell's default for a caller
   *  with its own surface family. Everything else in `className` is layout. */
  surfaceClassName?: string;
  /** Consume Escape in the capture phase: a panel laid over a dialog closes by
   *  itself and leaves the dialog open. */
  escapeCapture?: boolean;
  /** A hover-opened panel keeps itself open while the pointer is inside it. */
  onPanelMouseEnter?: () => void;
  onPanelMouseLeave?: () => void;
  /** The panel's own classes. The surface, border, shadow and layer are the shell's. */
  className?: string;
  children: React.ReactNode;
}

export const AnchoredPopover: React.FC<AnchoredPopoverProps> = ({
  anchorRef,
  open,
  onClose,
  side = 'bottom',
  offset = 4,
  capHeight = false,
  maxHeight,
  panelWidth,
  inheritTint = false,
  surfaceClassName = SURFACE,
  escapeCapture = false,
  onPanelMouseEnter,
  onPanelMouseLeave,
  className = '',
  children,
}) => {
  const panelRef = useRef<HTMLDivElement | null>(null);
  const [pos, setPos] = useState<{ left: number; top: number } | null>(null);

  const place = useCallback(() => {
    const anchorEl = anchorRef.current;
    const panel = panelRef.current;
    if (!anchorEl || !panel) return;
    const anchor = anchorEl.getBoundingClientRect();
    const viewport = { width: window.innerWidth, height: window.innerHeight };
    // The width and the cap are written to the node rather than held in state:
    // both have to be in effect before the height is read below, or the flip
    // would be decided by a panel that overflows the side it is about to be
    // placed on.
    // The width is kept fractional: rounding it to `offsetWidth` before
    // deciding the alignment moved a 222.5 px trigger's panel half a pixel.
    const width = panelWidth === undefined ? undefined : Math.max(panelWidth, anchor.width);
    if (width !== undefined) panel.style.width = `${width}px`;
    if (inheritTint) {
      const tint = anchorEl.closest('[data-tint]')?.getAttribute('data-tint');
      if (tint) panel.dataset.tint = tint;
      else delete panel.dataset.tint;
    }
    if (capHeight || maxHeight !== undefined) {
      const room = cappedPanelHeight(anchor, viewport, {
        side,
        offset,
        margin: VIEWPORT_MARGIN,
      });
      panel.style.maxHeight = `${Math.min(room, maxHeight ?? room)}px`;
    }
    setPos(
      placePopover(anchor, { width: panel.offsetWidth, height: panel.offsetHeight }, viewport, {
        side,
        offset,
        margin: VIEWPORT_MARGIN,
        align: width !== undefined && width > anchor.width ? 'end' : 'start',
      }),
    );
  }, [anchorRef, side, offset, capHeight, maxHeight, panelWidth, inheritTint]);

  // Measured from the ref callback, in the commit that mounts the panel, so its
  // own height decides the side before the first paint. A reopen remounts the
  // panel and measures again.
  const measureRef = useCallback(
    (node: HTMLDivElement | null) => {
      panelRef.current = node;
      if (node) place();
    },
    [place],
  );

  // The trigger moves with the page: a scroll anywhere (capture, so a scroll
  // container counts) or a resize re-measures instead of leaving the panel behind.
  useGlobalEvent('scroll', () => place(), { enabled: open, capture: true });
  useGlobalEvent('resize', () => place(), { enabled: open });

  useEscapeKey(
    (e) => {
      if (escapeCapture) e.stopPropagation();
      onClose();
    },
    open,
    escapeCapture,
  );
  useClickOutside([panelRef, anchorRef], onClose, open);

  if (!open) return null;

  return ReactDOM.createPortal(
    <div
      ref={measureRef}
      data-portal-layer
      onMouseEnter={onPanelMouseEnter}
      onMouseLeave={onPanelMouseLeave}
      className={`fixed ${Z.menu} ${surfaceClassName} ${className}`}
      style={{
        left: pos?.left ?? 0,
        top: pos?.top ?? 0,
        // Hidden for the one frame before the first measurement, so the panel
        // never flashes at the top-left corner.
        visibility: pos ? 'visible' : 'hidden',
      }}
    >
      {children}
    </div>,
    document.body,
  );
};
