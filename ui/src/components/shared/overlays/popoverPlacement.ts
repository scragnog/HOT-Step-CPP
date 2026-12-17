// popoverPlacement.ts — where an anchored panel goes.
//
// Pure, so the flip and the clamp are testable without a DOM, and separate
// from the component so that file exports only the component (fast refresh).

export interface AnchorRect {
  left: number;
  top: number;
  width: number;
  height: number;
}
export interface PanelSize {
  width: number;
  height: number;
}
export interface ViewportSize {
  width: number;
  height: number;
}
export type PopoverSide = 'bottom' | 'top' | 'right' | 'left';

/** Below the trigger when the panel fits there, above when it does not, and
 *  clamped into the viewport on both axes. A `right`/`left` panel is anchored
 *  beside the trigger instead — the collapsed sidebar's backend picker opens
 *  that way, because below it there is a column of buttons, not room. */
export function placePopover(
  anchor: AnchorRect,
  panel: PanelSize,
  viewport: ViewportSize,
  {
    side = 'bottom',
    offset = 4,
    margin = 8,
    align = 'start',
  }: { side?: PopoverSide; offset?: number; margin?: number; align?: 'start' | 'end' } = {},
): { left: number; top: number; side: PopoverSide } {
  const maxLeft = Math.max(margin, viewport.width - panel.width - margin);
  const maxTop = Math.max(margin, viewport.height - panel.height - margin);
  // A panel wider than its trigger grows to the left, so its right edge (and the
  // chevron's side of the trigger) stays where the eye expects it.
  const anchorLeft = align === 'end' ? anchor.left + anchor.width - panel.width : anchor.left;

  if (side === 'right' || side === 'left') {
    const toRight = anchor.left + anchor.width + offset;
    const toLeft = anchor.left - offset - panel.width;
    const fitsRight = toRight + panel.width <= viewport.width - margin;
    const fitsLeft = toLeft >= margin;
    const chosen: PopoverSide =
      side === 'right'
        ? fitsRight || !fitsLeft
          ? 'right'
          : 'left'
        : fitsLeft || !fitsRight
          ? 'left'
          : 'right';
    return {
      left: Math.min(Math.max(margin, chosen === 'right' ? toRight : toLeft), maxLeft),
      top: Math.min(Math.max(margin, anchor.top), maxTop),
      side: chosen,
    };
  }

  const below = anchor.top + anchor.height + offset;
  const above = anchor.top - offset - panel.height;
  const fitsBelow = below + panel.height <= viewport.height - margin;
  const fitsAbove = above >= margin;
  const chosen: PopoverSide =
    side === 'bottom'
      ? fitsBelow || !fitsAbove
        ? 'bottom'
        : 'top'
      : fitsAbove || !fitsBelow
        ? 'top'
        : 'bottom';
  const top = chosen === 'bottom' ? below : above;
  return {
    left: Math.min(Math.max(margin, anchorLeft), maxLeft),
    top: Math.min(Math.max(margin, top), maxTop),
    side: chosen,
  };
}

/** Nothing is capped below this: a panel shorter than a few rows scrolls into
 *  an unreadable slit, and the trigger is about to leave the viewport anyway. */
export const MIN_CAPPED_HEIGHT = 120;

/** The height a capped panel may take: the room on whichever vertical side of
 *  the trigger is larger, so the flip in `placePopover` always has a side that
 *  fits. A `right`/`left` panel is not limited by the trigger at all, only by
 *  the viewport. */
export function cappedPanelHeight(
  anchor: AnchorRect,
  viewport: ViewportSize,
  {
    side = 'bottom',
    offset = 4,
    margin = 8,
  }: { side?: PopoverSide; offset?: number; margin?: number } = {},
): number {
  if (side === 'right' || side === 'left') {
    return Math.max(MIN_CAPPED_HEIGHT, viewport.height - margin * 2);
  }
  const above = anchor.top - offset - margin;
  const below = viewport.height - anchor.top - anchor.height - offset - margin;
  return Math.max(MIN_CAPPED_HEIGHT, above, below);
}
