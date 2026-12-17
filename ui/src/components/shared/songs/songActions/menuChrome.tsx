// songActions/menuChrome.tsx — the shell a song menu is drawn in.
//
// Split out of SongActionsMenu when that file grew to own action logic, shape
// adapters, the lyric-editor handoff and the menu markup at once. Nothing here
// knows what a song is: it draws a portalled panel, rows with an icon and a
// label, and dividers. That is what makes it reusable by any other "3-dot" menu
// in the app, and it is the only place the portal/z-index/dismiss contract is
// written down.
//
// The dropdown portals to document.body to escape overflow clipping, and tags
// itself data-portal-layer so a click inside it does not read as a click
// outside to BarSection's dismiss handler (#129/#126).
//
// On phones the same rows render into a BottomSheet instead: a 420px dropdown
// pinned to a thumb is not a menu, and the sheet already handles focus return
// and backdrop dismissal.

import React, { useLayoutEffect, useState } from 'react';
import ReactDOM from 'react-dom';
import { BottomSheet } from '@/components/shared/overlays/BottomSheet';
import { Z } from '@/constants/zLayers';

const MENU_WIDTH = 220;
const MENU_MAX_HEIGHT = 420;

export interface PortalMenuProps {
  anchorRef: React.RefObject<HTMLElement | null>;
  onClose: () => void;
  children: React.ReactNode;
}

export const PortalMenu: React.FC<
  PortalMenuProps & { sheet?: boolean; title?: React.ReactNode }
> = ({ anchorRef, onClose, children, sheet, title }) => {
  if (sheet) {
    return (
      <BottomSheet open onClose={onClose} title={title} ariaLabel="Song actions">
        {children}
      </BottomSheet>
    );
  }
  return (
    <DropdownMenu anchorRef={anchorRef} onClose={onClose}>
      {children}
    </DropdownMenu>
  );
};

const DropdownMenu: React.FC<PortalMenuProps> = ({ anchorRef, onClose, children }) => {
  const [pos, setPos] = useState({ top: 0, left: 0, flipped: false });
  const panelRef = React.useRef<HTMLDivElement>(null);

  // Keyboard contract for the panel. The menu opens from a pointer or
  // from Enter/Space on the trigger, so the first row takes focus and the arrow
  // keys walk the enabled rows. Disabled rows are skipped rather than focused:
  // a menu that stops on a dead row reads as a stuck menu. The bottom-sheet
  // branch is left alone — BottomSheet already traps focus and owns dismissal.
  const enabledItems = () =>
    [...(panelRef.current?.querySelectorAll<HTMLButtonElement>('button:not([disabled])') ?? [])];

  React.useLayoutEffect(() => {
    enabledItems()[0]?.focus();
  }, []);

  /** Close, then put focus back on the trigger. The panel unmounts under the
   *  focused row, so without this focus falls to <body> and the next Tab starts
   *  at the top of the page instead of where the keyboard user was. */
  const closeAndRestore = () => {
    onClose();
    anchorRef.current?.focus();
  };

  const onKeyDown = (e: React.KeyboardEvent) => {
    const list = enabledItems();
    if (e.key === 'Escape') {
      // Own it here so the global hotkey ladder does not also act on it.
      e.stopPropagation();
      e.preventDefault();
      closeAndRestore();
      return;
    }
    if (list.length === 0) return;
    const at = list.indexOf(document.activeElement as HTMLButtonElement);
    const move = (to: number) => {
      e.preventDefault();
      list[(to + list.length) % list.length]?.focus();
    };
    switch (e.key) {
      case 'ArrowDown':
        move(at + 1);
        break;
      case 'ArrowUp':
        move(at < 0 ? list.length - 1 : at - 1);
        break;
      case 'Home':
        move(0);
        break;
      case 'End':
        move(list.length - 1);
        break;
      case 'Tab':
        // Focus leaving the menu means the menu is finished; hand it back to the
        // trigger so the tab order continues from there.
        closeAndRestore();
        break;
      default:
        break;
    }
  };

  useLayoutEffect(() => {
    if (!anchorRef.current) return;
    const rect = anchorRef.current.getBoundingClientRect();
    const spaceBelow = window.innerHeight - rect.bottom;
    const flipped = spaceBelow < MENU_MAX_HEIGHT && rect.top > spaceBelow;
    setPos({
      top: flipped ? rect.top : rect.bottom + 4,
      // Right-align to the button, then keep the whole menu on screen.
      left: Math.min(
        Math.max(8, rect.right - MENU_WIDTH),
        Math.max(8, window.innerWidth - MENU_WIDTH - 8),
      ),
      flipped,
    });
  }, [anchorRef]);

  return ReactDOM.createPortal(
    <>
      <div data-portal-layer className={`fixed inset-0 ${Z.menuScrim}`} onClick={onClose} />
      <div
        data-portal-layer
        ref={panelRef}
        role="menu"
        aria-orientation="vertical"
        tabIndex={-1}
        onKeyDown={onKeyDown}
        className={`fixed ${Z.menu} bg-white dark:bg-zinc-900 border border-zinc-300 dark:border-white/10 rounded-xl shadow-xl py-1 overflow-y-auto`}
        style={{
          top: pos.flipped ? undefined : pos.top,
          bottom: pos.flipped ? window.innerHeight - pos.top + 4 : undefined,
          left: pos.left,
          width: MENU_WIDTH,
          maxHeight: MENU_MAX_HEIGHT,
        }}
      >
        {children}
      </div>
    </>,
    document.body,
  );
};

const ITEM_BASE =
  'w-full flex items-center gap-2 px-3 py-2 max-[1023px]:py-3 text-sm text-left transition-colors';

export interface ItemProps {
  icon: React.ReactNode;
  label: React.ReactNode;
  onClick: () => void;
  /** Tailwind colour classes for the enabled state. */
  tone?: string;
  disabled?: boolean;
  /** Shown on hover — the place to explain a disabled item. */
  title?: string;
}

export const Item: React.FC<ItemProps> = ({ icon, label, onClick, tone, disabled, title }) => (
  <button
    type="button"
    role="menuitem"
    data-tooltip={title}
    disabled={disabled}
    onClick={(e) => {
      e.stopPropagation();
      if (!disabled) onClick();
    }}
    className={`${ITEM_BASE} ${
      disabled
        ? 'text-zinc-400 dark:text-zinc-600 cursor-not-allowed'
        : tone || 'text-zinc-700 dark:text-zinc-300 hover:bg-white/5 hover:text-white'
    }`}
  >
    <span className="flex-shrink-0">{icon}</span>
    <span className="truncate">{label}</span>
  </button>
);

/** A row laid out like an `Item` for content that is not a button — the inline
 *  rename box, a note, a two-line entry. */
export const MenuRow: React.FC<{ className?: string; children: React.ReactNode }> = ({
  className = '',
  children,
}) => <div className={`${ITEM_BASE} ${className}`}>{children}</div>;

export const Divider: React.FC = () => (
  <div role="separator" className="border-t border-zinc-200 dark:border-white/5 my-1" />
);
