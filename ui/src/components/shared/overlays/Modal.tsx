// Modal.tsx — the one dialog shell.
//
// Nineteen full-screen dialogs each hand-rolled their own portal, backdrop
// class, z-index, Escape handling and focus restore. The backdrop alone had ten
// combinations, so the top layer depended on whatever a component copied.
//
// This owns the chrome only. The behaviour is useFocusTrap, which already
// cycles Tab, consumes Escape and gives focus back to the opener — the same
// hook BottomSheet and the hotkey sheet use. Anchored, trigger-relative panels
// are a different problem; docs/dev/frontend-overlays.md is the decision record.

import React, { useRef, type ReactNode } from 'react';
import ReactDOM from 'react-dom';
import { useFocusTrap } from '@/hooks/useFocusTrap';
import { useBackdropDismiss } from '@/components/shared/overlays/useBackdropDismiss';
import { Z } from '@/constants/zLayers';

/** The panel's default box: the common dialog — one column, padded, scrolls
 *  inside a tall viewport. */
const DEFAULT_BOX = 'w-full max-w-lg max-h-[88vh] overflow-y-auto rounded-2xl p-5 space-y-4';

export interface ModalProps {
  /** Runs on Escape, on a backdrop click, or from the caller's own close button. */
  onClose: () => void;
  /** id of the heading that names the dialog, for aria-labelledby. */
  labelledBy?: string;
  /** Names the dialog when it has no heading element (e.g. an editor shell). */
  ariaLabel?: string;
  /** A press on the backdrop closes the dialog. Defaults to true. */
  closeOnBackdrop?: boolean;
  /** A command is in flight: Escape and the backdrop do nothing. */
  busy?: boolean;
  /** The panel's box, when the dialog is not the standard one. Replaces the
   *  default box; the theme chrome (background, border, shadow) always comes
   *  from the shell. */
  panelClassName?: string;
  children: ReactNode;
}

export const Modal: React.FC<ModalProps> = ({
  onClose,
  labelledBy,
  ariaLabel,
  closeOnBackdrop = true,
  busy = false,
  panelClassName = '',
  children,
}) => {
  const panelRef = useRef<HTMLElement>(null);
  useFocusTrap(panelRef, true, {
    onEscape: busy ? undefined : onClose,
    // A dialog over another layer must not also close the one beneath it.
    consumeEscape: true,
  });
  const backdropDismiss = useBackdropDismiss(() => {
    if (closeOnBackdrop && !busy) onClose();
  });

  return ReactDOM.createPortal(
    <div
      data-portal-layer
      className={`fixed inset-0 ${Z.modal} flex items-center justify-center bg-black/50 backdrop-blur-sm p-4`}
      {...backdropDismiss}
    >
      <section
        ref={panelRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby={labelledBy}
        aria-label={labelledBy ? undefined : ariaLabel}
        // Focusable itself, so the trap has somewhere to land when the panel
        // holds no control yet (a loading state).
        tabIndex={-1}
        className={`${panelClassName || DEFAULT_BOX} bg-white dark:bg-zinc-900 border border-zinc-200 dark:border-white/10 shadow-2xl outline-none`}
        onClick={(e) => e.stopPropagation()}
      >
        {children}
      </section>
    </div>,
    document.body,
  );
};
