// BottomSheet.tsx: a mobile bottom sheet (portal, backdrop, slide up,
// drag handle, swipe down to dismiss, focus trap, Esc closes).
//
// Tagged data-portal-layer so BarSection's outside-click handler ignores it.
//
// The sheet body only exists while it is open, so its drag offset and
// "dragging" flag start fresh on every open instead of being reset from an
// effect. The slide-up itself is a CSS animation (`.sheet-in`), which is also
// why this component needs no "shown" state to trigger a transition frame.

import React, { useRef, useState } from 'react';
import ReactDOM from 'react-dom';
import { useFocusTrap } from '@/hooks/useFocusTrap';
import { useLatest } from '@/hooks/useLatest';
import { Z } from '@/constants/zLayers';

const DISMISS_PX = 80;

interface BottomSheetProps {
  open: boolean;
  onClose: () => void;
  title?: React.ReactNode;
  ariaLabel?: string;
  children: React.ReactNode;
}

export const BottomSheet: React.FC<BottomSheetProps> = (props) => {
  if (!props.open) return null;
  return <Sheet {...props} />;
};

const Sheet: React.FC<BottomSheetProps> = ({ onClose, title, ariaLabel, children }) => {
  const sheetRef = useRef<HTMLDivElement>(null);
  const [dragY, setDragY] = useState(0);
  // Whether a drag is in progress. The style below needs it during render, so
  // it is state rather than a ref read.
  const [dragging, setDragging] = useState(false);
  const drag = useRef<{ y: number; id: number } | null>(null);
  const onCloseRef = useLatest(onClose);

  // Child dialogs and dropdowns portal outside the sheet. Let the higher
  // layer own keyboard focus and dismissal until it has closed.
  const childLayerOpen = () => {
    const sheet = sheetRef.current;
    if (!sheet) return false;
    const z = Number(getComputedStyle(sheet).zIndex);
    return Array.from(
      document.querySelectorAll<HTMLElement>('[data-portal-layer], [role="dialog"]'),
    ).some(
      (layer) =>
        !sheet.contains(layer) &&
        !layer.contains(sheet) &&
        Number(getComputedStyle(layer).zIndex) > z &&
        layer.getClientRects().length > 0,
    );
  };
  const childLayerOpenRef = useLatest(childLayerOpen);

  useFocusTrap(sheetRef, true, {
    onEscape: () => onCloseRef.current(),
    consumeEscape: true,
    shouldIgnore: () => childLayerOpenRef.current(),
  });

  const onHandleDown = (e: React.PointerEvent) => {
    drag.current = { y: e.clientY, id: e.pointerId };
    setDragging(true);
    (e.currentTarget as HTMLElement).setPointerCapture?.(e.pointerId);
  };
  const onHandleMove = (e: React.PointerEvent) => {
    if (!drag.current || drag.current.id !== e.pointerId) return;
    setDragY(Math.max(0, e.clientY - drag.current.y));
  };
  const onHandleUp = () => {
    if (!drag.current) return;
    drag.current = null;
    setDragging(false);
    if (dragY > DISMISS_PX) onClose();
    else setDragY(0);
  };

  return ReactDOM.createPortal(
    <>
      <div
        data-portal-layer
        className={`sheet-backdrop-in fixed inset-0 ${Z.sheetScrim} bg-black/50`}
        onClick={(e) => {
          e.stopPropagation();
          if (!childLayerOpen()) onClose();
        }}
      />
      <div
        data-portal-layer
        ref={sheetRef}
        role="dialog"
        aria-modal="true"
        aria-label={ariaLabel}
        tabIndex={-1}
        onClick={(e) => e.stopPropagation()}
        className={`sheet-in fixed inset-x-0 bottom-0 ${Z.overChrome} max-h-[85vh] flex flex-col rounded-t-2xl bg-white dark:bg-zinc-900 border-t border-zinc-300 dark:border-white/10 shadow-2xl outline-none`}
        style={{
          transform: `translateY(${dragY}px)`,
          transition: dragging ? 'none' : 'transform 200ms ease-out',
          paddingBottom: 'env(safe-area-inset-bottom)',
        }}
      >
        <div
          className="flex justify-center py-3 cursor-grab touch-none"
          onPointerDown={onHandleDown}
          onPointerMove={onHandleMove}
          onPointerUp={onHandleUp}
          onPointerCancel={onHandleUp}
        >
          <div className="w-10 h-1.5 rounded-full bg-zinc-400 dark:bg-zinc-600" />
        </div>
        {title && (
          <div className="px-4 pb-2 text-sm font-semibold text-zinc-800 dark:text-zinc-200 truncate">
            {title}
          </div>
        )}
        <div className="overflow-y-auto pb-2">{children}</div>
      </div>
    </>,
    document.body,
  );
};

