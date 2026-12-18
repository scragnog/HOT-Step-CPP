// TooltipHost.tsx — one custom tooltip for every plain hint in the app.
//
// Plain hints are written as `data-tooltip="..."` on any element instead of the
// browser's native `title`, which looks like nothing else in the app and never
// appears on touch. This single host watches the document for the nearest
// `[data-tooltip]`, and draws the text in the same HoverCard surface and
// placement as ParamLabel's card.
//
// One host for the whole app gives every plain hint the same timing (shared
// with ParamLabel through ./timing), one open hint at a time (hoverCardState,
// so a ParamLabel card and a plain hint never stand together), and the same
// keyboard and pointer behaviour: 500 ms hover delay, no delay when moving from
// one hint to the next, immediate on keyboard focus, and closed by a press,
// Escape or a key.

import React, { useCallback, useEffect, useRef, useState } from 'react';
import { useGlobalEvent } from '@/hooks/useGlobalEvent';
import {
  claimOpenCard,
  hoverCardIsOpen,
  noteCardOpenState,
  releaseOpenCard,
} from '@/components/shared/status/hoverCardState';
import { HoverCard } from './HoverCard';
import { useHoverCardPosition } from './useHoverCardPosition';
import {
  cancelTimer,
  HIDE_GRACE,
  HOVER_CARD_SHOW_DELAY,
  scheduleTimer,
} from './timing';

const TIP_SELECTOR = '[data-tooltip]';

interface Tip {
  el: HTMLElement;
  text: string;
  byKey: boolean;
}

function tipText(el: HTMLElement): string {
  return (el.getAttribute('data-tooltip') ?? '').trim();
}

function tipFor(target: EventTarget | null): HTMLElement | null {
  if (!(target instanceof Element)) return null;
  const el = target.closest<HTMLElement>(TIP_SELECTOR);
  return el && tipText(el) ? el : null;
}

function focusVisible(el: HTMLElement): boolean {
  try {
    return el.matches(':focus-visible');
  } catch {
    return true;
  }
}

export const TooltipHost: React.FC = () => {
  const [tip, setTip] = useState<Tip | null>(null);
  const open = tip !== null;
  const anchorRef = useRef<HTMLElement | null>(null);
  const hoveredRef = useRef<HTMLElement | null>(null);
  const showTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const hideTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const pointerPos = useRef<[number, number]>([-1, -1]);
  const keyOrigin = useRef<[number, number] | null>(null);
  const { pos, measure } = useHoverCardPosition(anchorRef, open);

  const cancelShow = useCallback(() => cancelTimer(showTimer), []);
  const cancelHide = useCallback(() => cancelTimer(hideTimer), []);

  const closeSelf = useCallback(() => setTip(null), []);

  const hideNow = useCallback(() => {
    cancelShow();
    cancelHide();
    hoveredRef.current = null;
    keyOrigin.current = null;
    anchorRef.current = null;
    closeSelf();
    releaseOpenCard(closeSelf);
  }, [cancelShow, cancelHide, closeSelf]);

  const scheduleHide = useCallback(() => {
    cancelShow();
    scheduleTimer(
      hideTimer,
      () => {
        anchorRef.current = null;
        closeSelf();
        releaseOpenCard(closeSelf);
      },
      HIDE_GRACE,
    );
  }, [cancelShow, closeSelf]);

  const show = useCallback(
    (el: HTMLElement, byKey = false) => {
      const text = tipText(el);
      if (!text) return;
      cancelHide();
      cancelShow();
      claimOpenCard(closeSelf);
      anchorRef.current = el;
      measure();
      setTip({ el, text, byKey });
    },
    [cancelHide, cancelShow, closeSelf, measure],
  );

  useEffect(() => {
    if (!open) return;
    noteCardOpenState(true);
    return () => noteCardOpenState(false);
  }, [open]);

  useEffect(
    () => () => {
      cancelShow();
      cancelHide();
      releaseOpenCard(closeSelf);
    },
    [cancelShow, cancelHide, closeSelf],
  );

  useGlobalEvent(
    'pointerover',
    (e) => {
      if (e.pointerType === 'touch') return;
      const el = tipFor(e.target);
      if (el === hoveredRef.current) return;
      hoveredRef.current = el;
      cancelHide();
      cancelShow();
      if (!el) {
        if (open) scheduleHide();
        return;
      }
      if (hoverCardIsOpen()) {
        show(el);
        return;
      }
      scheduleTimer(
        showTimer,
        () => {
          if (hoveredRef.current === el && el.isConnected) show(el);
        },
        HOVER_CARD_SHOW_DELAY,
      );
    },
    { target: 'document', capture: true },
  );

  useGlobalEvent(
    'pointerout',
    (e) => {
      if (e.pointerType === 'touch') return;
      const anchor = hoveredRef.current;
      if (!anchor) return;
      const to = e.relatedTarget instanceof Node ? e.relatedTarget : null;
      if (to && anchor.contains(to)) return;
      hoveredRef.current = null;
      cancelShow();
      scheduleHide();
    },
    { target: 'document', capture: true },
  );

  useGlobalEvent(
    'pointermove',
    (e) => {
      pointerPos.current = [e.clientX, e.clientY];
      const origin = keyOrigin.current;
      if (
        tip?.byKey &&
        origin &&
        (origin[0] < 0 || Math.hypot(e.clientX - origin[0], e.clientY - origin[1]) > 8)
      ) {
        hideNow();
      }
    },
    { target: 'document' },
  );

  useGlobalEvent(
    'pointerdown',
    (e) => {
      if (e.pointerType === 'touch') return;
      if (tip || showTimer.current) hideNow();
    },
    { target: 'document', capture: true },
  );

  useGlobalEvent(
    'focusin',
    (e) => {
      const el = tipFor(e.target);
      if (!el) {
        if (tip?.byKey) hideNow();
        return;
      }
      if (!focusVisible(el)) return;
      cancelHide();
      cancelShow();
      hoveredRef.current = null;
      keyOrigin.current = pointerPos.current;
      show(el, true);
    },
    { target: 'document', capture: true },
  );

  useGlobalEvent(
    'focusout',
    (e) => {
      if (!tip) return;
      const target = e.target;
      if (target instanceof Node && (tip.el === target || tip.el.contains(target))) hideNow();
    },
    { target: 'document', capture: true },
  );

  useGlobalEvent(
    'keydown',
    (e) => {
      if (e.key === 'Escape') {
        hideNow();
        return;
      }
      if (tip?.byKey && !/^(Shift|Control|Alt|Meta)$/.test(e.key)) {
        hideNow();
        return;
      }
      if (
        /^(Arrow|Page|Home|End)/.test(e.key) ||
        ((e.key === 'Enter' || e.key === ' ') &&
          e.target instanceof Element &&
          e.target.closest('button'))
      ) {
        hideNow();
      }
    },
    { target: 'document', capture: true },
  );

  if (!tip || !pos) return null;
  return (
    <HoverCard pos={pos} compact>
      {tip.text}
    </HoverCard>
  );
};
