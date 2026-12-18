import { useEffect, useRef, type RefObject } from 'react';

/** A ref that always holds the latest value.
 *
 *  Subscriptions and timers need the current callback without re-arming, and
 *  the usual shortcut — `ref.current = value` in the render body — writes state
 *  during render, which the hooks lint rules forbid. This defers the write to
 *  the commit phase. */
export function useLatest<T>(value: T): RefObject<T> {
  const ref = useRef(value);
  useEffect(() => {
    ref.current = value;
  });
  return ref;
}
