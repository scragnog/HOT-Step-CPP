import { useEffect, useRef } from 'react';

/**
 * Run `callback` once after `ms`, while `enabled` holds.
 *
 * The counterpart to `useInterval`. Components wrote
 * `const id = setTimeout(...); return () => clearTimeout(id)` by hand, and the
 * ones that forgot the cleanup set state on a component that had unmounted.
 * The callback lives in a ref, so a fresh closure runs without re-arming the
 * timer on every render; only `ms`/`enabled` restart it.
 */
export function useTimeout(callback: () => void, ms: number, enabled = true): void {
  const callbackRef = useRef(callback);
  useEffect(() => {
    callbackRef.current = callback;
  });
  useEffect(() => {
    if (!enabled) return;
    const id = setTimeout(() => callbackRef.current(), ms);
    return () => clearTimeout(id);
  }, [ms, enabled]);
}
