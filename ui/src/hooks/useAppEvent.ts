// useAppEvent.ts — subscribe to a typed app event while mounted.
//
// Panels used to write `window.addEventListener('song-renamed', ...)` and the
// matching `removeEventListener` by hand, each re-binding when a callback
// changed identity. `utils/appEvents.ts` already names the payloads; this is its
// React counterpart. The handler lives in a ref, so an inline closure does not
// tear the listener down on every paint.

import { useEffect, useRef } from 'react';
import { on, type AppEventMap } from '@/utils/appEvents';

export function useAppEvent<K extends keyof AppEventMap>(
  name: K,
  handler: (detail: AppEventMap[K]) => void,
): void {
  const handlerRef = useRef(handler);
  useEffect(() => {
    handlerRef.current = handler;
  });
  useEffect(() => on(name, (detail) => handlerRef.current(detail)), [name]);
}
