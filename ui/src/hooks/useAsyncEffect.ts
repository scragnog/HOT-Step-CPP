// useAsyncEffect.ts — async work in an effect, with one cancellation rule.
//
// Every async effect in the tree used to hand-roll the same three lines: a
// `cancelled` flag, an AbortController, and a try/catch that must ignore the
// abort. The flags drifted (some cleaned up, some did not), and an aborted
// request that rejected could overwrite newer state.
//
// This owns that. The callback receives the signal; aborting it is not an
// error, and any other rejection goes to `onError` — or, when the caller does
// not pass one, to the error log rather than an unhandled rejection.
//
// Pass a `useCallback`-wrapped effect so the dependency list is the callback's
// own; the hook itself depends on exactly `[effect, onError]`.

import { useEffect } from 'react';
import { logError } from '@/utils/log';

export function useAsyncEffect(
  effect: (signal: AbortSignal) => Promise<void>,
  onError?: (error: unknown) => void,
): void {
  useEffect(() => {
    const controller = new AbortController();
    void (async () => {
      try {
        await effect(controller.signal);
      } catch (error) {
        if (controller.signal.aborted) return;
        if (onError) onError(error);
        else logError('useAsyncEffect', 'async effect failed:', error);
      }
    })();
    return () => controller.abort();
  }, [effect, onError]);
}
