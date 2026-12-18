import { useCallback } from 'react';
import { probeServerHealth } from '../services/shellTransport';
import { useAsyncEffect } from '@/hooks/useAsyncEffect';
// useServerHealthReload.ts — wait for the server to answer, then reload.
// The only component-owned interval left in the UI (a liveness probe that
// must not pollute the query cache).

/** Poll after either kind of disconnect, then reload once the server answers. */
export function useServerHealthReload(
  startDelayMs: number,
  onWaiting?: () => void,
  onReconnected?: () => void,
): void {
  useAsyncEffect(
    useCallback(
      async (signal) => {
        await new Promise<void>((resolve) => {
          let poll: number | undefined;
          let reload: number | undefined;
          const start = window.setTimeout(() => {
            if (signal.aborted) {
              resolve();
              return;
            }
            onWaiting?.();
            let checking = false;
            poll = window.setInterval(async () => {
              if (checking) return;
              checking = true;
              try {
                const res = await probeServerHealth();
                if (res.ok && !signal.aborted) {
                  window.clearInterval(poll);
                  onReconnected?.();
                  reload = window.setTimeout(() => window.location.reload(), 500);
                }
              } catch {
                /* The server is still offline. */
              } finally {
                checking = false;
              }
            }, 2000);
          }, startDelayMs);
          signal.addEventListener(
            'abort',
            () => {
              window.clearTimeout(start);
              window.clearInterval(poll);
              window.clearTimeout(reload);
              resolve();
            },
            { once: true },
          );
        });
      },
      [startDelayMs, onWaiting, onReconnected],
    ),
  );
}
