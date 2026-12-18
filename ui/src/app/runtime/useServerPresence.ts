// useServerPresence.ts — is the server reachable, and is it restarting?
//
// Split out of `useAppRuntime` (item 103). The presence beacon and the restart
// overlay are one lifecycle: both are driven by events from outside React (the
// shared log stream and Settings' "Restart now" button) and neither depends on
// the queue, the song cache or settings.
//
// Presence beacon: the launcher asks /api/health whether any tab is already
// open before opening a new one. The server counts each tab's /api/logs stream,
// the one the Terminal reads, so a tab holds a single connection (Chrome allows
// six per host across all tabs). SSE reconnects at the network layer, so a
// background tab (whose timers Chrome throttles) still re-registers within
// seconds of the server coming back; the shared stream reopens itself after a
// non-200 (Vite proxy error while the server is down).

import { useEffect, useState } from 'react';
import { probeServerHealth } from '../../services/shellTransport';
import { subscribeEventSource } from '../../services/sharedEventSource';
import { useAppEvent } from '@/hooks/useAppEvent';

export function useServerPresence() {
  const [isRestarting, setIsRestarting] = useState(false);
  const [isOffline, setIsOffline] = useState(false);

  useEffect(() => {
    let checking = false;
    let disposed = false;
    const confirmOffline = async () => {
      if (checking) return;
      checking = true;
      try {
        const res = await probeServerHealth();
        if (!res.ok && !disposed) setIsOffline(true);
      } catch {
        if (!disposed) setIsOffline(true);
      } finally {
        checking = false;
      }
    };
    const unsubscribe = subscribeEventSource(
      '/api/logs',
      { error: () => void confirmOffline() },
      { reconnect: true },
    );
    return () => {
      disposed = true;
      unsubscribe();
    };
  }, []);

  // Settings' own "Restart now" button posts to /api/shutdown/restart from deep
  // inside the panel and cannot reach this state directly, so it announces the
  // restart instead. Without this the page sat there against a dead server and
  // never reloaded when it came back (issue #153).
  useAppEvent('hotstep:restarting', () => setIsRestarting(true));
  // A refused restart (the server is still up) drops the overlay again.
  useAppEvent('hotstep:restart-cancelled', () => setIsRestarting(false));

  return { isOffline, isRestarting, setIsRestarting };
}
