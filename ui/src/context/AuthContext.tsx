// AuthContext.tsx — Minimal auth context for single-user local app
//
// Auto-logs in on mount, provides user + token to all children.

import React, { createContext, useContext, useEffect, useState } from 'react';
import { authApi } from '@/services/api';
import { queryClient } from '@/queries/client';
import { getSessionEpoch, startAuthSession } from '@/queries/keys';
import { getAuthToken, resetUnauthorizedCooldown, setAuthToken, setOnUnauthorized } from '@/services/axiosClient';
import type { User } from '@/types';
import { RemoteLogin } from '@/components/settings/RemoteLogin';
import { useTranslation } from 'react-i18next';

interface AuthContextValue {
  user: User | null;
  token: string | null;
  /** Opaque counter that changes with the token. Auth-scoped query keys carry
   *  it (queries/keys.ts); reading it here re-renders consumers on change. */
  sessionEpoch: number;
  isAuthenticated: boolean;
  isLoading: boolean;
  updateUsername: (name: string) => Promise<void>;
}

const AuthContext = createContext<AuthContextValue>({
  user: null,
  token: null,
  sessionEpoch: 0,
  isAuthenticated: false,
  isLoading: true,
  updateUsername: async () => {},
});

export const useAuth = () => useContext(AuthContext);

export const AuthProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const { t } = useTranslation();
  const [user, setUser] = useState<User | null>(null);
  const [token, setToken] = useState<string | null>(null);
  const [sessionEpoch, setSessionEpoch] = useState(getSessionEpoch);
  const [isLoading, setIsLoading] = useState(true);
  const [remoteState, setRemoteState] = useState<'checking' | 'login' | 'ready'>('checking');
  const [started, setStarted] = useState(false);

  useEffect(() => {
    // Re-runnable auto-login: runs once on mount, and again via the axios
    // interceptor's setOnUnauthorized callback when a request hits 401 (the
    // interceptor dedupes bursts to one re-login per cooldown).
    // /auth/auto mints a new token per call, and StrictMode runs this effect
    // twice, so a login whose effect was torn down must not apply its token:
    // doing so rotated the session epoch a second time, which cancelled every
    // auth-scoped read the first token had in flight (CancelledError in the
    // console, every query fetched twice on load).
    let active = true;
    const login = () => authApi.autoLogin()
      .then(({ user, token }) => {
        if (!active) return;
        // Before the token reaches any consumer, so no render pairs the new
        // token with the old session's keys. The transport reads the same
        // accessor (axiosClient.ts), updated here at the same site.
        const relogin = getAuthToken() !== null;
        setAuthToken(token);
        setSessionEpoch(startAuthSession(queryClient, token));
        setUser(user);
        setToken(token);
        // A re-login after a server restart: reads that already failed with a
        // 401 and are not keyed by the session epoch must refetch too.
        if (relogin) void queryClient.invalidateQueries();
      })
      .catch(err => { console.error('[Auth] Auto-login failed:', err); resetUnauthorizedCooldown(); })
      .finally(() => { if (active) setIsLoading(false); });

    let retryTimer: ReturnType<typeof setTimeout> | undefined;
    let checkingSession = false;
    let recheckRequested = false;
    const checkSession = async () => {
      if (checkingSession) { recheckRequested = true; return; }
      clearTimeout(retryTimer);
      retryTimer = undefined;
      checkingSession = true;
      try {
        const response = await fetch('/api/remote-access/session');
        if (!response.ok) throw new Error('Session check failed');
        const session = await response.json() as { loginNeeded: boolean };
        if (!active) return;
        if (session.loginNeeded) { setRemoteState('login'); setIsLoading(false); }
        else { setStarted(true); setRemoteState('ready'); login(); }
      } catch (err) {
        if (active) {
          console.error('[Auth] Session check failed:', err);
          retryTimer = setTimeout(() => { void checkSession(); }, 2000);
        }
      } finally {
        checkingSession = false;
        if (active && recheckRequested) { recheckRequested = false; void checkSession(); }
      }
    };
    const originalFetch = globalThis.fetch;
    const observedFetch: typeof fetch = async (...args) => {
      const response = await originalFetch(...args);
      if (response.status === 401) {
        const url = new URL(response.url || String(args[0]), window.location.href);
        if (url.origin === window.location.origin) {
          void response.clone().json().then((body: { code?: string }) => {
            if (active && body.code === 'login_required') setRemoteState('login');
          }).catch(() => {});
        }
      }
      return response;
    };
    globalThis.fetch = observedFetch;
    const xhrPrototype = typeof XMLHttpRequest === 'undefined' ? null : XMLHttpRequest.prototype;
    const originalSend = xhrPrototype?.send;
    const observedSend: typeof XMLHttpRequest.prototype.send = function (this: XMLHttpRequest, body) {
      this.addEventListener('loadend', () => {
        if (!active || this.status !== 401) return;
        try {
          if (new URL(this.responseURL, window.location.href).origin === window.location.origin &&
              JSON.parse(this.responseText).code === 'login_required') setRemoteState('login');
        } catch { /* Non-JSON and cross-origin responses are not remote-login signals. */ }
      }, { once: true });
      return originalSend!.call(this, body);
    };
    if (xhrPrototype) xhrPrototype.send = observedSend;
    void checkSession();
    setOnUnauthorized(() => { void checkSession(); });
    const onLoggedIn = () => { resetUnauthorizedCooldown(); void checkSession(); };
    window.addEventListener('remote-login-complete', onLoggedIn);
    return () => { active = false; clearTimeout(retryTimer); setOnUnauthorized(null); window.removeEventListener('remote-login-complete', onLoggedIn); if (globalThis.fetch === observedFetch) globalThis.fetch = originalFetch; if (xhrPrototype && originalSend && xhrPrototype.send === observedSend) xhrPrototype.send = originalSend; };
  }, []);

  const updateUsername = async (name: string) => {
    if (!token) return;
    const { user: updated } = await authApi.updateUsername(name);
    if (updated) setUser(updated);
  };

  return (
    <AuthContext.Provider value={{ user, token, sessionEpoch, isAuthenticated: !!token, isLoading, updateUsername }}>
      {started && <div style={{ display: remoteState === 'ready' ? 'contents' : 'none' }}>{children}</div>}
      {remoteState === 'login' && <RemoteLogin onComplete={() => window.dispatchEvent(new Event('remote-login-complete'))} />}
      {remoteState === 'checking' && <div role="alert">{t('remote.checking', 'Checking connection to HOT-Step…')} <button onClick={() => window.location.reload()}>{t('remote.retry', 'Retry')}</button></div>}
    </AuthContext.Provider>
  );
};
