import { logError } from '@/utils/log';
// AuthProvider.tsx — Auto-login on mount, provides user + token to all children.

import React, { useCallback, useEffect, useState } from 'react';
import { useAsyncEffect } from '@/hooks/useAsyncEffect';
import { authApi } from '@/services/api';
import { queryClient } from '@/queries/client';
import { getSessionEpoch, startAuthSession } from '@/queries/keys';
import { setAuthToken, setOnUnauthorized } from '@/services/axiosClient';
import type { User } from '@/types';
import { AuthContext } from './AuthContext';

export const AuthProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [user, setUser] = useState<User | null>(null);
  const [token, setToken] = useState<string | null>(null);
  const [sessionEpoch, setSessionEpoch] = useState(getSessionEpoch);
  const [isLoading, setIsLoading] = useState(true);

  // Re-runnable auto-login: runs once on mount, and again via the axios
  // interceptor's setOnUnauthorized callback when a request hits 401 (the
  // interceptor dedupes bursts to one re-login per cooldown).
  // /auth/auto mints a new token per call, and StrictMode runs the mount
  // effect twice, so a login whose effect was torn down must not apply its
  // token: doing so rotated the session epoch a second time, which cancelled
  // every auth-scoped read the first token had in flight (CancelledError in
  // the console, every query fetched twice on load).
  const login = useCallback(async (signal?: AbortSignal) => {
    try {
      const { user, token } = await authApi.autoLogin();
      if (signal?.aborted) return;
      // Before the token reaches any consumer, so no render pairs the new
      // token with the old session's keys. The transport reads the same
      // accessor (axiosClient.ts), updated here at the same site.
      setAuthToken(token);
      setSessionEpoch(startAuthSession(queryClient, token));
      setUser(user);
      setToken(token);
    } catch (err) {
      if (!signal?.aborted) logError('AuthProvider', 'Auto-login failed:', err);
    } finally {
      if (!signal?.aborted) setIsLoading(false);
    }
  }, []);

  useAsyncEffect(
    useCallback(
      async (signal) => {
        await login(signal);
      },
      [login],
    ),
  );

  useEffect(() => {
    setOnUnauthorized(() => {
      void login();
    });
    return () => {
      setOnUnauthorized(null);
    };
  }, [login]);

  const updateUsername = async (name: string) => {
    if (!token) return;
    const { user: updated } = await authApi.updateUsername(name);
    if (updated) setUser(updated);
  };

  return (
    <AuthContext.Provider
      value={{ user, token, sessionEpoch, isAuthenticated: !!token, isLoading, updateUsername }}
    >
      {children}
    </AuthContext.Provider>
  );
};
