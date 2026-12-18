// AuthContext.ts — Minimal auth context for single-user local app
//
// Holds the context and the hook; AuthProvider.tsx owns the login lifecycle.

import { createContext, useContext } from 'react';
import type { User } from '@/types';

export interface AuthContextValue {
  user: User | null;
  token: string | null;
  /** Opaque counter that changes with the token. Auth-scoped query keys carry
   *  it (queries/keys.ts); reading it here re-renders consumers on change. */
  sessionEpoch: number;
  isAuthenticated: boolean;
  isLoading: boolean;
  updateUsername: (name: string) => Promise<void>;
}

export const AuthContext = createContext<AuthContextValue>({
  user: null,
  token: null,
  sessionEpoch: 0,
  isAuthenticated: false,
  isLoading: true,
  updateUsername: async () => {},
});

export const useAuth = () => useContext(AuthContext);
