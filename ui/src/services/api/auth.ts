// auth.ts — session endpoints (the token itself lives in axiosClient).
import type { AuthState } from '@/types';
import type { ReadOptions } from '../httpClient';
import { get, patch } from './client';

// ── Auth ────────────────────────────────────────────────────
export const authApi = {
  autoLogin: (opts?: ReadOptions) => get<AuthState>('/auth/auto', opts),
  getMe: (opts?: ReadOptions) => get<{ user: AuthState['user'] }>('/auth/me', opts),
  updateUsername: (username: string) => patch<AuthState>('/auth/username', { username }),
};

// ── Song Normalizer ─────────────────────────────────────────
