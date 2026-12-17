// preferences.ts — the playback preferences that survive a reload.
//
// Ledger 204.2. Load/save only; the store decides when to persist, because it
// is the one that knows whether a change came from the user.

import { readJsonOrNull, readString, writeJson, writeString } from '@/utils/storage/storageJson';

const PREFS_KEY = 'playback-prefs';

export interface PersistedPrefs {
  volume: number;
  shuffle: boolean;
  repeat: 'none' | 'all' | 'one';
  playbackRate: number;
  spectrumEnabled: boolean;
}

const DEFAULT_PREFS: PersistedPrefs = {
  volume: 0.8,
  shuffle: false,
  repeat: 'none',
  playbackRate: 1.0,
  spectrumEnabled: false,
};

export function loadPrefs(): PersistedPrefs {
  const stored = readJsonOrNull<Partial<PersistedPrefs>>(PREFS_KEY);
  if (stored) return { ...DEFAULT_PREFS, ...stored };
  // Migrate legacy volume key
  const legacyVol = readString('volume');
  if (legacyVol) {
    const v = parseFloat(legacyVol);
    if (!isNaN(v)) return { ...DEFAULT_PREFS, volume: v };
  }
  return DEFAULT_PREFS;
}

export function savePrefs(p: PersistedPrefs): void {
  writeJson(PREFS_KEY, p);
  // Keep legacy key in sync for any remaining consumers
  writeString('volume', String(p.volume));
}
