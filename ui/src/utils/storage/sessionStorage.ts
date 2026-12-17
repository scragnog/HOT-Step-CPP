/**
 * sessionStorage.ts — session-scoped string settings with failure handled once.
 *
 * `storageJson.ts` owns the persistent localStorage keys. The short-lived
 * per-tab choices (filters, scroll positions, a banner dismissed for this
 * window) follow the same rules for sessionStorage: missing and blocked both
 * read as the fallback, and writes report whether they landed instead of
 * throwing.
 */

/** Read a plain string setting, keeping "absent" (null) distinct from "". */
export function readSessionStringOrNull(key: string): string | null {
  try {
    return sessionStorage.getItem(key);
  } catch {
    return null;
  }
}

/** Read a plain string setting. Missing and blocked both give `fallback`. */
export function readSessionString(key: string, fallback = ''): string {
  return readSessionStringOrNull(key) ?? fallback;
}

/** Store a plain string. False when session storage refused the write. */
export function writeSessionString(key: string, value: string): boolean {
  try {
    sessionStorage.setItem(key, value);
    return true;
  } catch {
    return false;
  }
}

/** Remove `key`. True when it is gone afterwards, including when absent. */
export function removeSessionKey(key: string): boolean {
  try {
    sessionStorage.removeItem(key);
    return true;
  } catch {
    return false;
  }
}
