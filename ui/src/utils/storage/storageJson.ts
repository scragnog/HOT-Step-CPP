/**
 * storageJson.ts — reading and writing JSON in localStorage, with the failure
 * modes answered once.
 *
 * Every caller used to wrap `JSON.parse(localStorage.getItem(key) || '{}')` in
 * its own try/catch and disagree about the seam cases: a missing key, a value
 * an older build wrote in another shape, a browser in private mode, a full
 * quota. Those are all the same three answers — fall back, or report whether
 * the write landed.
 *
 * This module is the only place `localStorage` is touched for the settings and
 * handoff keys. It holds no state and reads nothing at import time, so it is
 * safe to import in a Node test.
 */

/** Parse `key` as JSON, returning `fallback` when it is missing or unreadable. */
export function readJson<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    if (raw == null || raw === '') return fallback;
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

/** Parse `key` as JSON, or null when it is missing or unreadable. The two
 *  caption-source handoffs both spelled this default out as a local `_read`
 *  wrapper; naming it once keeps the "absent" policy here. */
export function readJsonOrNull<T>(key: string): T | null {
  return readJson<T | null>(key, null);
}

/** Store `value` as JSON. False when storage refused (quota, private mode). */
export function writeJson(key: string, value: unknown): boolean {
  try {
    localStorage.setItem(key, JSON.stringify(value));
    return true;
  } catch {
    return false;
  }
}

/** Read a plain string stored as JSON. Values written without JSON quoting by
 *  an older build are taken as-is rather than counting as corrupt. */
export function readJsonString(key: string, fallback = ''): string {
  const raw = readStringOrNull(key);
  if (raw == null || raw === '') return fallback;
  try {
    const parsed: unknown = JSON.parse(raw);
    return typeof parsed === 'string' ? parsed : raw;
  } catch {
    // Not JSON at all: an older build wrote the text unquoted. Take it as-is
    // rather than counting the setting as corrupt and silently resetting it.
    return raw;
  }
}

/** Read a plain string setting, keeping "absent" (null) distinct from "empty"
 *  (''). Callers that merge in a fallback need the difference; `readString`
 *  is for the ones that do not. */
export function readStringOrNull(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

/** Read a plain string setting. Missing and unreadable both give `fallback`,
 *  which is what every caller's `|| ''` was reaching for. */
export function readString(key: string, fallback = ''): string {
  return readStringOrNull(key) ?? fallback;
}

/** Store a plain (unquoted) string, as `writeJson` would store a JSON one.
 *  False when storage refused. */
export function writeString(key: string, value: string): boolean {
  try {
    localStorage.setItem(key, value);
    return true;
  } catch {
    return false;
  }
}

/** Store a plain (unquoted) string and let a storage error propagate. For the
 *  few writes whose failure must stop the caller (ownership fences, imports). */
export function writeStringOrThrow(key: string, value: string): void {
  localStorage.setItem(key, value);
}

/** Every key currently in localStorage. Empty when storage is unavailable. */
export function storageKeys(): string[] {
  try {
    return Object.keys(localStorage);
  } catch {
    return [];
  }
}

/** Remove `key`. True when it is gone afterwards, including when it was
 *  already absent. False when storage refused. */
export function removeKey(key: string): boolean {
  try {
    localStorage.removeItem(key);
    return true;
  } catch {
    return false;
  }
}
