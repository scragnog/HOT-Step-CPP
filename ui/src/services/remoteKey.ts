// remoteKey.ts - the HOTSTEP_REMOTE_KEY the user typed in Settings > Remote key.
//
// A server opened beyond this machine (Docker, RunPod, LAN) refuses callers that are not local unless
// they send the key (server/src/services/netPolicy.ts). The key is stored in this browser only and:
//   - goes out as X-HotStep-Key on every same-origin request, through one wrapper around
//     globalThis.fetch (axios runs on fetch, and the raw fetch() call sites go through it too);
//   - is mirrored into a SameSite=Strict cookie, because <audio>, <img> and EventSource cannot send a
//     header and the browser sends a same-site cookie on them.
// It is never sent to another origin (model hubs, cover-art hosts).

export const REMOTE_KEY_HEADER = 'X-HotStep-Key';
export const REMOTE_KEY_COOKIE = 'hotstep_key';
const STORAGE_KEY = 'hotstep.remoteKey';
const INSTALLED = '__hotstepRemoteKeyFetch';

let current = '';

function storage(): Storage | null {
  try { return typeof localStorage === 'undefined' ? null : localStorage; } catch { return null; }
}

function syncCookie(key: string): void {
  if (typeof document === 'undefined') return;
  const attrs = 'Path=/; SameSite=Strict';
  document.cookie = key
    ? `${REMOTE_KEY_COOKIE}=${encodeURIComponent(key)}; ${attrs}; Max-Age=31536000`
    : `${REMOTE_KEY_COOKIE}=; ${attrs}; Max-Age=0`;
}

export function getRemoteKey(): string {
  return current;
}

/** Stores the key (blank clears it) and mirrors it into the cookie. */
export function setRemoteKey(key: string): void {
  current = key.trim();
  try {
    if (current) storage()?.setItem(STORAGE_KEY, current);
    else storage()?.removeItem(STORAGE_KEY);
  } catch { /* private mode: keep it for this page load only */ }
  syncCookie(current);
}

/** True for a path on this origin ('/api/..'), or an absolute URL whose origin is this page's. */
export function isOwnOrigin(input: unknown): boolean {
  const raw = typeof input === 'string' ? input : input instanceof URL ? input.href
    : (input as { url?: unknown } | null)?.url;
  if (typeof raw !== 'string') return false;
  if (raw.startsWith('//')) return false;
  if (raw.startsWith('/')) return true;
  try {
    const here = typeof location !== 'undefined' ? location.origin : '';
    return !!here && new URL(raw).origin === here;
  } catch { return false; }
}

/** Reads the stored key and wraps globalThis.fetch once. Call before the app renders. */
export function installRemoteKey(): void {
  try { current = storage()?.getItem(STORAGE_KEY)?.trim() ?? ''; } catch { current = ''; }
  syncCookie(current);

  const g = globalThis as unknown as Record<string, any>;
  if (g[INSTALLED] || typeof g.fetch !== 'function') return;
  g[INSTALLED] = true;
  const base = g.fetch.bind(globalThis) as typeof fetch;
  g.fetch = (input: RequestInfo | URL, init?: RequestInit) => {
    if (current && isOwnOrigin(input)) {
      try {
        const headers = new Headers(init?.headers ?? (typeof Request !== 'undefined' && input instanceof Request ? input.headers : undefined));
        headers.set(REMOTE_KEY_HEADER, current);
        return base(input, { ...init, headers });
      } catch { /* a key Headers cannot carry (non-Latin-1): the cookie still goes */ }
    }
    return base(input, init);
  };
}
