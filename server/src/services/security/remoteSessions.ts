// Logins for callers on other machines: the auth_sessions table, the one-use code and the devices
// waiting to be allowed. The table holds hashes only. The code and the waiting devices live in
// memory, so a restart drops them and keeps the logins.
import crypto from 'node:crypto';
import { getDb } from '../../db/database.js';
import type { RemoteAccessErrorCode, RemoteCode, RemoteDevice, RemoteRequest } from '../../contracts/remoteAccess.js';

const DAY_MS = 86_400_000;
export const SESSION_MS = { browser: 30 * DAY_MS, tool: 90 * DAY_MS } as const;
export type SessionKind = keyof typeof SESSION_MS;
export const CODE_MS = 5 * 60_000;
export const MAX_CODE_TRIES = 5;
export const MIN_SETUP_KEY = 20;
/** Failed logins a minute, all callers together: behind a proxy every visitor has the same address. */
export const MAX_FAILURES = 10;
const FAILURE_WINDOW_MS = 60_000;
/** Seeking audio sends a request per range, so a login's last use is written at most this often. */
const LAST_USED_MS = 60_000;

const sha256 = (s: string) => crypto.createHash('sha256').update(s).digest();
const newSecret = () => crypto.randomBytes(32).toString('base64url');
/** Constant time. Hashing first also hides the length. */
export const sameSecret = (a: string, b: string) => crypto.timingSafeEqual(sha256(a), sha256(b));

// ── Logins ───────────────────────────────────────────────────────────

const COLUMNS = `id, kind, label AS name, created_at AS createdAt, expires_at AS expiresAt, last_used_at AS lastUsedAt`;
type Session = Omit<RemoteDevice, 'current'>;

/** The token is returned here once; only its hash is stored. */
export function createSession(kind: SessionKind, name: string): { token: string; session: Session } {
  const now = Date.now();
  const token = newSecret();
  const session: Session = { id: crypto.randomUUID(), kind, name, createdAt: now, expiresAt: now + SESSION_MS[kind], lastUsedAt: now };
  const db = getDb();
  db.prepare('DELETE FROM auth_sessions WHERE expires_at <= ?').run(now);
  db.prepare(`INSERT INTO auth_sessions (id, token_hash, kind, role, label, created_at, expires_at, last_used_at)
    VALUES (?, ?, ?, 'owner', ?, ?, ?, ?)`).run(session.id, sha256(token).toString('hex'), kind, name, now, session.expiresAt, now);
  return { token, session };
}

/** The live login behind a token, or null. A browser token only works as a cookie, a tool token only as a header. */
export function findSession(kind: SessionKind, token: string): Session | null {
  const now = Date.now();
  const s = getDb().prepare(`SELECT ${COLUMNS} FROM auth_sessions
    WHERE token_hash = ? AND kind = ? AND role = 'owner' AND revoked_at IS NULL AND expires_at > ?`)
    .get(sha256(token).toString('hex'), kind, now) as Session | undefined;
  if (!s) return null;
  if (now - s.lastUsedAt >= LAST_USED_MS) {
    // Display only: a busy database must not turn a valid login away.
    try { getDb().prepare('UPDATE auth_sessions SET last_used_at = ? WHERE id = ?').run(now, s.id); }
    catch (err: any) { console.warn(`[RemoteLogin] Could not note a login's last use: ${err?.message || err}`); }
  }
  return s;
}

export function listSessions(): Session[] {
  return getDb().prepare(`SELECT ${COLUMNS} FROM auth_sessions
    WHERE revoked_at IS NULL AND expires_at > ? ORDER BY created_at DESC`).all(Date.now()) as Session[];
}

export function revokeSession(id: string): boolean {
  return getDb().prepare('UPDATE auth_sessions SET revoked_at = ? WHERE id = ? AND revoked_at IS NULL').run(Date.now(), id).changes > 0;
}

// ── Code, then approval ──────────────────────────────────────────────

let open: (RemoteCode & { tries: number }) | null = null;
const waiting = new Map<string, RemoteRequest & { pollSecret: string; state: 'waiting' | 'allowed' | 'denied' }>();
const failures: number[] = [];

function prune(now: number): void {
  if (open && open.expiresAt <= now) open = null;
  for (const [id, r] of waiting) if (r.expiresAt <= now) waiting.delete(id);
  while (failures.length && failures[0] <= now - FAILURE_WINDOW_MS) failures.shift();
}

/** A new code replaces the one before it. */
export function openCode(): RemoteCode {
  open = { code: String(crypto.randomInt(0, 100_000_000)).padStart(8, '0'), expiresAt: Date.now() + CODE_MS, tries: 0 };
  return currentCode()!;
}

export function currentCode(): RemoteCode | null {
  prune(Date.now());
  return open && open.tries < MAX_CODE_TRIES ? { code: open.code, expiresAt: open.expiresAt } : null;
}

export function listRequests(): RemoteRequest[] {
  prune(Date.now());
  return [...waiting.values()].filter(r => r.state === 'waiting').map(({ id, name, address, expiresAt }) => ({ id, name, address, expiresAt }));
}

export function answerRequest(id: string, allow: boolean): boolean {
  prune(Date.now());
  const r = waiting.get(id);
  if (r?.state !== 'waiting') return false;
  r.state = allow ? 'allowed' : 'denied';
  return true;
}

export type LoginResult =
  | { token: string }
  | { requestId: string; pollSecret: string; expiresAt: number }
  | { status: number; error: string; code: RemoteAccessErrorCode };

/** A code opens a request that someone has to allow. The setup key logs in at once: on a fresh pod
 *  there is nobody to allow it. */
export function login(entered: string, name: string, address: string, setupKey: string): LoginResult {
  const now = Date.now();
  prune(now);
  const refuse = (status: number, code: RemoteAccessErrorCode, error: string): LoginResult => {
    failures.push(now);
    console.warn(`[RemoteLogin] Refused a login from ${address}: ${code}`);
    return { status, code, error };
  };
  if (failures.length >= MAX_FAILURES) {
    return { status: 429, code: 'too_many_tries', error: 'Too many wrong tries. Wait a minute, then try again.' };
  }
  const secret = entered.trim();
  const digits = secret.replace(/[\s-]/g, '');
  // Length as typed, like the setup key's own rule: a key may be digits in groups.
  if (/^\d+$/.test(digits) && secret.length < MIN_SETUP_KEY) {
    if (!open) return refuse(410, 'code_expired', 'That code has expired or was already used. Make a new one.');
    if (open.tries < MAX_CODE_TRIES && !sameSecret(digits, open.code)) {
      open.tries++;
      if (open.tries < MAX_CODE_TRIES) return refuse(403, 'wrong_code', 'That code is wrong.');
    }
    if (open.tries >= MAX_CODE_TRIES) return refuse(429, 'too_many_tries', 'Too many wrong tries. Make a new code.');
    const request = { id: crypto.randomUUID(), name, address, expiresAt: open.expiresAt, pollSecret: newSecret(), state: 'waiting' as const };
    open = null;
    waiting.set(request.id, request);
    return { requestId: request.id, pollSecret: request.pollSecret, expiresAt: request.expiresAt };
  }
  if (setupKey.length < MIN_SETUP_KEY) return refuse(403, 'no_setup_key', 'This server has no setup key. Use a code from Settings.');
  if (!sameSecret(secret, setupKey)) return refuse(403, 'wrong_key', 'That setup key is wrong.');
  const { token } = createSession('browser', name);
  console.log(`[RemoteLogin] ${name} (${address}) logged in with the setup key`);
  return { token };
}

/** The waiting device asks for its answer. An allowed request is spent once its login is saved, so a
 *  failed write leaves it for the next ask. */
export function pollRequest(id: string, pollSecret: string): { token: string } | 'waiting' | 'denied' | 'expired' {
  prune(Date.now());
  const r = waiting.get(id);
  if (!r || !sameSecret(pollSecret, r.pollSecret)) return 'expired';
  if (r.state !== 'allowed') return r.state;
  const { token } = createSession('browser', r.name);
  waiting.delete(id);
  console.log(`[RemoteLogin] ${r.name} (${r.address}) was allowed and is logged in`);
  return { token };
}
