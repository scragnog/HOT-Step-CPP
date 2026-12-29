// netPolicy.ts - who may reach the Node server.
//
// Default posture: the server binds 127.0.0.1, a browser page may only call it
// from a loopback origin, and a caller that is not demonstrably local needs the
// shared key (HOTSTEP_REMOTE_KEY, sent as X-HotStep-Key). Opening it to the LAN
// is two explicit steps: SERVER_HOST=0.0.0.0 and a key. A remote browser page is
// admitted by listing its origin in HOTSTEP_CORS_ORIGINS.
//
// What the origin check is for: a page on another site can make the visitor's
// browser call http://localhost:3001. The caller is then loopback, so the address
// check alone passes it; the Origin header is what names the foreign page.
//
// Not covered here: the Host header (DNS rebinding to a loopback address keeps a
// loopback socket and a hostile Host). Left for the separately approved route
// policy work.

import crypto from 'crypto';
import type { NextFunction, Request, RequestHandler, Response } from 'express';
import type { CorsOptions } from 'cors';
import { config } from '../config.js';
import { isLocalCaller, isLoopback } from './daw/dawFacade.js';

export const REMOTE_KEY_HEADER = 'x-hotstep-key';
/** The UI also sets the key as a SameSite=Strict cookie: audio elements, images and EventSource cannot
 *  send a header, and the browser sends a same-site cookie on them. A hostile page's cross-site request
 *  carries neither. */
export const REMOTE_KEY_COOKIE = 'hotstep_key';
/** Same header trainingWorkers.ts sends; a worker token also passes the remote gate. */
const WORKER_TOKEN_HEADER = 'x-hotstep-worker-token';
/** The DAW facade enforces its own, stricter key rule (X-DAW-Key, required from every caller when set). */
const DAW_PREFIX = '/api/v1/daw';
/** Mounts in index.ts that serve data. Every other GET/HEAD path is the UI bundle or its SPA fallback. */
const DATA_PREFIXES = ['/api', '/audio', '/listening', '/references'];

/** True for a GET/HEAD that can only be answered with the UI bundle (static file or SPA fallback). */
export function isShellRequest(method: string | undefined, url: string): boolean {
  if (method !== 'GET' && method !== 'HEAD') return false;
  const p = (url.split('?')[0] ?? '').toLowerCase();
  return !DATA_PREFIXES.some((d) => p === d || p.startsWith(d + '/'));
}

/** localhost, 127.0.0.0/8, ::1 (with or without brackets). */
export function isLoopbackHost(host: string | undefined): boolean {
  if (!host) return false;
  const h = host.trim().toLowerCase().replace(/^\[(.*)\]$/, '$1');
  return h === 'localhost' || isLoopback(h);
}

/** HOTSTEP_CORS_ORIGINS: comma separated exact origins (scheme://host[:port]). */
export function parseExtraOrigins(raw: string | undefined): string[] {
  return (raw ?? '').split(',').map((s) => s.trim().toLowerCase().replace(/\/+$/, '')).filter(Boolean);
}

/** True for a request with no Origin (not a browser cross-site call), a loopback origin on any
 *  port, or an origin named in the allowlist. */
export function originAllowed(origin: string | undefined, extra: string[] = []): boolean {
  if (origin === undefined || origin === '') return true;
  let u: URL;
  try { u = new URL(origin); } catch { return false; }   // "null" and junk are refused
  if (u.protocol !== 'http:' && u.protocol !== 'https:') return false;
  if (isLoopbackHost(u.hostname)) return true;
  return extra.includes(u.origin.toLowerCase());
}

export function corsOptions(extra: () => string[] = () => parseExtraOrigins(process.env.HOTSTEP_CORS_ORIGINS)): CorsOptions {
  return {
    // false = no Access-Control-Allow-Origin, so the browser blocks the response and the preflight.
    origin: (origin, cb) => cb(null, originAllowed(origin, extra())),
  };
}

/** One cookie's decoded value, or undefined. */
export function cookieValue(header: string | undefined, name: string): string | undefined {
  for (const part of (header ?? '').split(';')) {
    const i = part.indexOf('=');
    if (i < 0 || part.slice(0, i).trim() !== name) continue;
    try { return decodeURIComponent(part.slice(i + 1).trim()); } catch { return undefined; }
  }
  return undefined;
}

function safeEqual(given: string | undefined, want: string): boolean {
  const a = Buffer.from(given ?? ''), b = Buffer.from(want);
  return a.length === b.length && crypto.timingSafeEqual(a, b);
}

/** HOTSTEP_ALLOWED_HOSTS: comma separated host names (no port) a loopback-bound server also answers
 *  to, e.g. the machine's own name. */
export function parseAllowedHosts(raw: string | undefined): string[] {
  return (raw ?? '').split(',').map((s) => s.trim().toLowerCase()).filter(Boolean);
}

/** Host header check for a loopback bind. True when there is no Host header (HTTP/1.0), the host
 *  is loopback, or it is on the allowlist. A page on evil.example that rebinds its name to
 *  127.0.0.1 keeps the loopback socket and a same-origin Origin, but still sends Host: evil.example. */
export function hostAllowed(hostHeader: string | undefined, allowed: string[] = []): boolean {
  if (!hostHeader) return true;
  let hostname: string;
  try { hostname = new URL(`http://${hostHeader}`).hostname.toLowerCase(); } catch { return false; }
  return isLoopbackHost(hostname) || allowed.includes(hostname);
}

/** True when the Origin names the same host:port the request was addressed to (a page calling its own
 *  server). Browsers send Origin on module scripts and on every POST, even same-origin. */
export function sameOriginAsHost(origin: string | undefined, hostHeader: string | undefined): boolean {
  if (!origin || !hostHeader) return false;
  try { return new URL(origin).host.toLowerCase() === hostHeader.trim().toLowerCase(); } catch { return false; }
}

export interface NetGateOptions {
  remoteKey: () => string;
  workerToken: () => string;
  extraOrigins: () => string[];
  /** The address the server listens on. The Host check only applies to a loopback bind. */
  bindHost: () => string;
  allowedHosts: () => string[];
}

const envGate = (): NetGateOptions => ({
  remoteKey: () => process.env.HOTSTEP_REMOTE_KEY || '',
  workerToken: () => config.workers.acceptToken,
  extraOrigins: () => parseExtraOrigins(process.env.HOTSTEP_CORS_ORIGINS),
  bindHost: () => config.server.host,
  allowedHosts: () => parseAllowedHosts(process.env.HOTSTEP_ALLOWED_HOSTS),
});

/** Mount right after cors(), before the body parsers and routes. Refusals carry a `code` the UI keys on.
 *  0. On a loopback bind, a Host that is not loopback (or allowlisted) is refused with 403
 *     host_not_allowed (DNS rebinding). A valid key overrides.
 *  1. A foreign Origin is refused with 403 origin_not_allowed (a valid key overrides: it proves the
 *     caller is not a hostile page, which cannot know it).
 *  2. A caller that is not local (socket and every forwarded hop loopback) is refused with 401
 *     remote_key_required unless it carries the remote key or a worker token. No key configured
 *     means no remote caller. */
export function netGate(overrides: Partial<NetGateOptions> = {}): RequestHandler {
  const opts: NetGateOptions = { ...envGate(), ...overrides };
  return (req: Request, res: Response, next: NextFunction): void => {
    const key = opts.remoteKey();
    const token = opts.workerToken();
    const keyOk = !!key && (safeEqual(req.get(REMOTE_KEY_HEADER), key) || safeEqual(cookieValue(req.get('cookie'), REMOTE_KEY_COOKIE), key));
    const tokenOk = !!token && safeEqual(req.get(WORKER_TOKEN_HEADER), token);

    if (isLoopbackHost(opts.bindHost()) && !keyOk && !hostAllowed(req.get('host'), opts.allowedHosts())) {
      res.status(403).json({
        code: 'host_not_allowed',
        error: 'Host not allowed. Open HOT-Step as http://localhost:<port>, or add this name to HOTSTEP_ALLOWED_HOSTS.',
      });
      return;
    }
    const local = isLocalCaller(req.socket.remoteAddress, {
      xff: req.get('x-forwarded-for'), realIp: req.get('x-real-ip'), forwarded: req.get('forwarded'),
    });
    // A remote page on its own address is same-origin. A LOCAL socket never gets this pass: a rebound
    // name (evil.example -> 127.0.0.1) echoes its own Host in Origin and must stay refused.
    const ownOrigin = !local && sameOriginAsHost(req.get('origin'), req.get('host'));
    if (!originAllowed(req.get('origin'), opts.extraOrigins()) && !keyOk && !ownOrigin) {
      res.status(403).json({
        code: 'origin_not_allowed',
        error: 'Origin not allowed. Add it to HOTSTEP_CORS_ORIGINS to let this page call HOT-Step.',
      });
      return;
    }
    const url = req.originalUrl ?? req.url;
    if (url.startsWith(DAW_PREFIX)) { next(); return; }
    // The UI shell (index.html, hashed assets, sw.js, SPA routes) holds no data and has to load before a
    // remote user can reach Settings > Remote key. Everything that serves data stays behind the key.
    if (isShellRequest(req.method, url)) { next(); return; }
    if (local || keyOk || tokenOk) { next(); return; }
    res.status(401).json({
      code: 'remote_key_required',
      // "Menu > Settings": on a phone the top-bar Settings button opens the generation drawer, not this page.
      error: key ? 'This HOT-Step needs its remote key. Enter it under Menu > Settings > Remote key (it must match HOTSTEP_REMOTE_KEY on the server).'
                 : 'This HOT-Step is local-only. Set HOTSTEP_REMOTE_KEY on the server, restart, then enter the same key under Menu > Settings > Remote key.',
    });
  };
}

/** Startup warning when the bind address reaches beyond this machine without a key; null otherwise. */
export function exposureWarning(host: string, hasKey: boolean): string | null {
  if (isLoopbackHost(host)) return null;
  return hasKey
    ? `[Net] Listening on ${host}: remote callers must send X-HotStep-Key.`
    : `[Net] Listening on ${host} with no HOTSTEP_REMOTE_KEY: every remote caller will be refused (401). Set the key, or bind 127.0.0.1.`;
}
