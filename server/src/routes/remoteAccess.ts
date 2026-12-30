// remoteAccess.ts — /api/remote-access: log in from another device, and manage who is logged in.
//
// GET /session, POST /login and POST /login/poll answer anyone. The rest is for a caller on this PC
// or a logged-in owner, never the worker token. Mounted before the global body parsers: a stranger's
// body stops at 4 KB. While the login is off nothing here changes anything, so nobody can plant a
// login that starts working once it is back on.
import express, { Router, type Request, type Response } from 'express';
import net from 'node:net';
import { config } from '../config.js';
import type {
  RemoteAccessError, RemoteAccessResponse, RemoteCode, RemoteLoginResponse, RemotePollResponse, RemoteSessionResponse, RemoteTokenResponse,
} from '../contracts/remoteAccess.js';
import { isLoopback } from '../services/daw/dawFacade.js';
import { COOKIE, SECURE_COOKIE, canManage, type Access } from '../services/security/remoteLogin.js';
import {
  SESSION_MS, answerRequest, createSession, currentCode, listRequests, listSessions, login, openCode, pollRequest, revokeSession,
} from '../services/security/remoteSessions.js';

const router = Router();
router.use((_req, res, next) => { res.setHeader('Cache-Control', 'no-store'); next(); });
router.use(express.json({ limit: '4kb' }));

const text = (v: unknown) => (typeof v === 'string' ? v : '');
/** A device picks its own name, and the owner reads it before clicking Allow: no control or direction characters. */
const cleanName = (v: unknown) => text(v).replace(/\p{C}/gu, '').trim().slice(0, 60) || 'Unnamed device';
const sessionIdOf = (res: Response) => { const a = res.locals.access as Access | undefined; return a?.as === 'owner' ? a.sessionId : null; };

/** For the owner to read. Only the hop our own proxy added (the last) is believed, and only over loopback. */
function addressOf(req: Request): string {
  const socket = req.socket.remoteAddress ?? '';
  const hop = isLoopback(socket) ? req.get('x-forwarded-for')?.split(',').at(-1)?.trim() ?? '' : '';
  return (net.isIP(hop) ? hop : socket).replace(/^::ffff:/i, '');
}

function setCookie(req: Request, res: Response, token: string): void {
  // Plain http at home cannot use Secure; an https origin (a pod's proxy) can.
  const secure = !!req.get('origin')?.toLowerCase().startsWith('https://');
  res.cookie(secure ? SECURE_COOKIE : COOKIE, token, { httpOnly: true, sameSite: 'strict', path: '/', secure, maxAge: SESSION_MS.browser });
}

router.get('/session', (_req, res) => {
  const { enabled } = config.remoteLogin;
  res.json({ enabled, loginNeeded: enabled && !canManage(res) } satisfies RemoteSessionResponse);
});

router.get('/', (_req, res, next) => {
  if (config.remoteLogin.enabled) { next(); return; }
  res.json({ enabled: false, code: null, requests: [], devices: [] } satisfies RemoteAccessResponse);
});
router.use((_req, res, next) => {
  if (config.remoteLogin.enabled) { next(); return; }
  res.status(409).json({ error: 'The login for other devices is off (HOTSTEP_REMOTE_LOGIN=off in .env)' } satisfies RemoteAccessError);
});

router.post('/login', (req, res) => {
  const secret = text(req.body?.secret);
  if (!secret.trim()) { res.status(400).json({ error: 'Enter the code or the setup key' } satisfies RemoteAccessError); return; }
  const r = login(secret, cleanName(req.body?.name), addressOf(req), config.remoteLogin.setupKey);
  if ('error' in r) { res.status(r.status).json({ error: r.error, code: r.code } satisfies RemoteAccessError); return; }
  if ('token' in r) { setCookie(req, res, r.token); res.json({ status: 'ok' } satisfies RemoteLoginResponse); return; }
  res.status(202).json({ status: 'waiting', ...r } satisfies RemoteLoginResponse);
});

router.post('/login/poll', (req, res) => {
  const r = pollRequest(text(req.body?.requestId), text(req.body?.pollSecret));
  if (r === 'waiting') res.status(202).json({ status: 'waiting' } satisfies RemotePollResponse);
  else if (r === 'denied') res.status(403).json({ error: 'The owner refused this device', code: 'denied' } satisfies RemoteAccessError);
  else if (r === 'expired') res.status(410).json({ error: 'The request has expired. Enter a new code.', code: 'request_expired' } satisfies RemoteAccessError);
  else { setCookie(req, res, r.token); res.json({ status: 'ok' } satisfies RemotePollResponse); }
});

// ── This PC or a logged-in owner ─────────────────────────────────────

router.use((_req, res, next) => {
  if (canManage(res)) { next(); return; }
  res.status(401).json({ error: 'Log in to use HOT-Step from this device', code: 'login_required' } satisfies RemoteAccessError);
});

router.get('/', (_req, res) => {
  const mine = sessionIdOf(res);
  res.json({
    enabled: true, code: currentCode(), requests: listRequests(), devices: listSessions().map(s => ({ ...s, current: s.id === mine })),
  } satisfies RemoteAccessResponse);
});

router.post('/code', (_req, res) => { res.status(201).json(openCode() satisfies RemoteCode); });

const answer = (allow: boolean) => (req: Request, res: Response) => {
  if (!answerRequest(String(req.params.id), allow)) { res.status(404).json({ error: 'That request has expired or was already answered' }); return; }
  res.json({ ok: true });
};
router.post('/requests/:id/allow', answer(true));
router.post('/requests/:id/deny', answer(false));

router.post('/tokens', (req, res) => {
  const { token, session } = createSession('tool', cleanName(req.body?.name));
  res.status(201).json({ token, device: { ...session, current: false } } satisfies RemoteTokenResponse);
});

router.delete('/devices/:id', (req, res) => {
  if (!revokeSession(String(req.params.id))) { res.status(404).json({ error: 'No such device' }); return; }
  res.json({ ok: true });
});

router.post('/logout', (_req, res) => {
  const mine = sessionIdOf(res);
  if (mine) revokeSession(mine);
  res.clearCookie(COOKIE, { httpOnly: true, sameSite: 'strict', path: '/' });
  res.clearCookie(SECURE_COOKIE, { httpOnly: true, sameSite: 'strict', path: '/', secure: true });
  res.json({ ok: true });
});

export default router;
