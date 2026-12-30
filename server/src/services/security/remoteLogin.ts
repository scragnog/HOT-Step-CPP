// The one check in front of everything the server serves.
//
// A caller on this PC passes without a login. Anyone else needs a browser login (cookie), a tool
// token (X-HotStep-Token) or, for the training routes only, this worker's WORKER_TOKEN.
// /api/v1/daw keeps its own key. Without a login a remote caller gets the bare health answer, the
// login routes and the built UI, whatever index.ts mounts later.
// HOTSTEP_REMOTE_LOGIN=off leaves this check out (index.ts).
import type { Request, RequestHandler, Response } from 'express';
import { config } from '../../config.js';
import type { RemoteAccessError } from '../../contracts/remoteAccess.js';
import { dawAuthError, dawKey, isLocalCaller } from '../daw/dawFacade.js';
import { errorBody } from '../daw/dawSchema.js';
import { TOKEN_HEADER as WORKER_TOKEN_HEADER } from '../training/trainingWorkers.js';
import { maintenance } from '../updates/maintenance.js';
import { hostnameOf, isLoopbackHost } from './originPolicy.js';
import { findSession, sameSecret } from './remoteSessions.js';

export const TOOL_TOKEN_HEADER = 'x-hotstep-token';
export const COOKIE = 'hotstep_session';
/** Over https. The prefix makes browsers refuse one planted by a sibling host, such as another pod. */
export const SECURE_COOKIE = `__Host-${COOKIE}`;

/** Who a request is, in res.locals.access. Unset while the login is off. */
export type Access = { as: 'local' } | { as: 'owner'; sessionId: string } | { as: 'worker' };
export const canManage = (res: Response): boolean => ['local', 'owner'].includes((res.locals.access as Access | undefined)?.as ?? '');

/** A loopback socket, every forwarded hop loopback, and a loopback name in Host. The name catches a
 *  tunnel or hosting proxy that arrives over loopback without X-Forwarded-For. Vite rewrites Host and
 *  passes the browser's own in X-Forwarded-Host. A spoofed header can only make a caller remote. */
export function isLocalRequest(req: Request): boolean {
  const hosts = [req.get('host') ?? '', ...(req.get('x-forwarded-host')?.split(',') ?? [])];
  return isLocalCaller(req.socket.remoteAddress, { xff: req.get('x-forwarded-for'), realIp: req.get('x-real-ip'), forwarded: req.get('forwarded') })
    && hosts.every(h => isLoopbackHost(hostnameOf(h)));
}

function sessionCookie(req: Request): string | undefined {
  const pairs = (req.get('cookie') ?? '').split(';').map(c => c.trim());
  for (const name of [SECURE_COOKIE, COOKIE]) {
    const found = pairs.find(c => c.startsWith(`${name}=`));
    if (found) return found.slice(name.length + 1);
  }
}

const READ = new Set(['GET', 'HEAD', 'OPTIONS']);

function identify(req: Request): Access | 'no-origin' | null {
  if (isLocalRequest(req)) return { as: 'local' };
  const tool = req.get(TOOL_TOKEN_HEADER);
  const byTool = tool && findSession('tool', tool);
  if (byTool) return { as: 'owner', sessionId: byTool.id };
  const cookie = sessionCookie(req);
  // Another pod under the same domain is "same-site", so SameSite=Strict still sends it the cookie.
  const byCookie = cookie && !/^(same|cross)-site$/.test(req.get('sec-fetch-site') ?? '') && findSession('browser', cookie);
  // Browsers always send Origin with a write, and originRejection() has refused a foreign one by now.
  if (byCookie) return READ.has(req.method) || req.get('origin') ? { as: 'owner', sessionId: byCookie.id } : 'no-origin';
  const want = config.workers.acceptToken;
  return want && sameSecret(req.get(WORKER_TOKEN_HEADER) ?? '', want) ? { as: 'worker' } : null;
}

const LOGIN_ROUTES = new Set(['GET /api/remote-access/session', 'POST /api/remote-access/login', 'POST /api/remote-access/login/poll']);
const under = (prefix: string) => new RegExp(`^${prefix}(/|$)`, 'i');
const DAW = under('/api/v1/daw');
const TRAINING = under('/api/training');
const WORKER_API = under('/api/training/worker');
const SERVED = under('/(api|audio|references|listening)');

/** Mount ahead of the body parsers, so a stranger cannot make the server buffer a large body.
 *  `ui` serves the built UI and nothing else. */
export function remoteLoginGate(ui: RequestHandler): RequestHandler {
  return (req, res, next) => {
    // The updater's launcher calls a server bound to one LAN address on that address. Its token is
    // only valid during an update, when maintenance.middleware (mounted before this) holds it to
    // its control routes.
    if (maintenance.authorised(req)) { next(); return; }
    if (DAW.test(req.path)) {
      // Its own rule, told who is local by the stricter test above.
      const err = dawAuthError(dawKey(), req.get('X-DAW-Key'), isLocalRequest(req) ? '127.0.0.1' : undefined);
      if (err) res.status(401).json(errorBody('unauthorized', err)); else next();
      return;
    }
    const access = identify(req);
    const read = req.method === 'GET' || req.method === 'HEAD';
    const health = read && req.path === '/api/health';
    const refuse = () => {
      const deny = (status: number, body: RemoteAccessError) => { res.status(status).json(body); };
      if (access === 'no-origin') deny(403, { error: 'A change made with a login cookie needs an Origin header', code: 'origin_required' });
      else if (access) deny(403, { error: 'The worker token only opens the training routes' });
      else deny(401, { code: 'login_required', error: WORKER_API.test(req.path)
        ? 'This HOT-Step needs a login. For training, set the same token on both PCs: WORKER_TOKEN here, TRAINING_WORKER_TOKEN on the controlling one'
        : 'Log in to use HOT-Step from this device' });
    };
    if (access && access !== 'no-origin') {
      if (access.as !== 'worker' || health || TRAINING.test(req.path)) { res.locals.access = access; next(); return; }
    }
    if (health) { res.json({ status: 'ok' }); return; }
    if (LOGIN_ROUTES.has(`${req.method} ${req.path}`)) { next(); return; }
    if (read && !SERVED.test(req.path)) { void ui(req, res, err => { if (err) next(err); else refuse(); }); return; }
    refuse();
  };
}
