// contracts/remoteAccess.ts — wire shapes for /api/remote-access (server/src/routes/remoteAccess.ts).
// Times are epoch milliseconds.

/** `code` beside `error` on a refusal, for the cases the login screen words differently.
 *  `login_required` (401) can come from any route: the login is missing, expired or revoked. */
export type RemoteAccessErrorCode =
  | 'login_required' | 'origin_required'
  | 'wrong_code' | 'code_expired' | 'wrong_key' | 'no_setup_key' | 'too_many_tries'
  | 'denied' | 'request_expired';
export interface RemoteAccessError { error: string; code?: RemoteAccessErrorCode }

/** GET /session: answers everyone. Show the login screen when `loginNeeded`. */
export interface RemoteSessionResponse { enabled: boolean; loginNeeded: boolean }

/** POST /login. `secret` is the 8-digit code or the setup key; the server tells them apart. */
export interface RemoteLoginRequest { secret: string; name?: string }
/** 200 `ok`: logged in, the cookie is set. 202 `waiting`: poll until someone allows it. */
export type RemoteLoginResponse =
  | { status: 'ok' }
  | { status: 'waiting'; requestId: string; pollSecret: string; expiresAt: number };

/** POST /login/poll. 200 `ok` sets the cookie, 202 `waiting`, 403 `denied`, 410 `request_expired`. */
export interface RemotePollRequest { requestId: string; pollSecret: string }
export interface RemotePollResponse { status: 'ok' | 'waiting' }

export interface RemoteCode { code: string; expiresAt: number }
/** A device that entered the code. Its name and address are hints, not proof of who it is. */
export interface RemoteRequest { id: string; name: string; address: string; expiresAt: number }
export interface RemoteDevice {
  id: string;
  kind: 'browser' | 'tool';
  name: string;
  createdAt: number;
  expiresAt: number;
  lastUsedAt: number;
  /** The login this request itself came with. */
  current: boolean;
}
/** GET /: everything the Settings section shows. All empty while the login is off. */
export interface RemoteAccessResponse {
  enabled: boolean;
  code: RemoteCode | null;
  requests: RemoteRequest[];
  devices: RemoteDevice[];
}
/** POST /tokens { name }. `token` is never shown again. */
export interface RemoteTokenResponse { token: string; device: RemoteDevice }
