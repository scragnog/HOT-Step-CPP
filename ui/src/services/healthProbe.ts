// healthProbe.ts - what a /api/health answer says about the server.
//
// A 401 means the server is up and wants its remote key (netPolicy.ts). Showing the "Server offline" splash
// for it hides the whole app, Settings > Remote key included, so the one screen that fixes it is unreachable.

/** True when a /api/health response (or its absence, status 0) means the server is really down. */
export function healthMeansOffline(status: number): boolean {
  if (status >= 200 && status < 300) return false;
  if (status === 401) return false;
  return true;
}
