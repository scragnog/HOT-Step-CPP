// uiShell.ts - the SPA fallback that serves index.html for client-side routes (/settings, ...).
//
// It must pass the folder as `root`, not as part of an absolute path: Express's send treats a dot-folder
// anywhere in an absolute path (C:\Users\me\.apps\hot-step\ui\dist, a .claude worktree) as a hidden file and
// answers 404, so reloading any client route showed a stack trace on those installs. With `root`, only the
// part under it is checked.

import type { Request, Response } from 'express';

export function spaFallback(uiDistPath: string) {
  return (_req: Request, res: Response): void => {
    res.setHeader('Cache-Control', 'no-cache, no-store, must-revalidate');
    res.sendFile('index.html', { root: uiDistPath });
  };
}
