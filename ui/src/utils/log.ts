// log.ts — the UI's one leveled log entry point.
//
// console.* calls were spread across the tree with no consistent shape, so a
// warning from the training store and one from a panel read differently and
// could not be filtered together. The level is the method name; the scope is
// the subsystem (a file stem such as "audioGenQueueStore"). Debug chatter stays
// behind a flag so a shipped build keeps only warnings and errors.
//
// `detail` is variadic because console call sites pass several arguments
// (a bare error call with `'[api]'`, method, url, status, message); they reach the
// console unchanged after the scoped prefix.

const debugEnabled = (() => {
  try {
    return globalThis.localStorage?.getItem('hot-debug') === '1';
  } catch {
    return false;
  }
})();

function format(scope: string, message: string): string {
  return scope ? `[${scope}] ${message}` : message;
}

/** `console.<method>(prefix, ...detail)` when there is detail, the prefix alone otherwise. */
function write(
  method: 'log' | 'info' | 'warn' | 'error',
  scope: string,
  message: string,
  detail: unknown[],
): void {
  if (detail.length === 0) console[method](format(scope, message));
  else console[method](format(scope, message), ...detail);
}

/** Diagnostic detail that is only useful while developing. */
export function logDebug(scope: string, message: string, ...detail: unknown[]): void {
  if (!debugEnabled) return;
  write('log', scope, message, detail);
}

export function logWarn(scope: string, message: string, ...detail: unknown[]): void {
  write('warn', scope, message, detail);
}

export function logError(scope: string, message: string, ...detail: unknown[]): void {
  write('error', scope, message, detail);
}
