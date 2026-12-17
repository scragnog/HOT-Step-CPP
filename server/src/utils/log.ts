// log.ts — the server's one leveled console entry point.
//
// The server logged through bare `console.*` in 800-odd places, so a warning
// from the engine supervisor and one from a route read differently, had no
// level and could not be filtered together. The console is still the transport
// (`services/logger.ts` mirrors stdout/stderr into the session folder), so this
// only owns the shape: `[scope] message`, one level per method, detail passed
// through as console arguments.
//
// Levels: `HOT_LOG_LEVEL=debug|info|warn|error` (default `info`); `HOT_DEBUG=1`
// is the old switch and means debug. Hot loops log at debug so a normal run
// stays quiet — the engine's own lines, for instance, are already written to
// `ace_engine.log` and pushed to the UI's log stream, so echoing them to the
// console as well was the same line in three places.

export type LogLevel = 'debug' | 'info' | 'warn' | 'error';

const ORDER: Record<LogLevel, number> = { debug: 10, info: 20, warn: 30, error: 40 };

function levelFromEnv(): LogLevel {
  const raw = (process.env.HOT_LOG_LEVEL ?? '').toLowerCase();
  if (raw === 'debug' || raw === 'info' || raw === 'warn' || raw === 'error') return raw;
  return process.env.HOT_DEBUG === '1' ? 'debug' : 'info';
}

let threshold = ORDER[levelFromEnv()];

/** Set the level for this process. Exists for tests; the env var is the switch. */
export function setLogLevel(level: LogLevel): void {
  threshold = ORDER[level];
}

function emit(level: LogLevel, scope: string, message: string, detail: unknown[]): void {
  if (ORDER[level] < threshold) return;
  const line = scope ? `[${scope}] ${message}` : message;
  const write = level === 'error' ? console.error : level === 'warn' ? console.warn : console.log;
  if (detail.length === 0) write(line);
  else write(line, ...detail);
}

/** Diagnostic detail that is only useful while developing. */
export function logDebug(scope: string, message: string, ...detail: unknown[]): void {
  emit('debug', scope, message, detail);
}

export function logInfo(scope: string, message: string, ...detail: unknown[]): void {
  emit('info', scope, message, detail);
}

export function logWarn(scope: string, message: string, ...detail: unknown[]): void {
  emit('warn', scope, message, detail);
}

export function logError(scope: string, message: string, ...detail: unknown[]): void {
  emit('error', scope, message, detail);
}

/** The same four methods with the scope bound once, for a module or a loop. */
export function createLogger(scope: string) {
  return {
    debug: (message: string, ...detail: unknown[]) => logDebug(scope, message, ...detail),
    info: (message: string, ...detail: unknown[]) => logInfo(scope, message, ...detail),
    warn: (message: string, ...detail: unknown[]) => logWarn(scope, message, ...detail),
    error: (message: string, ...detail: unknown[]) => logError(scope, message, ...detail),
  };
}
