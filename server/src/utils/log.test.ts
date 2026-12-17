// log.test.ts — the server sink's contract: one scope prefix, four levels, and
// a threshold that a normal run never crosses for debug chatter.

import test from 'node:test';
import assert from 'node:assert/strict';
import { logDebug, logError, logInfo, logWarn, setLogLevel, createLogger } from './log.js';

/** Capture what a call would print, then restore the console and the level. */
function capture(fn: () => void): { log: string[]; warn: string[]; error: string[] } {
  const out = { log: [] as string[], warn: [] as string[], error: [] as string[] };
  const saved = { log: console.log, warn: console.warn, error: console.error };
  const grab = (into: string[]) => (...args: unknown[]) => into.push(args.map(String).join(' '));
  console.log = grab(out.log);
  console.warn = grab(out.warn);
  console.error = grab(out.error);
  try {
    fn();
  } finally {
    console.log = saved.log;
    console.warn = saved.warn;
    console.error = saved.error;
    setLogLevel('info'); // the default a run starts at
  }
  return out;
}

test('each level prefixes the scope once', () => {
  setLogLevel('debug');
  const got = capture(() => {
    logDebug('engine', 'starting');
    logInfo('server', 'listening');
    logWarn('generate', 'retry');
    logError('generate', 'failed');
  });
  assert.deepEqual(got.log, ['[engine] starting', '[server] listening']);
  assert.deepEqual(got.warn, ['[generate] retry']);
  assert.deepEqual(got.error, ['[generate] failed']);
});

test('info is the default, so debug chatter stays out of a normal run', () => {
  setLogLevel('info');
  const got = capture(() => {
    logDebug('engine', 'CUDA graph warmup');
    logInfo('engine', 'ready');
  });
  assert.deepEqual(got.log, ['[engine] ready']);
});

test('detail is passed through as console arguments, not stringified', () => {
  const err = new Error('boom');
  let seen: unknown[] = [];
  const saved = console.error;
  console.error = (...args: unknown[]) => { seen = args; };
  try {
    logError('generate', 'lane error:', err);
  } finally {
    console.error = saved;
  }
  assert.equal(seen[0], '[generate] lane error:');
  assert.equal(seen[1], err);
});

test('a bound logger applies the same scope to every method', () => {
  setLogLevel('debug');
  const log = createLogger('engine:1');
  const got = capture(() => {
    log.info('up');
    log.warn('slow');
  });
  assert.deepEqual(got.log, ['[engine:1] up']);
  assert.deepEqual(got.warn, ['[engine:1] slow']);
});
