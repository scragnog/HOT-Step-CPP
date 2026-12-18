#!/usr/bin/env node
// test-queue.mjs — run a package's tests in parallel, queue the few that need
// the memory dependency, and check free host memory before every start.
//
// Run from the package root (both `ui/` and `server/` point their `npm test` at
// this file), over `src/**/*.test.ts`.
//
// Why not `node --test "src/**/*.test.ts"` directly: it starts one worker per
// core (15 on a 16-vCPU box) and knows nothing about free memory, so
//
//   - a single runaway file is invisible until it has eaten the machine —
//     `SongActionsMenu.test.ts` once grew at ~450 MB/s because a failed
//     `assert.equal` on a linkedom node printed the whole document through
//     util.inspect; it reached 11 GB and took a 30 GB WSL session down, and
//   - workers do not queue on memory, so a burst of heavy files adds up.
//
// So: most files are pure and run in parallel. A file that loads a model, spawns
// a real engine, or otherwise needs the memory dependency declares it and is
// queued instead — one at a time, after the parallel lane drains:
//
//   // @needs-memory — why this file cannot share the machine
//
// Every start, in either lane, requires TEST_QUEUE_MIN_FREE_MB of available
// memory, and every file gets a heap cap, a wall clock and --test-force-exit. A
// starved event loop cannot fire node:test's own timeout, so the wall clock is
// the guard that works.
//
//   npm test                          # both lanes
//   npm test -- SongActionsMenu        # only files whose path matches
//   TEST_QUEUE_PARALLEL=6 npm test     # wider parallel lane
//   TEST_QUEUE_MIN_FREE_MB=4096 npm test
//   TEST_QUEUE_VERBOSE=1 npm test      # stream each file's output
//
// The UI_TEST_* spellings from the first version of this runner are still read
// as aliases.
//
// Exit: 0 all files passed, 1 a file failed or a lane refused to run.

import { spawn } from 'node:child_process';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { availableParallelism, freemem } from 'node:os';
import { join, relative } from 'node:path';

const root = process.cwd();
const src = join(root, 'src');
if (!existsSync(src)) {
  console.error(`test-queue: no src/ under ${root} — run this from a package root`);
  process.exit(1);
}

/** First defined value among `names`, so old env names keep working. Invalid
 *  values fall back instead of becoming NaN (which silently creates 0 workers
 *  and can turn a run into a false 0/N pass). */
const envNum = (names, fallback, { min = -Infinity, integer = false } = {}) => {
  for (const name of names) {
    const value = process.env[name];
    if (value === undefined || value === '') continue;
    const n = Number(value);
    if (!Number.isFinite(n) || n < min || (integer && !Number.isInteger(n))) {
      console.error(`test-queue: ignoring invalid ${name}=${JSON.stringify(value)} (using ${fallback})`);
      return fallback;
    }
    return n;
  }
  return fallback;
};
const envFlag = (names) => names.some((name) => process.env[name] === '1');

/** Workers in the parallel lane unless overridden. */
const PARALLEL = Math.max(
  1,
  envNum(['TEST_QUEUE_PARALLEL', 'UI_TEST_PARALLEL'], Math.min(4, Math.max(1, availableParallelism() - 1)),
    { min: 1, integer: true }),
);
/** Headroom a file may start with; below this the lane waits, then refuses. */
const MIN_FREE_MB = envNum(['TEST_QUEUE_MIN_FREE_MB', 'UI_TEST_MIN_FREE_MB'], 2048, { min: 0 });
/** How long to wait for memory to recover before giving up on the run. */
const WAIT_S = envNum(['TEST_QUEUE_MEM_WAIT_S', 'UI_TEST_MEM_WAIT_S'], 120, { min: 0 });
/** Per-file wall clock. A starved event loop cannot fire node:test's own timer. */
const FILE_TIMEOUT_MS = envNum(['TEST_QUEUE_FILE_TIMEOUT_MS', 'UI_TEST_FILE_TIMEOUT_MS'], 180_000,
  { min: 1, integer: true });
/** Per-file V8 heap cap: a runaway dies as one failed file, not as the VM. */
const HEAP_MB = envNum(['TEST_QUEUE_HEAP_MB', 'UI_TEST_HEAP_MB'], 2048, { min: 64, integer: true });
const VERBOSE = envFlag(['TEST_QUEUE_VERBOSE', 'UI_TEST_VERBOSE']);

/** A file opts out of the parallel lane with this marker in its header. */
const NEEDS_MEMORY = /^\s*\/\/.*@needs-memory\b/m;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/**
 * Available host memory in MiB.
 *
 * `/proc/meminfo`'s MemAvailable is the honest number on Linux (it already
 * counts reclaimable page cache), and Linux/WSL is where the outage happened.
 * macOS and Windows have no equivalent; `os.freemem()` is the conservative
 * stand-in.
 */
export function availableMb(read = readFileSync, platform = process.platform, free = freemem) {
  if (platform === 'linux') {
    try {
      const hit = read('/proc/meminfo', 'utf8').match(/^MemAvailable:\s+(\d+) kB/m);
      if (hit) return Math.round(Number(hit[1]) / 1024);
    } catch {
      // Fall through to the portable estimate.
    }
  }
  return Math.round(free() / 1048576);
}

/** Every `*.test.ts` under `dir`, sorted so the lane order is reproducible. */
function testFiles(dir) {
  const out = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    if (entry.name === 'node_modules' || entry.name.startsWith('.')) continue;
    const full = join(dir, entry.name);
    if (entry.isDirectory()) out.push(...testFiles(full));
    else if (entry.name.endsWith('.test.ts')) out.push(full);
  }
  return out.sort();
}

const label = (file) => relative(root, file);

/** True when the file declares that it needs the memory dependency. */
function needsMemory(file) {
  try {
    return NEEDS_MEMORY.test(readFileSync(file, 'utf8'));
  } catch {
    return false;
  }
}

/** Wait until `needed` MiB is free; false when it never recovers in time. */
async function waitForMemory(needed, what) {
  const deadline = Date.now() + WAIT_S * 1000;
  for (;;) {
    const free = availableMb();
    if (free >= needed) return { ok: true, free };
    if (Date.now() >= deadline) return { ok: false, free };
    console.log(`  … waiting for memory before ${what}: ${free} MiB free, ${needed} MiB needed`);
    await sleep(5000);
  }
}

function runFile(file) {
  return new Promise((resolve) => {
    const started = Date.now();
    const child = spawn(
      process.execPath,
      [
        `--max-old-space-size=${HEAP_MB}`,
        '--import',
        'tsx',
        '--test',
        '--test-force-exit',
        '--test-timeout=60000',
        label(file),
      ],
      { cwd: root, stdio: ['ignore', 'pipe', 'pipe'] },
    );
        let output = '';
    const MAX_OUTPUT = 512 * 1024;
    const collect = (chunk) => {
      if (VERBOSE) process.stdout.write(chunk);
      output += chunk;
      // Keep only the tail: a runaway test can print without bound while its
      // heap is capped, and the parent must not grow without bound either.
      if (output.length > MAX_OUTPUT) output = output.slice(output.length - MAX_OUTPUT);
    };
    child.stdout.on('data', collect);
    child.stderr.on('data', collect);

    let settled = false;
    let killer = null;
    const finish = (result) => {
      if (settled) return;
      settled = true;
      if (killer) clearTimeout(killer);
      resolve(result);
    };

    // Wall clock. node:test's per-test timeout lives in the child and a worker
    // stuck in a tight loop never runs it, which is exactly this guard's job.
    killer = setTimeout(() => {
      output += `\n[test-queue] ${label(file)} exceeded ${FILE_TIMEOUT_MS} ms — killed\n`;
      child.kill('SIGKILL');
    }, FILE_TIMEOUT_MS);

    child.on('error', (err) => {
      output += `\n[test-queue] failed to start ${label(file)}: ${err.message}\n`;
      finish({
        code: 1,
        signal: null,
        output,
        seconds: Math.round((Date.now() - started) / 100) / 10,
      });
    });
    child.on('close', (code, signal) => {
      finish({
        code: code ?? (signal ? 1 : 0),
        signal,
        output,
        seconds: Math.round((Date.now() - started) / 100) / 10,
      });
    });
  });
}

const filters = process.argv.slice(2).filter((a) => !a.startsWith('-'));
const all = testFiles(src);
const selected = filters.length
  ? all.filter((f) => filters.some((needle) => label(f).includes(needle)))
  : all;

if (selected.length === 0) {
  console.error(`test-queue: no test files matched ${filters.join(', ') || '(none found)'}`);
  process.exit(1);
}

// ── Lanes ────────────────────────────────────────────────────────────────────
const queued = selected.filter(needsMemory);
const parallel = selected.filter((f) => !queued.includes(f));

console.log(
  `test-queue: ${selected.length} file(s) — ${parallel.length} in parallel ` +
    `(${Math.min(PARALLEL, parallel.length)} worker(s))` +
    (queued.length ? `, ${queued.length} queued on the memory dependency` : '') +
    `; ${MIN_FREE_MB} MiB free required per start (${availableMb()} MiB now)`,
);

const failed = [];
let passed = 0;
let stopped = false;
let done = 0;
const started = Date.now();

function report(file, result) {
  done += 1;
  const tag = `[${done}/${selected.length}]`;
  if (result.code === 0) {
    passed += 1;
    console.log(`${tag} ok    ${result.seconds}s  ${label(file)}`);
  } else {
    failed.push(label(file));
    console.log(`${tag} FAIL  ${result.seconds}s  ${label(file)}`);
    console.log(result.output.trimEnd());
  }
}

/** Start one file, after the memory gate. Returns false when the run must stop. */
async function start(file) {
  const memory = await waitForMemory(MIN_FREE_MB, label(file));
  if (!memory.ok) {
    if (!stopped) {
      stopped = true;
      console.error(
        `\ntest-queue: STOPPED before ${label(file)} — ${memory.free} MiB free, ` +
          `${MIN_FREE_MB} MiB required and no recovery in ${WAIT_S}s.\n` +
          '  Something else on this machine is holding the memory. Close it, then rerun.\n' +
          '  (The run is stopped on purpose: starting now is how the session dies.)',
      );
    }
    return false;
  }
  report(file, await runFile(file));
  return true;
}

/** `count` workers draining `files` from a shared cursor. */
async function drain(files, count) {
  const workers = Number.isFinite(count) ? Math.max(1, Math.trunc(count)) : 1;
  let cursor = 0;
  const worker = async () => {
    for (;;) {
      if (stopped) return;
      const index = cursor++;
      if (index >= files.length) return;
      await start(files[index]);
    }
  };
  await Promise.all(Array.from({ length: Math.min(workers, files.length) }, worker));
}

await drain(parallel, PARALLEL);
// The queued lane is serial by definition: one file at a time, each gated.
for (const file of queued) {
  if (stopped) break;
  await start(file);
}

const seconds = Math.round((Date.now() - started) / 1000);
console.log(
  `\ntest-queue: ${passed}/${selected.length} files passed, ${failed.length} failed in ${seconds}s`,
);
if (failed.length) {
  console.log('failed files:');
  for (const f of failed) console.log(`  ${f}`);
}
if (!stopped && passed + failed.length < selected.length) {
  console.error(`test-queue: internal error: only ${passed + failed.length} of ${selected.length} files ran`);
  process.exit(1);
}
process.exit(failed.length || stopped ? 1 : 0);
