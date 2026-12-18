// logger.ts — File-based logging system
//
// Mirrors the hot-step-9000 logging architecture:
//   logs/<session-timestamp>/
//     ├── node_console.log       — all console output (mirrored transparently)
//     ├── ace_engine.log         — ace-server stdout/stderr
//     ├── generations/
//     │   └── gen_<jobId>_<type>.log  — per-generation logs
//     └── training/
//         └── <kind>_<jobId>.log      — per-training-job logs, written live

import fs from 'fs';
import path from 'path';
import { pushLog } from '../routes/logs.js';
import { LOGS_DIR } from '../config.js';

/** Current session log directory (null if not initialized) */
let sessionDir: string | null = null;
let generationsDir: string | null = null;
let consoleLogStream: fs.WriteStream | null = null;
let engineLogStream: fs.WriteStream | null = null;
/** stdout/stderr are wrapped once per process; a later initLogger reuses the
 *  wrapper instead of stacking a second one that writes every line twice. */
let stdioHooked = false;

/** Per-generation log buffers: jobId → lines[] */
const generationBuffers = new Map<string, string[]>();

function timestamp(): string {
  const d = new Date();
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}_${pad(d.getHours())}-${pad(d.getMinutes())}-${pad(d.getSeconds())}`;
}

function isoTimestamp(): string {
  const d = new Date();
  const pad = (n: number) => String(n).padStart(2, '0');
  const offsetMinutes = -d.getTimezoneOffset();
  const sign = offsetMinutes >= 0 ? '+' : '-';
  const offset = Math.abs(offsetMinutes);
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}.${String(d.getMilliseconds()).padStart(3, '0')}${sign}${pad(Math.floor(offset / 60))}:${pad(offset % 60)}`;
}

/** How many session folders `logs/` keeps. One per server start, so an
 *  unbounded folder is thousands of directories for a long-lived install. */
export const KEEP_SESSIONS = 20;

/** Session folders are `YYYY-MM-DD_HH-MM-SS`; anything else is not ours. */
const SESSION_DIR = /^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$/;

/**
 * Delete all but the newest `keep` session folders under `logsRoot`.
 * Exported for its test; `initLogger` calls it on every start. Never throws —
 * retention must not stop the server from booting.
 */
export function pruneSessions(logsRoot: string, keep = KEEP_SESSIONS): string[] {
  let names: string[];
  try {
    names = fs
      .readdirSync(logsRoot, { withFileTypes: true })
      .filter((e) => e.isDirectory() && SESSION_DIR.test(e.name))
      .map((e) => e.name)
      .sort();
  } catch {
    return [];
  }
  const doomed = names.slice(0, Math.max(0, names.length - keep));
  for (const name of doomed) {
    try {
      fs.rmSync(path.join(logsRoot, name), { recursive: true, force: true });
    } catch {
      // A session held open by another process is skipped, not fatal.
    }
  }
  return doomed;
}

/**
 * Initialize the logging system. Call once at server startup, before any
 * console output you care about.
 */
export function initLogger(): string {
  const logsRoot = LOGS_DIR;
  if (!fs.existsSync(logsRoot)) {
    fs.mkdirSync(logsRoot, { recursive: true });
  }

  sessionDir = path.join(logsRoot, timestamp());
  fs.mkdirSync(sessionDir, { recursive: true });
  pruneSessions(logsRoot);

  generationsDir = path.join(sessionDir, 'generations');
  fs.mkdirSync(generationsDir, { recursive: true });

  // Open console log stream
  const consoleLogPath = path.join(sessionDir, 'node_console.log');
  consoleLogStream = fs.createWriteStream(consoleLogPath, { flags: 'a' });
  consoleLogStream.on('error', () => { /* logging must not crash the server */ });

  // Open engine log stream
  const engineLogPath = path.join(sessionDir, 'ace_engine.log');
  engineLogStream = fs.createWriteStream(engineLogPath, { flags: 'a' });
  engineLogStream.on('error', () => { /* logging must not crash the server */ });

  // Hook stdout/stderr to mirror transparently (same pattern as hot-step-9000)
  if (!stdioHooked) {
    stdioHooked = true;
    const originalStdoutWrite = process.stdout.write.bind(process.stdout);
    const originalStderrWrite = process.stderr.write.bind(process.stderr);

    (process.stdout as any).write = (chunk: any, encoding?: any, callback?: any) => {
      try { consoleLogStream?.write(chunk); } catch { /* ignore */ }
      return originalStdoutWrite(chunk, encoding, callback);
    };

    (process.stderr as any).write = (chunk: any, encoding?: any, callback?: any) => {
      try { consoleLogStream?.write(chunk); } catch { /* ignore */ }
      return originalStderrWrite(chunk, encoding, callback);
    };
  }

  consoleLogStream.write(`[Logger] Session started at ${isoTimestamp()}\n`);
  consoleLogStream.write(`[Logger] Log directory: ${sessionDir}\n`);

  return sessionDir;
}

/**
 * Write a line to the ace-engine log file.
 * Call this from the ace-server child process stdout/stderr handlers.
 */
export function logEngine(line: string, file = 'ace_engine.log'): void {
  if (!engineLogStream || !sessionDir) return;
  // Secondary engine workers (engineWorkers.ts) each write their own file.
  let stream = engineLogStream;
  if (file !== 'ace_engine.log') {
    let own = workerLogStreams.get(file);
    if (!own) {
      own = fs.createWriteStream(path.join(sessionDir, file), { flags: 'a' });
      own.on('error', () => { /* a full disk must not kill the engine feed */ });
      workerLogStreams.set(file, own);
    }
    stream = own;
  }
  try {
    stream.write(line.endsWith('\n') ? line : line + '\n');
  } catch { /* ignore */ }
}

/** Engine log streams of secondary workers: file name → stream. */
const workerLogStreams = new Map<string, fs.WriteStream>();

/** Per-training-job log files: jobId → stream, opened on the first line. */
const trainingStreams = new Map<string, fs.WriteStream>();

/**
 * Append a line to logs/<session>/training/<kind>_<jobId>.log. Training runs
 * last hours, so this writes as it goes rather than buffering like the
 * generation logs. A no-op before initLogger (tests).
 */
export function logTraining(jobId: string, kind: string, line: string): void {
  if (!sessionDir) return;
  let stream = trainingStreams.get(jobId);
  if (!stream) {
    try {
      const dir = path.join(sessionDir, 'training');
      fs.mkdirSync(dir, { recursive: true });
      stream = fs.createWriteStream(path.join(dir, `${kind}_${jobId}.log`), { flags: 'a' });
      stream.on('error', () => { /* a full disk must not kill a run */ });
      trainingStreams.set(jobId, stream);
    } catch { return; }
  }
  stream.write(`${isoTimestamp()} | ${line}\n`);
}

/** Close a training job's log file. A later line reopens it in append mode. */
export function closeTrainingLog(jobId: string): void {
  trainingStreams.get(jobId)?.end();
  trainingStreams.delete(jobId);
}

/**
 * Start capturing log lines for a specific generation job.
 * Returns the job's log file path.
 */
export function startGenerationLog(jobId: string, taskType: string = 'text2music'): string | null {
  if (!generationsDir) return null;

  generationBuffers.set(jobId, []);

  const header = [
    `${isoTimestamp()} | INFO    | ============================================================`,
    `${isoTimestamp()} | INFO    | GENERATION STARTED: Job ${jobId}`,
    `${isoTimestamp()} | INFO    | Task Type: ${taskType}`,
  ];
  generationBuffers.get(jobId)!.push(...header);

  return path.join(generationsDir, `gen_${jobId}_${taskType}.log`);
}

/**
 * Append a line to a generation's log buffer.
 */
export function logGeneration(jobId: string, level: 'INFO' | 'DEBUG' | 'WARNING' | 'ERROR', message: string): void {
  const buf = generationBuffers.get(jobId);
  const line = `${isoTimestamp()} | ${level.padEnd(7)} | ${message}`;
  if (buf) buf.push(line);
  // Push to terminal SSE stream
  pushLog(`[Gen:${jobId.substring(0, 8)}] ${message}`, 'server');
}

/**
 * Log a full params object (JSON pretty-printed) to a generation log.
 */
export function logGenerationParams(jobId: string, params: Record<string, any>): void {
  const buf = generationBuffers.get(jobId);
  if (!buf) return;
  buf.push(`${isoTimestamp()} | INFO    | Parameters:`);
  const json = JSON.stringify(params, null, 2);
  for (const line of json.split('\n')) {
    buf.push(`${isoTimestamp()} | INFO    | ${line}`);
  }
  buf.push(`${isoTimestamp()} | INFO    | ============================================================`);
}

/**
 * Finalize and flush a generation log to disk.
 * Call when a generation completes or fails.
 */
export function finishGenerationLog(jobId: string, taskType: string = 'text2music'): void {
  if (!generationsDir) return;

  const buf = generationBuffers.get(jobId);
  if (!buf) return;

  buf.push(`${isoTimestamp()} | INFO    | GENERATION COMPLETED.`);

  const logPath = path.join(generationsDir, `gen_${jobId}_${taskType}.log`);
  try {
    fs.writeFileSync(logPath, buf.join('\n') + '\n');
    console.log(`[Logger] Generation log saved: ${path.relative(path.dirname(LOGS_DIR), logPath)}`);
  } catch (e) {
    console.error(`[Logger] Failed to write generation log: ${e}`);
  }

  generationBuffers.delete(jobId);
}

/**
 * Finalize a generation log as failed.
 */
export function failGenerationLog(jobId: string, error: string, taskType: string = 'text2music'): void {
  if (!generationsDir) return;

  const buf = generationBuffers.get(jobId);
  if (!buf) return;

  buf.push(`${isoTimestamp()} | ERROR   | GENERATION FAILED: ${error}`);

  const logPath = path.join(generationsDir, `gen_${jobId}_${taskType}.log`);
  try {
    fs.writeFileSync(logPath, buf.join('\n') + '\n');
    console.log(`[Logger] Generation log (failed) saved: ${path.relative(path.dirname(LOGS_DIR), logPath)}`);
  } catch (e) {
    console.error(`[Logger] Failed to write generation log: ${e}`);
  }

  generationBuffers.delete(jobId);
}

/**
 * Get the current session log directory, or null if not initialized.
 */
export function getSessionDir(): string | null {
  return sessionDir;
}

/**
 * Close all log streams. Call during shutdown.
 */
export function closeLogger(): void {
  const end = (stream: fs.WriteStream | null | undefined) => {
    try { stream?.end(); } catch { /* ignore */ }
  };
  end(consoleLogStream);
  end(engineLogStream);
  for (const stream of workerLogStreams.values()) end(stream);
  for (const stream of trainingStreams.values()) end(stream);
  workerLogStreams.clear();
  trainingStreams.clear();
  generationBuffers.clear();
  consoleLogStream = null;
  engineLogStream = null;
  sessionDir = null;
  generationsDir = null;
}
