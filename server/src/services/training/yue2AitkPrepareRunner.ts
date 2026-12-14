// CPU-only bridge from the existing HOT-Step YuE2 cache stages to the native
// AITK schema-1 dataset. This is deliberately a separate job kind: it must not
// stop ace-server, claim a GPU, or fall through to a Legacy training stage.

import fs from 'fs';
import path from 'path';
import { execFile, spawn } from 'child_process';
import { promisify } from 'util';
import readline from 'readline';
import { withFfmpegOnPath } from '../../config.js';
import { aceTrainExe } from './aceTrain.js';
import { emitProgress, finishJob, isCancelled, pushEvent, trainerLine, type TrainingJob } from './labelingQueue.js';
import { log } from './yue2TrainRunner.js';
import { FIXED_RECIPE_CAPTION_GRAMMAR, prepareFixedRecipeCaption } from './fixedRecipeCaption.js';
import { randomUUID } from 'crypto';
import { YUE2_MANIFEST_MAX_BYTES, YUE2_MANIFEST_LIMIT_ERROR, assertYue2ManifestSize, serializeYue2Manifest } from './yue2ManifestLimit.js';
import { refreshYue2StagedSidecars } from './yue2AudioStaging.js';

export type AitkPrepareModelName = 'vae' | 'semantic' | 'sheetsage';

export interface ResolvedYue2AitkPrepareOptions {
  legacyManifest: string;
  checkpoint: string;
  tokenizer: string;
  output: string;
  models: Record<AitkPrepareModelName, string>;
  lyricTiming?: boolean;
  trigger?: string;
  captionGrammar?: 'fixed-recipe';
}

export function fixedRecipeLegacyManifest(text: string, trigger = ''): string {
  const manifest = JSON.parse(text) as { sources?: Array<Record<string, unknown>>; caption_format?: string };
  if (!Array.isArray(manifest.sources)) throw new Error('Fixed-recipe caption preparation needs legacy manifest sources');
  for (const source of manifest.sources) {
    const caption = String(source.caption ?? '');
    const lyrics = String(source.lyrics ?? '');
    const cleaned = prepareFixedRecipeCaption(caption, lyrics, trigger);
    source.caption = cleaned.style;
    source.lyrics = cleaned.lyrics;
  }
  manifest.caption_format = 'ace-sidecar';
  return serializeYue2Manifest(manifest);
}

/** Parse the CLI-shaped repeatable `--model name=path` request field. */
export function parseYue2AitkModelArgs(value: unknown): Record<AitkPrepareModelName, string> | null {
  const entries = Array.isArray(value) ? value : (typeof value === 'string' ? [value] : []);
  const out: Partial<Record<AitkPrepareModelName, string>> = {};
  for (const item of entries) {
    if (typeof item !== 'string') return null;
    const split = item.indexOf('=');
    if (split <= 0) return null;
    const name = item.slice(0, split).trim() as AitkPrepareModelName;
    const file = item.slice(split + 1).trim();
    if (!MODEL_NAMES.includes(name) || !file || out[name]) return null;
    out[name] = file;
  }
  return MODEL_NAMES.every(name => !!out[name]) ? out as Record<AitkPrepareModelName, string> : null;
}

export function parseYue2AitkModels(value: unknown, repeatable: unknown): Record<AitkPrepareModelName, string> | null {
  if (value && typeof value === 'object' && !Array.isArray(value)) {
    const object = value as Record<string, unknown>;
    const out: Partial<Record<AitkPrepareModelName, string>> = {};
    for (const name of MODEL_NAMES) {
      if (typeof object[name] !== 'string' || !(object[name] as string).trim()) return null;
      out[name] = (object[name] as string).trim();
    }
    if (Object.keys(object).some(name => !MODEL_NAMES.includes(name as AitkPrepareModelName))) return null;
    return out as Record<AitkPrepareModelName, string>;
  }
  return parseYue2AitkModelArgs(repeatable ?? value);
}

const MODEL_NAMES: readonly AitkPrepareModelName[] = ['vae', 'semantic', 'sheetsage'];
function regularFile(file: string, label: string, maxBytes?: number): string | null {
  if (!file) return `${label} is required`;
  try {
    const st = fs.statSync(file);
    if (!st.isFile()) return `${label} is not a regular file: ${file}`;
    if (st.size <= 0) return `${label} is empty: ${file}`;
    if (maxBytes !== undefined && st.size > maxBytes) return YUE2_MANIFEST_LIMIT_ERROR;
  } catch { return `${label} is missing: ${file}`; }
  return null;
}

function fileOrDirectory(file: string, label: string): string | null {
  if (!file) return `${label} is required`;
  try {
    const st = fs.statSync(file);
    if (!st.isFile() && !st.isDirectory()) return `${label} is not a file or directory: ${file}`;
  } catch { return `${label} is missing: ${file}`; }
  return null;
}

export function buildYue2AitkPrepareArgs(o: ResolvedYue2AitkPrepareOptions): string[] {
  const args = [
    'yue2-prepare-aitk', '--legacy-manifest', o.legacyManifest,
    '--checkpoint', o.checkpoint, '--tokenizer', o.tokenizer, '--output', o.output,
  ];
  for (const name of MODEL_NAMES) args.push('--model', `${name}=${o.models[name]}`);
  args.push('--lyric-timing', o.lyricTiming === false ? '0' : '1');
  // Fixed recipe prefixes the source caption in TS; native injection adds a wrapper.
  if (o.trigger) args.push(o.captionGrammar === 'fixed-recipe' ? '--caption-dropout-trigger' : '--trigger', o.trigger);
  return args;
}

export function validateYue2AitkPrepareOptions(o: ResolvedYue2AitkPrepareOptions): string | null {
  if (o.trigger !== undefined && (!o.trigger.trim() || o.trigger.length > 128 || /[\r\n\0]/.test(o.trigger))) return 'trigger must be a nonempty single-line phrase of at most 128 characters';
  const manifestError = regularFile(o.legacyManifest, 'legacy manifest', YUE2_MANIFEST_MAX_BYTES);
  if (manifestError) return manifestError;
  if (o.captionGrammar === 'fixed-recipe' && o.lyricTiming !== false) return 'Fixed recipe preparation needs lyric timing off.';
  const checkpointError = regularFile(o.checkpoint, 'raw ConvRot checkpoint');
  if (checkpointError) return checkpointError;
  const tokenizerError = fileOrDirectory(o.tokenizer, 'tokenizer');
  if (tokenizerError) return tokenizerError;
  if (!o.output) return 'output directory is required';
  if (fs.existsSync(o.output)) return `output directory already exists; choose a new directory: ${o.output}`;
  if (!fs.existsSync(path.dirname(o.output)) || !fs.statSync(path.dirname(o.output)).isDirectory()) return `output parent directory is missing: ${path.dirname(o.output)}`;
  const names = Object.keys(o.models).sort();
  if (names.length !== MODEL_NAMES.length || names.some(name => !MODEL_NAMES.includes(name as AitkPrepareModelName))) {
    return 'models must contain exactly vae, semantic, and sheetsage';
  }
  for (const name of MODEL_NAMES) {
    const error = regularFile(o.models[name], `${name} model`);
    if (error) return error;
  }
  return null;
}

function parseProgress(job: TrainingJob, line: string): void {
  try {
    const event = JSON.parse(line) as Record<string, unknown>;
    if (typeof event.stage === 'string') job.phase = event.stage;
    if (typeof event.done === 'number' && Number.isFinite(event.done)) job.done = Math.max(0, Math.min(1, Math.trunc(event.done)));
    if (typeof event.total === 'number' && Number.isFinite(event.total)) job.total = Math.max(1, Math.trunc(event.total));
    emitProgress(job);
  } catch {
    log(job, 'info', line);
  }
}

/** True when the cut manifest's captions no longer match the dataset's
 *  `.yue2.txt` sidecars: cut in another caption mode, or captioned again since.
 *  Preparation imports captions from this manifest verbatim, so a stale cut
 *  trains on ACE captions while the sidecars sit unread beside the audio. */
export function yue2CaptionsStale(manifestPath: string): boolean {
  assertYue2ManifestSize(fs.statSync(manifestPath).size);
  refreshYue2StagedSidecars(manifestPath);
  const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8')) as { caption_mode?: unknown; sources?: Array<{ source?: unknown; caption?: unknown }> };
  const norm = (text: string) => text.replace(/\s+/g, ' ').trim();
  let sidecars = 0;
  for (const source of manifest.sources ?? []) {
    if (typeof source.source !== 'string') continue;
    let text = '';
    try { text = norm(fs.readFileSync(source.source.replace(/\.[^./\\]+$/, '') + '.yue2.txt', 'utf8')); } catch { continue; }
    if (!text) continue;
    ++sidecars;
    if (text !== norm(String(source.caption ?? ''))) return true;
  }
  return sidecars > 0 && manifest.caption_mode !== 'yue2';
}

/** Re-read the sidecars into a stale manifest. Captions only: no audio is
 *  decoded and latents, codes, lead sheets and timings are carried through. */
export async function refreshYue2ManifestCaptions(job: TrainingJob, manifestPath: string,
  runRefresh = async () => {
    const exe = aceTrainExe();
    if (!exe) throw new Error('ace-train is not in this build — rebuild the engine');
    log(job, 'info', 'The latent cache holds out-of-date captions; re-reading the .yue2.txt sidecars (no audio is re-encoded).');
    await promisify(execFile)(exe, ['yue2-preprocess', '--captions-only', '--caption-mode', 'yue2', '--out', path.dirname(manifestPath)],
      { windowsHide: true, env: { ...process.env, CUDA_VISIBLE_DEVICES: '' } });
  }): Promise<void> {
  if (!yue2CaptionsStale(manifestPath)) return;
  await runRefresh();
  assertYue2ManifestSize(fs.statSync(manifestPath).size);
}

export async function runYue2AitkPrepareJob(job: TrainingJob, inlineOptions?: ResolvedYue2AitkPrepareOptions): Promise<void> {
  const opts = inlineOptions ?? job.opts as ResolvedYue2AitkPrepareOptions | undefined;
  const validation = opts ? validateYue2AitkPrepareOptions(opts) : 'job is missing joint-training preparation options';
  if (validation) { finishJob(job, 'failed', validation); return; }
  const o = opts!;
  const exe = aceTrainExe();
  if (!exe) { finishJob(job, 'failed', 'ace-train is not in this build — rebuild the engine'); return; }
  try { await refreshYue2ManifestCaptions(job, o.legacyManifest); }
  catch (err) { finishJob(job, 'failed', `Caption refresh failed: ${err instanceof Error ? err.message : String(err)}`); return; }

  job.status = 'running';
  job.startedAt = Date.now();
  job.phase = 'preparing';
  job.total = 1;
  emitProgress(job);
  let temporaryManifest: string | undefined;
  if (o.captionGrammar === 'fixed-recipe') {
    try {
      temporaryManifest = path.join(path.dirname(o.legacyManifest), `.fixed-recipe-caption-${randomUUID()}.json`);
      fs.writeFileSync(temporaryManifest, fixedRecipeLegacyManifest(fs.readFileSync(o.legacyManifest, 'utf8'), o.trigger));
    } catch (err) {
      if (temporaryManifest) fs.rmSync(temporaryManifest, { force: true });
      finishJob(job, 'failed', `Fixed-recipe caption preparation failed: ${err instanceof Error ? err.message : String(err)}`);
      return;
    }
  }
  const args = buildYue2AitkPrepareArgs(temporaryManifest ? { ...o, legacyManifest: temporaryManifest } : o);
  pushEvent(job, { type: 'log', level: 'info', message: `Starting CPU-only preparation: ${exe} ${args[0]}`, ts: Date.now() });

  const child = spawn(exe, args, {
    windowsHide: true,
    env: withFfmpegOnPath({ ...process.env, CUDA_VISIBLE_DEVICES: '' }),
  });
  job.child = child;
  const tail: string[] = [];
  const handle = (line: string): void => {
    const trimmed = line.trim();
    if (!trimmed) return;
    trainerLine(job, trimmed);
    tail.push(trimmed);
    if (tail.length > 20) tail.shift();
    parseProgress(job, trimmed);
  };
  const rlErr = readline.createInterface({ input: child.stderr! });
  const rlOut = readline.createInterface({ input: child.stdout! });
  rlErr.on('line', handle); rlOut.on('line', handle);
  try {
    const code = await new Promise<number | null>((resolve, reject) => {
      child.on('error', reject);
      child.on('close', (value, signal) => resolve(signal ? null : value));
    });
    if (isCancelled(job)) return;
    if (code !== 0) throw new Error(`yue2-prepare-aitk exited with code ${code === null ? 'null (killed)' : code}${tail.length ? `: ${tail.slice(-3).join(' | ')}` : ''}`);
    const manifest = path.join(o.output, 'dataset.json');
    const error = regularFile(manifest, 'prepared dataset manifest', YUE2_MANIFEST_MAX_BYTES);
    if (error) throw new Error(`Preparation finished without a valid output: ${error}`);
    const value = JSON.parse(fs.readFileSync(manifest, 'utf8')) as Record<string, unknown>;
    if (value.schema_version !== 1 || !Array.isArray(value.items)) throw new Error('Preparation wrote an invalid schema-1 dataset manifest');
    if (o.captionGrammar === 'fixed-recipe') {
      value.caption_grammar = FIXED_RECIPE_CAPTION_GRAMMAR;
      // The captions already open with the trigger (fixedRecipeLegacyManifest),
      // so the engine stamps it into each export with the bare template.
      const trigger = o.trigger?.trim().normalize('NFC');
      if (trigger) { value.trigger = trigger; value.style_template = 'bare'; }
      fs.writeFileSync(manifest, serializeYue2Manifest(value));
    }
    job.done = 1; emitProgress(job);
    if (!inlineOptions) { job.phase = 'done'; finishJob(job, 'done'); }
  } catch (err: unknown) {
    if (!isCancelled(job)) finishJob(job, 'failed', err instanceof Error ? err.message : String(err));
  } finally {
    try { rlErr.close(); } catch { /* already closed */ }
    try { rlOut.close(); } catch { /* already closed */ }
    job.child = undefined;
    if (temporaryManifest) try { fs.rmSync(temporaryManifest, { force: true }); } catch { /* best effort */ }
  }
}
