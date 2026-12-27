// training/aceDitPreview.ts — ACE-Step 1.5 DiT checkpoint previews.
//
// The YuE2 rules (yue2JointPreview.ts, aa35d648) on the ACE pipeline: a run
// renders the base model once, every checkpoint the trainer writes at the
// preview cadence, and the adapter the run ships. Take 1 of every point uses
// the run's seed, so the points compare like for like; extra takes draw fresh
// seeds. The prompt is resolved once per run and stored beside the takes, so
// every take sings the same words (heartmulaPreviewSource has the same rule).
//
// One take = the LM plans codes on the base LM (cached per prompt and seed, so
// the takes of one seed differ only by their DiT weights), then one DiT synth
// with the checkpoint as a runtime adapter. Records live in
// <run>/previews/index.json; audio is written before its record commits.

import fs from 'node:fs';
import path from 'node:path';
import { createHash, randomInt, randomUUID } from 'node:crypto';
import { aceClient, type AceRequest } from '../aceClient.js';
import { mapPath } from '../pathMapper.js';
import type { TrainingDatasetRow, TrainingSample } from './types.js';
import { datasetGenerationLyrics } from './yue2JointTrainRunner.js';

export interface AceDitPreviewOptions {
  enabled: boolean;
  /** Optimizer steps between previews. */
  everySteps: number;
  /** Takes per preview point, 1-4. Take 1 uses `seed`; the rest are random. */
  takes: number;
  seconds: number;
  seed: number;
  /** Render alongside training when the card can hold both; otherwise training pauses for each. */
  parallel: boolean;
  /** Render the untrained base once, before the first step. */
  baseline: boolean;
  /** A dataset track whose caption and lyrics are the prompt. */
  previewSampleId?: string;
  caption?: string;
  lyrics?: string;
  /** 'dataset' skips the Lyric Studio generation lookup. */
  lyricsSource?: 'dataset';
}

export const ACE_DIT_PREVIEW_DEFAULTS: AceDitPreviewOptions = {
  enabled: true, everySteps: 200, takes: 1, seconds: 120, seed: 424242, parallel: true, baseline: true,
};

/** Rendering beside the trainer needs the engine (~10 GB) and the trainer's
 *  mirror plus a full-length crop on one card; a 32 GB card holds the trainer
 *  alone at the default crop. Smaller and unknown cards pause instead. */
export const ACE_PARALLEL_PREVIEW_MIN_VRAM_MB = 48 * 1024;

function clampInt(v: unknown, def: number, lo: number, hi: number): number {
  const n = Number(v);
  return Number.isFinite(n) ? Math.min(hi, Math.max(lo, Math.round(n))) : def;
}

/** The request's preview block, defaults filled; undefined when absent or off. */
export function parseAceDitPreviewOptions(raw: unknown): AceDitPreviewOptions | undefined {
  if (!raw || typeof raw !== 'object') return undefined;
  const b = raw as Record<string, unknown>;
  if (b.enabled === false) return undefined;
  const d = ACE_DIT_PREVIEW_DEFAULTS;
  const text = (k: string) => (typeof b[k] === 'string' ? (b[k] as string).trim() : '');
  return {
    enabled: true,
    everySteps: clampInt(b.everySteps, d.everySteps, 1, 1_000_000),
    takes: clampInt(b.takes, d.takes, 1, 4),
    seconds: clampInt(b.seconds, d.seconds, 10, 600),
    seed: clampInt(b.seed, d.seed, 0, 0xffffffff),
    parallel: b.parallel !== false,
    baseline: b.baseline !== false,
    ...(text('previewSampleId') ? { previewSampleId: text('previewSampleId') } : {}),
    ...(text('caption') ? { caption: text('caption') } : {}),
    ...(text('lyrics') ? { lyrics: text('lyrics') } : {}),
    ...(b.lyricsSource === 'dataset' ? { lyricsSource: 'dataset' as const } : {}),
  };
}

// ── prompt ───────────────────────────────────────────────────────────────

export interface AceDitPreviewPrompt {
  caption: string;
  lyrics: string;
  bpm?: number;
  keyscale?: string;
  timesignature?: string;
  /** The dataset track it came from, and where the lyrics came from. */
  track: string | null;
  lyricsFrom: 'override' | 'track' | 'lyric-studio' | 'dataset';
  generationId?: number;
  /** The run's take length and fixed seed, for takes rendered later. */
  seconds: number;
  seed: number;
}

const usable = (samples: TrainingSample[]) => samples.filter(s => !s.excluded && !s.fileMissing);

/** With the trigger the run trained on, placed as preprocess placed it. */
function withTrigger(caption: string, trigger: string, position: string): string {
  if (!trigger || caption.toLowerCase().includes(trigger.toLowerCase())) return caption;
  return position === 'append' ? `${caption}, ${trigger}` : `${trigger}, ${caption}`;
}

/** Caption and lyrics for a run, by YuE2's rules: a chosen track gives both;
 *  otherwise the first sung track gives the caption and the lyrics come from
 *  the override, the newest Lyric Studio generation, or that track. */
export function resolveAceDitPreviewPrompt(
  ds: Pick<TrainingDatasetRow, 'customTag' | 'tagPosition' | 'lyricsSetId' | 'sourceDir'>,
  samples: TrainingSample[], o: AceDitPreviewOptions, sampleId = o.previewSampleId,
): AceDitPreviewPrompt {
  const list = usable(samples);
  const chosen = sampleId ? list.find(s => s.sampleId === sampleId) : undefined;
  if (sampleId && !chosen) throw new Error('The selected preview track is no longer in the dataset. Pick another track.');
  const track = chosen ?? list.find(s => !s.isInstrumental && s.lyrics.trim()) ?? list[0];
  const caption = o.caption || track?.caption || '';
  if (!caption.trim()) throw new Error('The preview needs a caption: the dataset has no captioned track, so give one in the preview settings');
  let lyrics: string, lyricsFrom: AceDitPreviewPrompt['lyricsFrom'], generationId: number | undefined;
  if (o.lyrics) { lyrics = o.lyrics; lyricsFrom = 'override'; }
  else if (chosen) { lyrics = chosen.isInstrumental ? '' : chosen.lyrics; lyricsFrom = 'track'; }
  else {
    const gen = o.lyricsSource === 'dataset' ? undefined : datasetGenerationLyrics(ds);
    if (gen?.lyrics) { lyrics = gen.lyrics; lyricsFrom = 'lyric-studio'; generationId = gen.id; }
    else { lyrics = track && !track.isInstrumental ? track.lyrics : ''; lyricsFrom = 'dataset'; }
  }
  const pinned = chosen ?? (o.caption ? undefined : track);
  return {
    caption: withTrigger(caption, ds.customTag ?? '', String(ds.tagPosition ?? 'prepend')),
    lyrics,
    ...(pinned?.bpm ? { bpm: pinned.bpm } : {}),
    ...(pinned?.key ? { keyscale: pinned.key } : {}),
    ...(pinned?.signature ? { timesignature: pinned.signature } : {}),
    track: track?.relPath ?? null, lyricsFrom, ...(generationId ? { generationId } : {}),
    seconds: o.seconds, seed: o.seed,
  };
}

const promptPath = (runDir: string) => path.join(runDir, 'previews', 'prompt.json');

/** The run's prompt, resolved and saved the first time. */
export function ensureAceDitRunPrompt(runDir: string, make: () => AceDitPreviewPrompt): AceDitPreviewPrompt {
  try { return JSON.parse(fs.readFileSync(promptPath(runDir), 'utf8')) as AceDitPreviewPrompt; } catch { /* first take */ }
  const prompt = make();
  fs.mkdirSync(path.dirname(promptPath(runDir)), { recursive: true });
  fs.writeFileSync(promptPath(runDir), `${JSON.stringify(prompt, null, 2)}\n`, 'utf8');
  return prompt;
}

export function readAceDitRunPrompt(runDir: string): AceDitPreviewPrompt | null {
  try { return JSON.parse(fs.readFileSync(promptPath(runDir), 'utf8')) as AceDitPreviewPrompt; } catch { return null; }
}

// ── catalogue ────────────────────────────────────────────────────────────

export type AceDitPreviewKind = 'base' | 'step' | 'milestone' | 'final';

export interface AceDitPreviewRecord {
  id: string;
  step: number;
  kind: AceDitPreviewKind;
  /** The `milestones/loss_X` folder of a milestone take; its step is 0. */
  milestone?: string;
  seed: number;
  seedKind: 'fixed' | 'random';
  status: 'rendering' | 'done' | 'failed' | 'skipped';
  seconds: number;
  /** The dataset track a "Render more" took its prompt from, when it differs from the run's. */
  alternateTrack?: string;
  /** For a final take: the epoch the shipped adapter was saved at. */
  savedEpoch?: number;
  file?: string;
  error?: string;
  renderMs?: number;
  createdAt: number;
}

const indexPath = (runDir: string) => path.join(runDir, 'previews', 'index.json');
const live = new Set<string>();

function readRecords(runDir: string): AceDitPreviewRecord[] {
  try {
    const v = JSON.parse(fs.readFileSync(indexPath(runDir), 'utf8')) as unknown;
    return Array.isArray(v) ? v.filter((r): r is AceDitPreviewRecord => !!r && typeof r === 'object'
      && typeof r.id === 'string' && Number.isSafeInteger(r.step) && typeof r.status === 'string') : [];
  } catch { return []; }
}

function upsert(runDir: string, record: AceDitPreviewRecord): void {
  const all = [...readRecords(runDir).filter(r => r.id !== record.id), record].slice(-512);
  fs.mkdirSync(path.dirname(indexPath(runDir)), { recursive: true });
  const tmp = `${indexPath(runDir)}.${randomUUID()}.tmp`;
  fs.writeFileSync(tmp, `${JSON.stringify(all, null, 2)}\n`, 'utf8');
  fs.renameSync(tmp, indexPath(runDir));
}

/** Oldest step first; a render this process is not running any more reads as failed. */
export function listAceDitPreviews(runDir: string): AceDitPreviewRecord[] {
  const alive = live.has(path.resolve(runDir));
  return readRecords(runDir)
    .map(r => r.status === 'rendering' && !alive ? { ...r, status: 'failed' as const, error: 'Interrupted before it finished' } : r)
    .sort((a, b) => a.step - b.step || a.createdAt - b.createdAt);
}

/** True when the fixed-seed take of this point already rendered. */
export function aceDitPreviewDone(runDir: string, step: number, kind: AceDitPreviewKind): boolean {
  return readRecords(runDir).some(r => r.step === step && r.kind === kind && r.seedKind === 'fixed' && r.status === 'done');
}

/** The WAV of a done record, or null for any other name or a link out of the run. */
export function aceDitPreviewAudioPath(runDir: string, file: string): string | null {
  if (!/^(?:(?:base|step|final)-[0-9]+|milestone-loss_[0-9]+(?:\.[0-9]+)?)-[a-f0-9]{8}\.wav$/.test(file)) return null;
  if (!readRecords(runDir).some(r => r.status === 'done' && r.file === file)) return null;
  try {
    const dir = fs.realpathSync(path.join(runDir, 'previews'));
    if (dir !== path.join(fs.realpathSync(runDir), 'previews')) return null;
    const real = fs.realpathSync(path.join(dir, file));
    return path.dirname(real) === dir && fs.statSync(real).isFile() ? real : null;
  } catch { return null; }
}

/** The PEFT dir the trainer wrote for a preview at `step`. */
export const aceDitCheckpointDir = (runDir: string, step: number) => path.join(runDir, 'checkpoints', `step-${step}`);

export function aceDitCheckpointSteps(runDir: string): number[] {
  try {
    return fs.readdirSync(path.join(runDir, 'checkpoints'))
      .map(n => /^step-(\d+)$/.exec(n)).filter((m): m is RegExpExecArray => !!m).map(m => Number(m[1]))
      .filter(s => hasAdapterWeights(aceDitCheckpointDir(runDir, s))).sort((a, b) => a - b);
  } catch { return []; }
}

export interface AceDitMilestone {
  /** The folder name, `loss_X`. */
  id: string;
  loss: number;
  /** From the run's log; null when it doesn't list this one. */
  epoch: number | null;
}

/** The run's `milestones/loss_X` folders, highest loss (earliest) first. Read off
 *  the folder: the log's paths go stale when the run is moved. */
export function aceDitMilestones(runDir: string): AceDitMilestone[] {
  let names: string[];
  try { names = fs.readdirSync(path.join(runDir, 'milestones')); } catch { return []; }
  let logged: Array<{ loss?: unknown; epoch?: unknown }> = [];
  try {
    const v = (JSON.parse(fs.readFileSync(path.join(runDir, 'dit_train_log.json'), 'utf8')) as { milestones?: unknown }).milestones;
    if (Array.isArray(v)) logged = v.filter(m => !!m && typeof m === 'object');
  } catch { /* no log, no epochs */ }
  return names.flatMap(id => {
    const m = /^loss_(\d+(?:\.\d+)?)$/.exec(id);
    if (!m || !hasAdapterWeights(path.join(runDir, 'milestones', id))) return [];
    const loss = Number(m[1]);
    const epoch = Number(logged.find(l => Math.abs(Number(l.loss) - loss) < 1e-9)?.epoch);
    return [{ id, loss, epoch: epoch > 0 ? epoch : null }];
  }).sort((a, b) => b.loss - a.loss);
}

/** The adapter dir of a milestone, only for an id that is one of the run's folders. */
export const aceDitMilestoneDir = (runDir: string, id: unknown): string | null =>
  aceDitMilestones(runDir).some(m => m.id === id) ? path.join(runDir, 'milestones', id as string) : null;

const hasAdapterWeights = (dir: string) =>
  fs.existsSync(path.join(dir, 'adapter_model.safetensors')) || fs.existsSync(path.join(dir, 'lokr_weights.safetensors'));

// ── render ───────────────────────────────────────────────────────────────

const RENDER_TIMEOUT_MS = 20 * 60_000;

async function awaitJob(id: string, what: string, signal?: AbortSignal): Promise<void> {
  const deadline = Date.now() + RENDER_TIMEOUT_MS;
  for (;;) {
    if (signal?.aborted) { await aceClient.cancelJob(id).catch(() => {}); throw new Error('Cancelled'); }
    if (Date.now() > deadline) { await aceClient.cancelJob(id).catch(() => {}); throw new Error(`${what} took longer than 20 minutes`); }
    const st = await aceClient.pollJob(id);
    if (st.status === 'done') return;
    if (st.status === 'failed' || st.status === 'cancelled') throw new Error(`${what} ${st.status}; see the engine log`);
    await new Promise(r => setTimeout(r, 500));
  }
}

/** The LM's plan for a prompt and seed on the base LM, cached in the run so
 *  every checkpoint of that seed renders the same codes. */
async function planCodes(runDir: string, prompt: AceDitPreviewPrompt, seconds: number, seed: number, signal?: AbortSignal): Promise<AceRequest> {
  const key = createHash('sha1').update(JSON.stringify([prompt.caption, prompt.lyrics, prompt.bpm, prompt.keyscale, prompt.timesignature, seconds, seed])).digest('hex').slice(0, 16);
  const file = path.join(runDir, 'previews', `lm-${key}.json`);
  try { return JSON.parse(fs.readFileSync(file, 'utf8')) as AceRequest; } catch { /* plan it */ }
  const req: AceRequest = {
    caption: prompt.caption, lyrics: prompt.lyrics, duration: seconds, vocal_language: 'en',
    ...(prompt.bpm ? { bpm: prompt.bpm } : {}), ...(prompt.keyscale ? { keyscale: prompt.keyscale } : {}),
    ...(prompt.timesignature ? { timesignature: prompt.timesignature } : {}),
    seed, lm_seed: seed, lm_batch_size: 1, lm_temperature: 0.85, lm_top_p: 0.9, lm_cfg_scale: 2,
    use_cot_caption: true, task_type: 'text2music',
  };
  const id = await aceClient.submitLm(req);
  await awaitJob(id, 'The preview plan', signal);
  const res = await aceClient.getJobResult(id);
  const out = (await res.json()) as AceRequest[];
  if (!Array.isArray(out) || !out[0]?.audio_codes) throw new Error('The LM returned no codes for the preview');
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, JSON.stringify(out[0]), 'utf8');
  return out[0];
}

export interface AceDitPreviewInput {
  runDir: string;
  step: number;
  kind: AceDitPreviewKind;
  milestone?: string;
  /** The DiT the run trained on (name or path), so a take never renders on another base. */
  ditModel: string;
  /** Adapter dir; null for the base model. */
  adapterDir: string | null;
  prompt: AceDitPreviewPrompt;
  seconds: number;
  seeds: Array<{ seed: number; kind: 'fixed' | 'random' }>;
  alternateTrack?: string;
  savedEpoch?: number;
  signal?: AbortSignal;
}

/** Seeds for a point: take 1 is the run's seed, the rest random. */
export function aceDitPreviewSeeds(seed: number, takes: number): AceDitPreviewInput['seeds'] {
  return Array.from({ length: Math.max(1, takes) }, (_, i) => i === 0
    ? { seed, kind: 'fixed' as const } : { seed: randomInt(0, 0x7fffffff), kind: 'random' as const });
}

/** Render one point's takes. A failed take is recorded and returned, never thrown. */
export async function renderAceDitPreview(input: AceDitPreviewInput): Promise<AceDitPreviewRecord[]> {
  const key = path.resolve(input.runDir);
  live.add(key);
  const out: AceDitPreviewRecord[] = [];
  try {
    for (const s of input.seeds) {
      const started = Date.now();
      let rec: AceDitPreviewRecord = {
        id: randomUUID(), step: input.step, kind: input.kind, ...(input.milestone ? { milestone: input.milestone } : {}), seed: s.seed, seedKind: s.kind, status: 'rendering',
        seconds: input.seconds, ...(input.alternateTrack ? { alternateTrack: input.alternateTrack } : {}),
        ...(input.savedEpoch ? { savedEpoch: input.savedEpoch } : {}), createdAt: started,
      };
      // A retry replaces an earlier failed take of the same point and seed kind.
      for (const r of readRecords(input.runDir)) {
        if (r.step === input.step && r.kind === input.kind && r.milestone === input.milestone && r.seedKind === s.kind && s.kind === 'fixed' && r.status !== 'done' && !input.alternateTrack) {
          rec = { ...rec, id: r.id };
        }
      }
      upsert(input.runDir, rec);
      try {
        if (input.signal?.aborted) throw new Error('Cancelled');
        if (input.adapterDir && !hasAdapterWeights(input.adapterDir)) throw new Error(`No adapter was saved at ${input.milestone ?? `step ${input.step}`}`);
        const plan = await planCodes(input.runDir, input.prompt, input.seconds, s.seed, input.signal);
        const req: AceRequest = {
          caption: plan.caption || input.prompt.caption, lyrics: plan.lyrics ?? input.prompt.lyrics, vocal_language: 'en',
          duration: plan.duration || input.seconds, audio_codes: plan.audio_codes,
          ...(plan.bpm ? { bpm: plan.bpm } : {}), ...(plan.keyscale ? { keyscale: plan.keyscale } : {}),
          ...(plan.timesignature ? { timesignature: plan.timesignature } : {}),
          seed: s.seed, task_type: 'text2music', synth_model: input.ditModel,
          ...(input.adapterDir ? { adapter: mapPath(input.adapterDir), adapter_scale: 1, adapter_mode: 'runtime' } : {}),
        };
        const id = await aceClient.submitSynth(req, 'wav16');
        await awaitJob(id, 'The preview render', input.signal);
        const res = await aceClient.getJobResult(id);
        if (!res.ok) throw new Error(`Preview audio HTTP ${res.status}`);
        const wav = Buffer.from(await res.arrayBuffer());
        if (wav.length < 44 || wav.toString('ascii', 0, 4) !== 'RIFF') throw new Error('The engine returned no WAV');
        const file = `${input.kind}-${input.milestone ?? input.step}-${randomUUID().replace(/-/g, '').slice(0, 8)}.wav`;
        fs.mkdirSync(path.join(input.runDir, 'previews'), { recursive: true });
        fs.writeFileSync(path.join(input.runDir, 'previews', file), wav, { flag: 'wx' });
        rec = { ...rec, status: 'done', file, renderMs: Date.now() - started };
      } catch (err: any) {
        const cancelled = !!input.signal?.aborted;
        rec = { ...rec, status: cancelled ? 'skipped' : 'failed', error: cancelled ? 'Cancelled' : err?.message || String(err) };
      }
      upsert(input.runDir, rec);
      out.push(rec);
      if (input.signal?.aborted) break;
    }
  } finally { live.delete(key); }
  return out;
}
