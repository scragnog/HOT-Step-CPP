// YuE2 checkpoint preview catalogue and request validation (plan 27).
// Rendering is intentionally injected by the joint runner: this module only
// owns bounded, durable metadata and safe file resolution.
import { removeSync } from '../fsRemove.js';
import fs from 'fs';
import path from 'path';
import { randomInt, randomUUID } from 'crypto';
import { execFile } from 'child_process';
import { promisify } from 'util';

import type { TrainingSample, Yue2JointPreviewOptions } from './types.js';
import { readYue2StagedSources, selectYue2Audio } from './yue2AudioStaging.js';
import { prepareFixedRecipeCaption } from './fixedRecipeCaption.js';
import { yue2LmTypeOfCheckpoint } from './yue2Train.js';
import { readSafetensorsMeta } from './yue2Runs.js';
import { applyYue2StyleTemplate } from '../backends/yue2/style.js';
import { aceClient } from '../aceClient.js';
import { runOnGpuLane } from '../generation/gpuLane.js';
import { getFFmpegPath } from '../../config.js';
import { yue2PersistedSelection, type Yue2PersistedSelection } from '../backends/yue2/index.js';
import { yue2LmOverrides } from '../backends/yue2/generate.js';
import { yue2SelectModel, yue2Synth, yue2Warm, yue2Unload, yue2FinalDetail, splitMultipartMixed, isYue2VaeVariant, type Yue2Selection } from '../backends/yue2/client.js';
import { classifyYue2Score, yue2PlanUsable, yue2PickPlan, yue2StyleNormsForRun, type Yue2ScoreLegibility } from '../backends/yue2/scoreHealth.js';

export const YUE2_JOINT_PREVIEW_DEFAULTS: Yue2JointPreviewOptions = {
  enabled: false, everySteps: 0, seconds: 90, seed: 424242, arScale: 0.6,
  previewMaxFrames: 2250, baseline: false, control: false,
};

export interface Yue2JointPreviewRecord {
  id: string;
  step: number;
  kind: 'artist' | 'baseline' | 'control';
  status: 'rendering' | 'done' | 'failed';
  file?: string;
  error?: string;
  seconds: number;
  seed: number;
  previewMaxFrames: number;
  caption?: string;
  lyrics?: string;
  alternateTrack?: string;
  endReason?: string;
  stageEndReasons?: Record<string, string>;
  /** Render-free planner health: the preview's own lead sheet, classified.
   *  This is where AR over-training shows first (looping sections, no vocal),
   *  so a run can be judged checkpoint by checkpoint without listening. */
  score?: { verdict: string; reason: string; bars: number; vocalShare: number; sections: string[];
    /** Legibility flags (worst first) and the counts behind them — kept so a
     *  later pass can check them against the rung's ear scores. */
    flags?: string[]; legibility?: Yue2ScoreLegibility };
  /** Artist takes go through the app's auto re-plan: the plan that was
   *  rendered (its seed) and every attempt before it. */
  /** `clean`: the rendered plan passed the judge and has no legibility flags
   *  (2026-09-27). false = none of the attempts did; the least-flagged was rendered. */
  plan?: { seed: number; accepted: boolean; clean?: boolean; attempts: Array<{ seed: number; verdict: string; reason: string; flags?: string[] }> };
  /** The render's own composer retries (the app's Compose Retries, not the
   *  plan re-draws above): how many times the seed the engine echoed back
   *  advanced past the requested one, each step exactly 1000003. */
  composerReplans?: number;
  /** Shared-sheet ladders (options.sharedSheet): 'own' = this rung planned
   *  it; 'shared' = the ladder's shared lead sheet, planned at `sheetStep`,
   *  so only this rung's composer and decoder differ. */
  sheet?: 'own' | 'shared';
  /** 'fixed': the ladder's seed, the same on every rung; 'random': a fresh
   *  seed, a song no other rung rendered. Absent on older records. */
  seedKind?: 'fixed' | 'random';
  sheetStep?: number;
  /** The rung whose planner (AR adapter) wrote this take, when it is not
   *  `step` (whose decoder rendered it). Absent = this rung's own planner. */
  arStep?: number;
  createdAt: number;
  updatedAt: number;
}
// Plan attempts per artist take: Rob's app setting (yue2ReplanAttempts 10).
const PREVIEW_REPLAN_ATTEMPTS = 10;

export class Yue2PreviewCleanupError extends Error { readonly code = 'PREVIEW_CLEANUP'; }

const MAX_RECORDS = 256;
const MAX_JSON_BYTES = 4 * 1024 * 1024;

/** Keys the preview sampler snapshot may carry (the Create panel's YuE2 LM tab). */
const SAMPLER_KEY = /^yue2(Plan|Sem|End)[A-Za-z]+$|^yue2CfgScale$/;

export function parseYue2PreviewSampler(raw: unknown): Record<string, number | string> | undefined {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return undefined;
  const out: Record<string, number | string> = {};
  for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
    if (SAMPLER_KEY.test(k) && ((typeof v === 'number' && Number.isFinite(v)) || (typeof v === 'string' && v.length <= 32))) out[k] = v;
  }
  return Object.keys(out).length ? out : undefined;
}

/** The wire fields a preview request gets from the sampler snapshot. */
function previewSamplerFields(sampler: Record<string, number | string> | undefined): Record<string, number> {
  if (!sampler) return {};
  const cfg = Number(String(sampler.yue2CfgScale ?? '').trim() || NaN);
  return { ...yue2LmOverrides(sampler), ...(Number.isFinite(cfg) && cfg > 0 ? { cfg_scale: cfg } : {}) };
}

export function parseYue2JointPreviewOptions(raw: unknown, everySteps: number): Yue2JointPreviewOptions {
  const b = raw && typeof raw === 'object' ? raw as Record<string, unknown> : {};
  const integer = (key: string, fallback: number, lo: number, hi: number): number => {
    const n = Number(b[key]);
    return Number.isInteger(n) && n >= lo && n <= hi ? n : fallback;
  };
  const bool = (key: string, fallback: boolean): boolean =>
    b[key] === undefined || b[key] === null ? fallback : b[key] === true;
  const enabled = bool('enabled', false);
  const text = (key: string): string | undefined => {
    if (typeof b[key] !== 'string') return undefined;
    const value = (b[key] as string).trim();
    return value ? value.slice(0, 65536) : undefined;
  };
  return {
    enabled,
    arScale: typeof b.arScale === 'number' && Number.isFinite(b.arScale) && b.arScale >= 0 ? b.arScale : YUE2_JOINT_PREVIEW_DEFAULTS.arScale,
    everySteps: integer('everySteps', everySteps, 0, 100000),
    seconds: integer('seconds', 90, 8, 360),
    ...(integer('takes', 1, 1, 4) > 1 ? { takes: integer('takes', 1, 1, 4) } : {}),
    ...(integer('odeSteps', 0, 0, 64) > 0 ? { odeSteps: integer('odeSteps', 0, 0, 64) } : {}),
    ...(typeof b.narCacheRatio === 'number' && b.narCacheRatio >= 0 && b.narCacheRatio <= 0.9 ? { narCacheRatio: b.narCacheRatio } : {}),
    seed: integer('seed', 424242, 0, 0xffffffff),
    previewMaxFrames: integer('previewMaxFrames', 2250, 0, 9000),
    baseline: bool('baseline', false), control: bool('control', false),
    ...(bool('parallel', false) ? { parallel: true } : {}),
    ...(bool('sharedSheet', false) ? { sharedSheet: true } : {}),
    ...(text('caption') ? { caption: text('caption') } : {}),
    ...(text('lyrics') ? { lyrics: text('lyrics') } : {}),
    ...(b.lyricsSource === 'dataset' ? { lyricsSource: 'dataset' as const } : {}),
    ...(text('previewSampleId') ? { previewSampleId: text('previewSampleId') } : {}),
    ...(text('previewSongId') ? { previewSongId: text('previewSongId') } : {}),
    ...(parseYue2PreviewSampler(b.sampler) ? { sampler: parseYue2PreviewSampler(b.sampler) } : {}),
  };
}

/** Resolve the exact prepared prompt, including a deliberately empty instrumental lyric. */
export function yue2PreviewTrack(dataset: string | undefined, samples: TrainingSample[], sampleId: string) {
  const files = selectYue2Audio(samples).files;
  const track = files.find(sample => sample.sampleId === sampleId);
  if (!track || !dataset) return null;
  try {
    const localSources = readYue2StagedSources(dataset);
    // Auto-prepared manifests sit one directory below the audio cache.
    const sources = localSources.size ? localSources : readYue2StagedSources(path.dirname(dataset));
    // Older, unstaged manifests used the original basename. Refuse ambiguous names.
    const name = sources.size
      ? [...sources].find(([, source]) => path.relative(source, track.audioPath) === '')?.[0]
      : files.filter(sample => sample.filename.toLowerCase() === track.filename.toLowerCase()).length === 1
        ? track.filename : undefined;
    if (!name) return null;
    const manifest = JSON.parse(fs.readFileSync(dataset, 'utf8')) as {
      items?: Array<{ id?: string; style?: string; lyrics?: string; instrumental?: boolean }>;
    };
    const item = manifest.items?.find(entry => entry.id === name);
    if (!item) return null;
    return { caption: item.style ?? '', lyrics: item.instrumental ? '' : item.lyrics ?? '', name: track.relPath };
  } catch { return null; }
}

/** Old or mirrored runs can still try a track after their prepared cache is gone. */
export function yue2SourcePreviewTrack(samples: TrainingSample[], sampleId: string, trigger: string, fixedRecipe: boolean) {
  const track = selectYue2Audio(samples).files.find(sample => sample.sampleId === sampleId);
  if (!track) return null;
  let caption = track.caption;
  try {
    const sidecar = track.audioPath.slice(0, -path.extname(track.audioPath).length) + '.yue2.txt';
    caption = fs.readFileSync(sidecar, 'utf8').trim() || caption;
  } catch { /* The normal training caption is the fallback. */ }
  const lyrics = track.isInstrumental ? '' : track.lyrics;
  const prompt = fixedRecipe
    ? prepareFixedRecipeCaption(caption, lyrics, trigger)
    : { style: applyYue2StyleTemplate({ trigger, caption }), lyrics };
  return { caption: prompt.style, lyrics: track.isInstrumental ? '' : prompt.lyrics, name: track.relPath };
}

function cataloguePath(output: string): string { return path.join(output, 'previews', 'index.json'); }
function read(output: string): Yue2JointPreviewRecord[] {
  try {
    const file = cataloguePath(output);
    if (fs.statSync(file).size > MAX_JSON_BYTES) return [];
    const value = JSON.parse(fs.readFileSync(file, 'utf8')) as unknown;
    if (!Array.isArray(value)) return [];
    return value.filter((x): x is Yue2JointPreviewRecord => {
      const r = x as Yue2JointPreviewRecord;
      return !!r && typeof r.id === 'string' && typeof r.step === 'number'
        && (r.kind === 'artist' || r.kind === 'baseline' || r.kind === 'control')
        && (r.status === 'rendering' || r.status === 'done' || r.status === 'failed')
        && typeof r.seconds === 'number' && typeof r.seed === 'number';
    }).slice(-MAX_RECORDS);
  } catch { return []; }
}
function write(output: string, records: Yue2JointPreviewRecord[]): void {
  const dir = path.dirname(cataloguePath(output));
  fs.mkdirSync(dir, { recursive: true });
  const tmp = `${cataloguePath(output)}.${process.pid}.${randomUUID()}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(records.slice(-MAX_RECORDS), null, 2), 'utf8');
  fs.renameSync(tmp, cataloguePath(output));
}

/** Upsert one immutable checkpoint preview record. Audio is written by the
 * renderer first; metadata is committed last so incomplete files stay hidden. */
export function recordYue2JointPreview(output: string, record: Yue2JointPreviewRecord): void {
  const records = read(output).filter(r => r.id !== record.id);
  write(output, [...records, record]);
}
/** Drop the audio of every preview except those at `keepStep`. The record
 *  and its `.score.abc` stay (a few KB each): they are the labelled data a
 *  legibility flag is checked against once the rung has been ear-scored, and
 *  deleting them left the 2026-09-25 ladders with scores but no sheets. */
export function pruneYue2JointPreviews(output: string, keepStep: number): number {
  const all = read(output);
  let gone = 0;
  for (const r of all) {
    if (r.step === keepStep || !r.file) continue;
    removeSync(path.join(output, 'previews', r.file), { force: true });
    removeSync(path.join(output, 'previews', r.file.replace(/\.wav$/i, '.mp3')), { force: true });
    delete r.file;
    r.updatedAt = Date.now();
    gone++;
  }
  write(output, all);
  return gone;
}
export function listYue2JointPreviews(output: string): Yue2JointPreviewRecord[] {
  return read(output).sort((a, b) => b.step - a.step || b.updatedAt - a.updatedAt);
}
const execFileAsync = promisify(execFile);
const mp3Encodes = new Map<string, Promise<string | null>>();
/** A preview as a 192 kbps MP3 beside its WAV, for the ladder player. A 300 s
 *  16-bit PCM stereo 48 kHz WAV is ~58 MB and holds one of Chrome's six connections per host for
 *  as long as it streams, which queued every other request on the page. Encoded
 *  on first request and kept; null without ffmpeg or on failure, so the caller
 *  serves the WAV. Scoring, cleanup and downloads keep using the WAV. */
export function yue2JointPreviewMp3(wav: string): Promise<string | null> {
  const mp3 = wav.replace(/\.wav$/i, '.mp3');
  try { if (fs.statSync(mp3).mtimeMs >= fs.statSync(wav).mtimeMs) return Promise.resolve(mp3); } catch { /* not encoded yet */ }
  let pending = mp3Encodes.get(mp3);
  if (!pending) {
    const ffmpeg = getFFmpegPath();
    const tmp = `${mp3}.${process.pid}.tmp`;
    pending = (ffmpeg
      ? execFileAsync(ffmpeg, ['-y', '-loglevel', 'error', '-i', wav, '-c:a', 'libmp3lame', '-b:a', '192k', '-f', 'mp3', tmp], { timeout: 120_000 })
        .then(() => { fs.renameSync(tmp, mp3); return mp3; })
        .catch(() => { removeSync(tmp, { force: true }); return null; })
      : Promise.resolve(null))
      .finally(() => mp3Encodes.delete(mp3));
    mp3Encodes.set(mp3, pending);
  }
  return pending;
}
export function resolveYue2JointPreview(output: string, file: string): string | null {
  if (!/^[A-Za-z0-9._-]+\.wav$/i.test(file)) return null;
  const candidate = path.resolve(output, 'previews', file);
  const root = path.resolve(output, 'previews');
  return candidate.startsWith(root + path.sep) && fs.existsSync(candidate) && fs.statSync(candidate).isFile()
    ? candidate : null;
}

/** A shared-sheet ladder's lead sheet: the first rung whose own plan was
 *  accepted writes it; every later rung's take 2 renders from it. */
type SharedSheet = { step: number; seed: number; abc: string };
function sharedSheetPath(output: string): string { return path.join(output, 'previews', 'shared-sheet.json'); }
function readSharedSheet(output: string): SharedSheet | null {
  try {
    const s = JSON.parse(fs.readFileSync(sharedSheetPath(output), 'utf8')) as SharedSheet;
    return typeof s.abc === 'string' && s.abc && Number.isInteger(s.step) ? s : null;
  } catch { return null; }
}
function writeSharedSheet(output: string, sheet: SharedSheet): SharedSheet {
  fs.mkdirSync(path.dirname(sharedSheetPath(output)), { recursive: true });
  fs.writeFileSync(sharedSheetPath(output), JSON.stringify(sheet, null, 2), 'utf8');
  return sheet;
}

/** Selection, rendering and unload/restore share one lease with user generation. */
export function renderYue2JointPreview(
  input: Parameters<typeof renderYue2JointPreviewOnLane>[0],
  opts: { training?: boolean } = {},
): Promise<Yue2JointPreviewRecord> {
  return runOnGpuLane(() => renderYue2JointPreviewOnLane(input), {
    label: 'YuE2 joint preview',
    // Training previews need the whole engine, so the active YuE2 render
    // cannot usefully release its worker early to one.
    ...(opts.training ? { priority: 'training-preview' } : { family: 'yue2' }),
  });
}

async function renderYue2JointPreviewOnLane(input: {
  output: string; step: number; options: Yue2JointPreviewOptions;
  arAdapter: string; narAdapter: string; arStep?: number; checkpoint?: string; dataset?: string; signal?: AbortSignal;
  deps?: { select: typeof yue2SelectModel; warm: typeof yue2Warm; synth: typeof yue2Synth;
    poll: typeof aceClient.pollJob; result: typeof aceClient.getJobResult; cancel: typeof aceClient.cancelJob; unload: typeof yue2Unload;
    detail?: typeof yue2FinalDetail; persisted?: () => Yue2PersistedSelection };
}): Promise<Yue2JointPreviewRecord> {
  const started = Date.now();
  const base = input.deps?.persisted ? input.deps.persisted() : yue2PersistedSelection();
  // Imported runs may only record their base in the adapter header.
  const lm = yue2LmTypeOfCheckpoint(input.checkpoint)
    || yue2LmTypeOfCheckpoint(readSafetensorsMeta(input.arAdapter)?.baseSha)
    || yue2LmTypeOfCheckpoint(readSafetensorsMeta(input.narAdapter)?.baseSha)
    || base.lm;
  const kinds: Array<'artist' | 'baseline' | 'control'> = input.options.baselineOnly ? ['baseline'] : ['artist'];
  if (input.options.baseline && !input.options.baselineOnly) kinds.push('baseline');
  if (input.options.control) kinds.push('control');
  let last: Yue2JointPreviewRecord | undefined;
  const api = input.deps ?? { select: yue2SelectModel, warm: yue2Warm, synth: yue2Synth,
    poll: aceClient.pollJob.bind(aceClient), result: aceClient.getJobResult.bind(aceClient), cancel: aceClient.cancelJob.bind(aceClient), unload: yue2Unload };
  let activeJob: string | undefined;
  let activeTerminal = true;
  // The user's planner/composer sampler settings, on every request below.
  const sampler = previewSamplerFields(input.options.sampler);
  // Plans are judged against the dataset's own sheets: checks they fail are the style.
  const norms = yue2StyleNormsForRun(input.output, input.dataset);
  let caption = input.options.caption || '';
  let lyrics = input.options.lyrics || '';
  if (!input.options.previewSampleId && (!caption || !lyrics) && input.dataset) {
    try {
      const parsed = JSON.parse(fs.readFileSync(input.dataset, 'utf8')) as { items?: unknown[] };
      const items = (Array.isArray(parsed.items) ? parsed.items : []).filter((x): x is Record<string, unknown> => !!x && typeof x === 'object');
      // No song picked: the first SUNG track. The first item is often an
      // instrumental intro, and planning a song with no lyrics is "runaway"
      // on every take (shikari_skies, 2026-09-26).
      const sung = (x: Record<string, unknown>) => x.instrumental !== true && typeof x.lyrics === 'string' && x.lyrics.trim().length > 0;
      const item = input.options.previewSongId
        ? items.find(x => x.id === input.options.previewSongId)
        : items.find(sung) ?? items[0];
      if (!caption) caption = typeof item?.style === 'string' ? item.style : typeof item?.prompt_style === 'string' ? item.prompt_style : '';
      if (!lyrics) lyrics = typeof item?.lyrics === 'string' ? item.lyrics : typeof item?.prompt_lyrics === 'string' ? item.prompt_lyrics : '';
    } catch { /* explicit empty prompt remains a visible render failure */ }
  }
  try {
    // Every take is its own request: each renders its own re-planned lead
    // sheet (a batch would share one planner pass). Baseline and control are
    // single songs too.
    const detail = input.deps?.detail ?? yue2FinalDetail;
    type Group = { kind: 'artist' | 'baseline' | 'control'; seeds: number[]; shared?: boolean; seedKind?: 'fixed' | 'random' };
    const wanted = Math.max(1, input.options.takes ?? 1);
    const groups: Group[] = kinds.flatMap((kind): Group[] => {
      const takesMode = kind === 'artist' || (kind === 'baseline' && input.options.baselineOnly);
      if (!takesMode) return [{ kind, seeds: [input.options.seed] }];
      // Shared sheet: take 1 is this rung's own plan, take 2 the ladder's
      // shared lead sheet, rendered together as one engine batch.
      if (kind === 'artist' && input.options.sharedSheet && wanted >= 2) return [{ kind, seeds: [input.options.seed, input.options.seed + 1], shared: true }];
      // Take 1 is the ladder's fixed seed (like-for-like across rungs); the
      // rest are fresh random seeds, a song no earlier rung has rendered.
      const fixed = Math.min(wanted, input.options.fixedTakes ?? 1);
      const seeds = Array.from({ length: wanted }, (_, i) => i < fixed ? input.options.seed : randomInt(1, 0x7fffffff));
      const out: Group[] = [];
      // One take per request: each renders its own re-planned lead sheet.
      seeds.forEach((seed, i) => out.push({ kind, seeds: [seed], seedKind: i < fixed ? 'fixed' : 'random' }));
      return out;
    });
    for (const { kind, seeds, shared, seedKind } of groups) {
      if (input.signal?.aborted) throw new Error('preview cancelled');
      const unity = { global: 1, attn: 1, mlp: 1, early: 1, mid: 1, late: 1 };
      const selected: Yue2Selection = { lm, lm_adapter: kind === 'baseline' ? [] : [
        { path: input.arAdapter, scales: { ...unity, global: input.options.arScale ?? YUE2_JOINT_PREVIEW_DEFAULTS.arScale! } }, { path: input.narAdapter, scales: unity },
      ], vae_variant: isYue2VaeVariant(base.vae_variant) ? base.vae_variant : 'standard' };
      await api.select(selected);
      await api.warm({ vae_variant: selected.vae_variant });
      const records: Yue2JointPreviewRecord[] = seeds.map(seed => ({ id: randomUUID(), step: input.step, kind, status: 'rendering',
        seconds: input.options.seconds, seed, previewMaxFrames: input.options.previewMaxFrames,
        ...(seedKind ? { seedKind } : {}), caption, lyrics,
        ...(input.arStep !== undefined && input.arStep !== input.step ? { arStep: input.arStep } : {}),
        ...(input.options.alternateTrack ? { alternateTrack: input.options.alternateTrack } : {}),
        createdAt: started, updatedAt: Date.now() }));
      for (const r of records) recordYue2JointPreview(input.output, r);
      last = records[records.length - 1];
      // Artist takes: the app's auto re-plan (generate.ts). Plan with the
      // take's seed, redraw a plan the app would reject, render the kept one.
      let supplied: { abc: string; seed: number } | undefined;
      if (kind === 'artist' || (kind === 'baseline' && input.options.baselineOnly)) {
        const attempts: Array<{ seed: number; verdict: string; reason: string; flags?: string[] }> = [];
        const sheets: string[] = [];
        for (let a = 1; a <= PREVIEW_REPLAN_ATTEMPTS; a++) {
          if (input.signal?.aborted) throw new Error('preview cancelled');
          // Fixed re-plan seeds: every rung draws the same sequence, so rungs
          // differ by their weights, not by luck.
          const planSeed = seeds[0] + 7919 * (a - 1);
          const planSub = await api.synth({ style: caption, lyrics, cot: 'full', seed: planSeed, plan_only: true, ...sampler });
          activeJob = planSub.job_id; activeTerminal = false;
          const planDeadline = Date.now() + 10 * 60_000;
          for (;;) {
            if (input.signal?.aborted || Date.now() >= planDeadline) {
              await api.cancel(planSub.job_id).catch(() => {});
              throw new Error(input.signal?.aborted ? 'preview cancelled' : 'preview plan exceeded 10-minute time limit');
            }
            const st = await api.poll(planSub.job_id);
            if (st.status === 'done') break;
            if (st.status === 'failed' || st.status === 'cancelled') { activeTerminal = true; throw new Error(`preview plan ${st.status}`); }
            await new Promise(resolve => setTimeout(resolve, 500));
          }
          activeTerminal = true;
          const pd = await detail(planSub.job_id);
          const abc = (pd.abc ?? '').trim();
          const h = classifyYue2Score(abc, pd.end_reason, lyrics, norms);
          attempts.push({ seed: planSeed, verdict: h.verdict, reason: h.reason, ...(h.legibility.flags.length ? { flags: h.legibility.flags } : {}) });
          sheets.push(abc);
          // A plan the judge passes can still be illegible (one chord for the
          // whole song, a looped riff): re-plan until it is clean too.
          if (abc && yue2PlanUsable(h.verdict, !lyrics) && !h.legibility.flags.length) break;
        }
        const picked = yue2PickPlan(attempts, !lyrics)!;
        supplied = { abc: sheets[picked.index], seed: attempts[picked.index].seed };
        const accepted = yue2PlanUsable(picked.pick.verdict, !lyrics);
        records[0].plan = { seed: supplied.seed, accepted, clean: picked.clean, attempts };
        recordYue2JointPreview(input.output, records[0]);
      }
      // Artist takes render as the app would: the composer runs to its real
      // cap (9000 frames) and a take that reaches it is recomposed, like the
      // app's Compose Retries. A preview cap would hide the runaway: it stops
      // at 300 s looking like a long song (3 of 4 takes, 2026-09-24).
      const takeAbc: Array<string | undefined> = [supplied?.abc];
      if (shared && supplied) {
        let sheet = readSharedSheet(input.output);
        if (!sheet && records[0].plan?.accepted) sheet = writeSharedSheet(input.output, { step: input.step, seed: supplied.seed, abc: supplied.abc });
        records[0].sheet = 'own';
        // No accepted sheet anywhere yet: take 2 falls back to this rung's own plan.
        if (sheet) { records[1].sheet = 'shared'; records[1].sheetStep = sheet.step; } else records[1].sheet = 'own';
        takeAbc[1] = sheet ? sheet.abc : supplied.abc;
        for (const r of records) recordYue2JointPreview(input.output, r);
      }
      const requested = shared && supplied ? [supplied.seed, records[1].seed]
        : [input.options.fixedRenderSeed ? seeds[0] : supplied?.seed ?? seeds[0]];
      // vae_variant on the request itself: the engine decodes a request without
      // one on Standard, whatever select/warm made resident.
      const draft = { vae_variant: selected.vae_variant, ...(input.options.odeSteps ? { ode_steps: input.options.odeSteps } : {}),
        ...(input.options.narCacheRatio !== undefined ? { nar_cache_ratio: input.options.narCacheRatio } : {}) };
      const sub = shared && supplied
        ? await api.synth({ cot: 'full', semantic_retries: PREVIEW_REPLAN_ATTEMPTS, ...draft, ...sampler,
            songs: records.map((_, i) => ({ style: caption, lyrics, abc: takeAbc[i]!, seed: requested[i] })) } as Parameters<typeof api.synth>[0])
        : await api.synth({ style: kind === 'control' ? 'downtempo electronic, calm and spacious' : caption, lyrics: kind === 'control' ? '' : lyrics, cot: 'full', seed: requested[0], ...sampler,
        ...(input.options.fixedRenderSeed ? { noise_seed: seeds[0] } : {}),
        ...(supplied ? { abc: supplied.abc, semantic_retries: PREVIEW_REPLAN_ATTEMPTS } : { preview_max_frames: input.options.previewMaxFrames }),
        ...draft });
      activeJob = sub.job_id;
      activeTerminal = false;
      const renderDeadline = Date.now() + 30 * 60_000;
      const markFailed = (message: string) => { for (const r of records) { if (r.status === 'rendering') { r.status = 'failed'; r.error = message; r.updatedAt = Date.now(); recordYue2JointPreview(input.output, r); } } };
      try {
        for (;;) {
          if (Date.now() >= renderDeadline) throw new Error('preview exceeded 30-minute time limit');
          if (input.signal?.aborted) {
            await api.cancel(sub.job_id).catch(() => {});
            const deadline = Date.now() + 30_000;
            while (Date.now() < deadline) {
              const stopped = await api.poll(sub.job_id).catch(() => null);
              if (stopped && (stopped.status === 'cancelled' || stopped.status === 'failed' || stopped.status === 'done')) { activeTerminal = true; break; }
              await new Promise(resolve => setTimeout(resolve, 250));
            }
            throw new Error('preview cancelled');
          }
          let status;
          try { status = await api.poll(sub.job_id); }
          catch (err) { await api.cancel(sub.job_id).catch(() => {}); throw err; }
          if (status.status === 'done') { activeTerminal = true; break; }
          if (status.status === 'failed' || status.status === 'cancelled') { activeTerminal = true; throw new Error(`preview engine job ${status.status}`); }
          await new Promise(resolve => setTimeout(resolve, 500));
        }
        // Per-track end reasons and scores; a single song reports at the top level.
        const d = await detail(sub.job_id).catch(() => ({} as Awaited<ReturnType<typeof yue2FinalDetail>>));
        const perTrack = (i: number) => (d.tracks && d.tracks.length > i ? d.tracks[i] : i === 0 ? d : undefined);
        // One file stem per take, shared by its .wav and .score.abc (cleanup
        // pairs them by name). Re-planned takes carry their plan seed; a stem
        // already on disk (a re-render) gets -2, -3, so nothing is replaced.
        const stems = records.map(record => {
          const base = `step-${input.step}-${kind}-s${record.seed}${record.plan ? `-p${record.plan.seed}` : ''}${record.sheet === 'shared' ? '-shared' : ''}${record.arStep !== undefined ? `-ar${record.arStep}` : ''}`;
          let stem = base;
          for (let n = 2; fs.existsSync(path.join(input.output, 'previews', `${stem}.wav`)); n++) stem = `${base}-${n}`;
          return stem;
        });
        records.forEach((record, i) => {
          const t = perTrack(i);
          if (!t) return;
          if (typeof t.end_reason === 'string') record.endReason = t.end_reason;
          if (t.stage_end_reasons && typeof t.stage_end_reasons === 'object') record.stageEndReasons = t.stage_end_reasons as Record<string, string>;
          // Composer retries advance the seed by exactly 1000003 each try
          // (yue2-pipeline.h); the retry count itself is not reported, only
          // echoed back in the final seed, so it is recovered from the delta.
          const echoedSeed = (t as unknown as { seed?: unknown }).seed;
          if (typeof echoedSeed === 'number' && Number.isFinite(echoedSeed) && echoedSeed >= requested[i]) {
            const replans = (echoedSeed - requested[i]) / 1000003;
            if (Number.isInteger(replans) && replans >= 0 && replans <= PREVIEW_REPLAN_ATTEMPTS) record.composerReplans = replans;
          }
          const abc = (t as { abc?: unknown }).abc;
          if (typeof abc === 'string' && abc.trim()) {
            const h = classifyYue2Score(abc, t.end_reason, kind === 'control' ? undefined : lyrics, kind === 'artist' ? norms : null);
            record.score = { verdict: h.verdict, reason: h.reason, bars: h.bars, vocalShare: h.vocalShare, sections: h.sections, flags: h.legibility.flags, legibility: h.legibility };
            try { fs.mkdirSync(path.join(input.output, 'previews'), { recursive: true }); fs.writeFileSync(path.join(input.output, 'previews', `${stems[i]}.score.abc`), abc); } catch { /* the verdict is already on the record */ }
          }
        });
        const response = await api.result(sub.job_id);
        const body = Buffer.from(await response.arrayBuffer());
        // A batch comes back as multipart/mixed, one WAV per take in order.
        const contentType = response.headers.get('content-type') ?? '';
        const parts = contentType.startsWith('multipart/mixed') ? splitMultipartMixed(body, contentType) : [body];
        if (parts.length < records.length) throw new Error(`preview returned ${parts.length} track(s) for ${records.length} take(s)`);
        const dir = path.join(input.output, 'previews'); fs.mkdirSync(dir, { recursive: true });
        records.forEach((record, i) => {
          // Re-planned takes carry their plan seed, so a re-render never
          // collides with (or replaces) an earlier take of the same seed.
          const filename = `${stems[i]}.wav`;
          fs.writeFileSync(path.join(dir, filename), parts[i], { flag: 'wx' });
          record.status = 'done'; record.file = filename; record.updatedAt = Date.now();
          recordYue2JointPreview(input.output, record);
        });
      } catch (err: any) {
        markFailed(err?.message || String(err));
        throw err;
      }
    }
    return last!;
  } catch (err: any) {
    if (last && last.status === 'rendering') { last.status = 'failed'; last.error = err?.message || String(err); last.updatedAt = Date.now(); recordYue2JointPreview(input.output, last); }
    throw err;
  } finally {
    const restore: Yue2Selection = { lm: base.lm, vae_variant: isYue2VaeVariant(base.vae_variant) ? base.vae_variant : 'standard', lm_adapter: [] };
    let cleanupError: unknown;
    if (activeJob && !activeTerminal) {
      try { await api.cancel(activeJob); } catch { /* bounded polling below */ }
      const deadline = Date.now() + 30_000;
      while (Date.now() < deadline && !activeTerminal) {
        try {
          const status = await api.poll(activeJob);
          if (status.status === 'done' || status.status === 'failed' || status.status === 'cancelled') activeTerminal = true;
        } catch { /* transient engine failure */ }
        if (!activeTerminal) await new Promise(resolve => setTimeout(resolve, 250));
      }
      if (!activeTerminal) cleanupError = new Error('preview job did not reach a terminal state');
    }
    if (activeTerminal) {
      try {
        const unloaded = await api.unload();
        if (!unloaded || unloaded.unloaded !== true || unloaded.loaded === true) cleanupError = new Error('YuE2 unload did not complete');
      } catch (err) { cleanupError = err; }
      if (!cleanupError) {
        try { await api.select({ ...restore, lm_adapter: [
          ...(base.adapters.ar.path ? [{ path: base.adapters.ar.path, scales: base.adapters.ar.scales }] : []),
          ...(base.adapters.nar.path ? [{ path: base.adapters.nar.path, scales: base.adapters.nar.scales }] : []),
        ] }); } catch (err) { cleanupError = err; }
      }
    }
    if (cleanupError) throw new Yue2PreviewCleanupError(`preview cleanup failed: ${cleanupError instanceof Error ? cleanupError.message : String(cleanupError)}`);
  }
}

