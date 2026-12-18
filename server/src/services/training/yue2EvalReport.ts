// yue2EvalReport.ts — join, statistics and decision layer for the YuE2
// measurement harness (server/scripts/yue2-eval.ts), following section 8 of
// docs/dev/yue2-training-audit/README.md.
//
// It is pure: the CLI owns files, HTTP and GPU work; this module owns the
// panel and render-manifest rules, WAV T0 gates, paired per-track deltas over
// blind ear scores, the bootstrap confidence interval, the two decision rules
// (superiority and noise-floor), and the score-sheet study layout.

import { createHash } from 'node:crypto';

export const LIKENESS_CRITERIA = ['voice', 'writing', 'sound'] as const;
export const QUALITY_CRITERIA = ['diction', 'audio', 'coherence'] as const;
export type Criterion = typeof LIKENESS_CRITERIA[number] | typeof QUALITY_CRITERIA[number];
export const CRITERIA: ReadonlyArray<{ key: Criterion; series: 'likeness' | 'quality' }> = [
  ...LIKENESS_CRITERIA.map(key => ({ key, series: 'likeness' as const })),
  ...QUALITY_CRITERIA.map(key => ({ key, series: 'quality' as const })),
];

/** Shipped score-sheet criteria, the proven six from the ear-test skill. */
export const STUDY_CRITERIA = [
  { key: 'voice', name: 'Voice', desc: 'the singer sounds like the artist', series: 'likeness' },
  { key: 'writing', name: 'Songwriting', desc: 'melodies, hooks and structure feel like theirs', series: 'likeness' },
  { key: 'sound', name: 'Sound', desc: 'guitar, drum and production tone match the album', series: 'likeness' },
  { key: 'diction', name: 'Diction', desc: 'every word intelligible, nothing garbled', series: 'quality' },
  { key: 'audio', name: 'Audio', desc: 'clean: no hiss, phasing, crackle or clipping', series: 'quality' },
  { key: 'coherence', name: 'Coherence', desc: 'holds together, no loops, ends properly', series: 'quality' },
];

export type PanelFamily = 'target' | 'adjacent' | 'control';
export const PANEL_FAMILIES: readonly PanelFamily[] = ['target', 'adjacent', 'control'];

export interface PanelTrack {
  id: string;
  title?: string;
  family: PanelFamily;
  caption: string;
  lyrics: string;
}

export interface EvalPanel {
  id: string;
  tracks: PanelTrack[];
}

export interface EvalArm {
  id: string;
  label: string;
  kind: 'base' | 'adapter';
  /** Adapter file for the AR/planner half; empty for base. */
  ar?: string;
  /** Adapter file for the NAR/decoder half; empty for base. */
  nar?: string;
  /** SHA-256 of the adapter files, pinned in the manifest. */
  arSha256?: string;
  narSha256?: string;
  /** Optional T1 meters files for this arm's checkpoints. */
  arMeters?: string;
  narMeters?: string;
}

export interface EvalPrimary {
  /** Arm under test. */
  arm: string;
  /** Baseline arm. In noise-floor mode, the disguised second base arm. */
  reference: string;
  /** Superiority: minimum mean likeness delta to ship (default 0.5). */
  minDelta?: number;
  /** Both modes: largest allowed quality drop (default 0.3). */
  maxQualityDrop?: number;
  /** Noise-floor: largest allowed absolute mean delta (default 0.3). */
  maxNoise?: number;
}

export interface EvalManifest {
  format: 1;
  id: string;
  title?: string;
  intro?: string;
  createdAt: string;
  engineCommit: string;
  panel: EvalPanel;
  panelHash: string;
  /** Tracks of the panel used by this experiment, in panel order. */
  panelTrackIds: string[];
  arms: EvalArm[];
  takes: number;
  seedBase: number;
  seeds: Record<string, number>;
  mode: 'superiority' | 'noise-floor';
  primary: EvalPrimary;
  models: Record<string, string>;
  params: Record<string, unknown>;
  /** SHA-256 of each track's caption and lyrics, for prompt provenance. */
  promptHashes?: Record<string, string>;
  pinnedHash: string;
}

export interface DictionScore {
  words?: number;
  mean?: number;
  low?: number;
  error?: string;
}

export interface RenderRow {
  id: string;
  arm: string;
  trackId: string;
  family?: PanelFamily;
  take: number;
  seed: number;
  file: string;
  sha256?: string;
  bytes?: number;
  durationSec?: number;
  peak?: number;
  rms?: number;
  clippedSamples?: number;
  silent?: boolean;
  gateFailures?: string[];
  jobId?: string;
  seconds?: number;
  ar_kl?: number | null;
  nar_drift?: number | null;
  diction?: DictionScore;
  /** Planner code sequence saved beside the WAV (renders/<id>.semantic.json). */
  semanticFile?: string;
  semanticSha256?: string;
  semanticCount?: number;
}

export interface ScoresFile {
  scores?: Record<string, Record<string, unknown>>;
  picks?: Record<string, unknown>;
}

export interface PlannedRender {
  id: string;
  arm: string;
  trackId: string;
  family: PanelFamily;
  take: number;
  seed: number;
}

// ── Hashing and canonical JSON ────────────────────────────────────────────

export function sha256Hex(value: string | Uint8Array): string {
  return createHash('sha256').update(value).digest('hex');
}

/** JSON with sorted object keys, so equal values hash equal. */
export function stableStringify(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(v => stableStringify(v)).join(',')}]`;
  if (value && typeof value === 'object') {
    const obj = value as Record<string, unknown>;
    const keys = Object.keys(obj).filter(k => obj[k] !== undefined).sort();
    return `{${keys.map(k => `${JSON.stringify(k)}:${stableStringify(obj[k])}`).join(',')}}`;
  }
  return JSON.stringify(value) ?? 'null';
}

export function hashPanel(panel: EvalPanel): string {
  return sha256Hex(stableStringify(panel));
}

/** Hash of the fields a run may not change when it resumes or joins a panel. */
export function pinnedFields(manifest: Omit<EvalManifest, 'pinnedHash' | 'createdAt'>): string {
  return sha256Hex(stableStringify({
    format: manifest.format,
    id: manifest.id,
    engineCommit: manifest.engineCommit,
    panelHash: manifest.panelHash,
    panelTrackIds: manifest.panelTrackIds,
    arms: manifest.arms,
    takes: manifest.takes,
    seedBase: manifest.seedBase,
    seeds: manifest.seeds,
    mode: manifest.mode,
    primary: manifest.primary,
    models: manifest.models,
    params: manifest.params,
    promptHashes: manifest.promptHashes ?? {},
  }));
}

// ── Panel validation and leakage ──────────────────────────────────────────

export function validatePanel(panel: EvalPanel, options: { minTracks?: number } = {}): { errors: string[]; warnings: string[] } {
  const errors: string[] = [];
  const warnings: string[] = [];
  if (!panel || typeof panel !== 'object') return { errors: ['panel is not an object'], warnings };
  if (typeof panel.id !== 'string' || !panel.id.trim()) errors.push('panel.id is required');
  if (!Array.isArray(panel.tracks)) return { errors: [...errors, 'panel.tracks must be an array'], warnings };
  const ids = new Set<string>();
  const families = new Set<string>();
  panel.tracks.forEach((t, i) => {
    const where = `panel.tracks[${i}] (${t?.id ?? '?'})`;
    if (!t || typeof t !== 'object') { errors.push(`${where} is not an object`); return; }
    if (typeof t.id !== 'string' || !t.id.trim()) errors.push(`${where}: id is required`);
    else if (ids.has(t.id)) errors.push(`${where}: duplicate id`);
    else ids.add(t.id);
    if (!PANEL_FAMILIES.includes(t.family)) errors.push(`${where}: family must be one of ${PANEL_FAMILIES.join(', ')}`);
    else families.add(t.family);
    if (typeof t.caption !== 'string' || !t.caption.trim()) errors.push(`${where}: caption is required`);
    if (typeof t.lyrics !== 'string' || !t.lyrics.trim()) errors.push(`${where}: lyrics are required`);
  });
  for (const f of PANEL_FAMILIES) if (!families.has(f)) errors.push(`panel needs at least one "${f}" track`);
  const minTracks = options.minTracks ?? 2;
  if (panel.tracks.length < minTracks) errors.push(`panel needs at least ${minTracks} tracks`);
  if (panel.tracks.length < 10 || panel.tracks.length > 12) {
    warnings.push(`panel has ${panel.tracks.length} tracks; the audit's fixed panel is 10-12`);
  }
  return { errors, warnings };
}

/** Lowercase title tokens with bracketed tails and extensions removed. */
export function normalizeTitle(raw: string): string[] {
  const base = String(raw)
    .replace(/\.[a-z0-9]{2,5}$/i, ' ')
    .replace(/[\[(][^\])]*[\])]/g, ' ')
    .toLowerCase();
  const variants = new Set<string>([base]);
  const dash = base.lastIndexOf(' - ');
  if (dash >= 0) variants.add(base.slice(dash + 3));
  const tokens: string[] = [];
  for (const v of variants) {
    const seq = v.replace(/[^a-z0-9]+/g, ' ').trim().split(/\s+/).filter(Boolean);
    if (seq.length) tokens.push(seq.join(' '));
  }
  return tokens;
}

/** Panel titles that also appear in a training manifest's item ids. */
export function leakageHits(panel: EvalPanel, trainingIds: string[]): Array<{ trackId: string; trainingId: string }> {
  const train = trainingIds.flatMap(id => normalizeTitle(id).map(seq => ({ id, seq, tokens: seq.split(' ') })));
  const hits: Array<{ trackId: string; trainingId: string }> = [];
  for (const track of panel.tracks) {
    const names = [track.id, track.title ?? ''].filter(Boolean);
    let hit: string | null = null;
    for (const name of names) {
      for (const seq of normalizeTitle(name)) {
        const tokens = seq.split(' ');
        if (seq.length < 5) continue;
        for (const t of train) {
          const [short, long] = tokens.length <= t.tokens.length ? [tokens, t.tokens] : [t.tokens, tokens];
          if (short.length === 0) continue;
          const joined = ` ${long.join(' ')} `;
          if (joined.includes(` ${short.join(' ')} `)) { hit = t.id; break; }
        }
        if (hit) break;
      }
      if (hit) break;
    }
    if (hit) hits.push({ trackId: track.id, trainingId: hit });
  }
  return hits;
}

// ── WAV T0 checks ─────────────────────────────────────────────────────────

export interface WavStats {
  sampleRate: number;
  channels: number;
  bitsPerSample: number;
  frames: number;
  durationSec: number;
  peak: number;
  rms: number;
  clippedSamples: number;
  silent: boolean;
}

/** Read a RIFF/WAVE file's format and measure peak, RMS and clipping. */
export function wavStats(buf: Uint8Array): WavStats {
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const tag = (off: number) => String.fromCharCode(buf[off] ?? 0, buf[off + 1] ?? 0, buf[off + 2] ?? 0, buf[off + 3] ?? 0);
  if (buf.byteLength < 12 || tag(0) !== 'RIFF' || tag(8) !== 'WAVE') throw new Error('not a RIFF/WAVE file');
  let format = 0, channels = 0, sampleRate = 0, bitsPerSample = 0;
  let dataStart = -1, dataBytes = 0;
  for (let off = 12; off + 8 <= buf.byteLength;) {
    const id = tag(off);
    const size = view.getUint32(off + 4, true);
    const body = off + 8;
    if (id === 'fmt ' && size >= 16 && body + 16 <= buf.byteLength) {
      format = view.getUint16(body, true);
      channels = view.getUint16(body + 2, true);
      sampleRate = view.getUint32(body + 4, true);
      bitsPerSample = view.getUint16(body + 14, true);
      // WAVE_FORMAT_EXTENSIBLE carries the real format tag in the first two
      // bytes of the SubFormat GUID at offset 24.
      if (format === 0xfffe && size >= 40 && body + 40 <= buf.byteLength) {
        format = view.getUint16(body + 24, true);
      }
    } else if (id === 'data' && body <= buf.byteLength) {
      dataStart = body;
      dataBytes = Math.max(0, Math.min(size, buf.byteLength - body));
      break;
    }
    off = body + size + (size & 1);
  }
  if (dataStart < 0 || !channels || !sampleRate) throw new Error('WAV has no usable fmt/data chunk');
  const bytesPerSample = bitsPerSample / 8;
  const frameBytes = bytesPerSample * channels;
  if (!Number.isInteger(frameBytes) || frameBytes <= 0) throw new Error(`WAV has invalid sample layout (${bitsPerSample}-bit x${channels})`);
  const frames = Math.floor(dataBytes / frameBytes);
  const readSample = (off: number): number => {
    if (format === 3 && bitsPerSample === 32) return view.getFloat32(off, true);
    if (format === 3 && bitsPerSample === 64) return view.getFloat64(off, true);
    if (format === 1 && bitsPerSample === 16) return view.getInt16(off, true) / 32768;
    if (format === 1 && bitsPerSample === 32) return view.getInt32(off, true) / 2147483648;
    if (format === 1 && bitsPerSample === 24) {
      const v = buf[off] | (buf[off + 1] << 8) | (buf[off + 2] << 16);
      return ((v << 8) >> 8) / 8388608;
    }
    if (format === 1 && bitsPerSample === 8) return ((buf[off] ?? 128) - 128) / 128;
    throw new Error(`unsupported WAV format ${format} (${bitsPerSample}-bit)`);
  };
  let peak = 0, sumSq = 0, clippedSamples = 0, count = 0;
  for (let f = 0; f < frames; f++) {
    for (let c = 0; c < channels; c++) {
      const s = readSample(dataStart + f * frameBytes + c * bytesPerSample);
      if (!Number.isFinite(s)) continue;
      const a = Math.abs(s);
      if (a > peak) peak = a;
      sumSq += s * s;
      count++;
      if (a >= 0.999) clippedSamples++;
    }
  }
  return {
    sampleRate, channels, bitsPerSample, frames,
    durationSec: frames / sampleRate,
    peak, rms: count ? Math.sqrt(sumSq / count) : 0,
    clippedSamples,
    silent: peak < 0.0005,
  };
}

/** T0 failures for one render's measured audio (empty means it passed). */
export function gateReasons(stats: WavStats, options: { minDurationSec?: number; maxDurationSec?: number } = {}): string[] {
  const reasons: string[] = [];
  const minDur = options.minDurationSec ?? 5;
  const maxDur = options.maxDurationSec ?? 300;
  if (!Number.isFinite(stats.peak) || !Number.isFinite(stats.rms)) reasons.push('non-finite audio samples');
  if (stats.silent) reasons.push('silent render');
  if (stats.durationSec < minDur) reasons.push(`too short (${stats.durationSec.toFixed(1)}s < ${minDur}s)`);
  if (stats.durationSec > maxDur) reasons.push(`too long (${stats.durationSec.toFixed(1)}s > ${maxDur}s)`);
  if (stats.clippedSamples > 0) reasons.push(`clipped (${stats.clippedSamples} samples at full scale)`);
  return reasons;
}

// ── Planned matrix and seeded helpers ─────────────────────────────────────

export function renderId(armId: string, trackId: string, take: number): string {
  return `${armId}__${trackId}__t${take}`;
}

export function seedFor(seedBase: number, trackIndex: number, armIndex: number, take: number): number {
  return seedBase + trackIndex * 100 + armIndex * 10 + take;
}

export function panelTracksFor(manifest: Pick<EvalManifest, 'panel' | 'panelTrackIds'>): PanelTrack[] {
  const wanted = new Set(manifest.panelTrackIds);
  return manifest.panel.tracks.filter(t => wanted.has(t.id));
}

export function plannedRenders(manifest: Pick<EvalManifest, 'arms' | 'panel' | 'panelTrackIds' | 'takes' | 'seeds'>): PlannedRender[] {
  const tracks = panelTracksFor(manifest);
  const out: PlannedRender[] = [];
  for (const arm of manifest.arms) {
    for (const track of tracks) {
      for (let take = 1; take <= manifest.takes; take++) {
        const id = renderId(arm.id, track.id, take);
        out.push({ id, arm: arm.id, trackId: track.id, family: track.family, take, seed: manifest.seeds[id] ?? 0 });
      }
    }
  }
  return out;
}

// ── Statistics ────────────────────────────────────────────────────────────

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function quantile(sorted: number[], p: number): number {
  if (!sorted.length) return NaN;
  const pos = (sorted.length - 1) * p;
  const lo = Math.floor(pos), hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo]!;
  return sorted[lo]! + (sorted[hi]! - sorted[lo]!) * (pos - lo);
}

export interface Interval { mean: number; lo: number; hi: number; n: number }

/** Percentile bootstrap over a list of values (tracks are the resample unit). */
export function bootstrapCI(values: number[], options: { resamples?: number; seed?: number; confidence?: number } = {}): Interval {
  const n = values.length;
  if (!n) return { mean: NaN, lo: NaN, hi: NaN, n: 0 };
  const mean = values.reduce((a, b) => a + b, 0) / n;
  const resamples = options.resamples ?? 10_000;
  const confidence = options.confidence ?? 0.95;
  const rng = mulberry32(options.seed ?? 0x9E3779B9);
  const means = new Float64Array(resamples);
  for (let r = 0; r < resamples; r++) {
    let sum = 0;
    for (let i = 0; i < n; i++) sum += values[Math.floor(rng() * n)]!;
    means[r] = sum / n;
  }
  const sorted = Array.from(means).sort((a, b) => a - b);
  const alpha = (1 - confidence) / 2;
  return { mean, lo: quantile(sorted, alpha), hi: quantile(sorted, 1 - alpha), n };
}

// ── Memorisation (planner code replay) ────────────────────────────────────

/** YuE2 codec frames are 25 Hz (yue2-pipeline.h). */
export const CODEC_FRAME_HZ = 25;
export const MEMORIZATION_WARN_SEC = 5;
export const MEMORIZATION_FLAG_SEC = 15;

export interface TrainingCodeSequence { id: string; codes: number[] }

export interface MemoHit {
  id: string; arm: string; trackId: string; matchId: string; tokens: number; seconds: number;
}

export interface MemorizationSummary {
  checked: boolean;
  checkedRenders: number;
  warnSec: number;
  flagSec: number;
  arms: Array<{ id: string; checked: number; maxSec: number | null; meanSec: number | null; flagged: number }>;
  hits: MemoHit[];
  flag: 'unchecked' | 'ok' | 'warn' | 'critical';
}

/** Longest common contiguous run (substring) between two code sequences. */
export function lcsContiguousLen(a: number[], b: number[]): number {
  if (!a.length || !b.length) return 0;
  const index = new Map<number, number[]>();
  for (let j = 0; j < b.length; j++) {
    const token = b[j]!;
    const list = index.get(token);
    if (list) list.push(j);
    else index.set(token, [j]);
  }
  let best = 0;
  for (let i = 0; i < a.length; i++) {
    const list = index.get(a[i]!);
    if (!list) continue;
    for (const j of list) {
      // Only start a run where it is not already covered by an earlier start.
      if (i > 0 && j > 0 && a[i - 1] === b[j - 1]) continue;
      let len = 0;
      while (i + len < a.length && j + len < b.length && a[i + len] === b[j + len]) len++;
      if (len > best) best = len;
    }
  }
  return best;
}

// ── Join and decision ─────────────────────────────────────────────────────

export interface EvalAnalysis {
  id: string;
  mode: EvalManifest['mode'];
  status: 'incomplete' | 'pass' | 'fail' | 'not-demonstrated';
  reasons: string[];
  coverage: { planned: number; rendered: number; missing: string[]; scored: number; incompleteScores: string[] };
  gates: { passed: boolean; failures: Array<{ id: string; reasons: string[] }> };
  arms: Array<{
    id: string; label: string; kind: string; renders: number; scored: number;
    series: { likeness: number | null; quality: number | null };
    criteria: Record<string, number | null>;
    arKl: number | null; narDrift: number | null; diction: number | null;
  }>;
  comparison: {
    arm: string; reference: string; tracks: number;
    likeness: Interval; quality: Interval;
    criteria: Record<string, { arm: number | null; reference: number | null; delta: Interval }>;
  } | null;
  memorization: MemorizationSummary;
  verdict: { status: EvalAnalysis['status']; summary: string };
}

function finiteMean(values: number[]): number | null {
  const v = values.filter(Number.isFinite);
  return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
}

function scoreValue(entry: Record<string, unknown> | undefined, key: string): number | null {
  const v = entry?.[key];
  return typeof v === 'number' && Number.isFinite(v) && v >= 1 && v <= 5 ? v : null;
}

export function scoreComplete(entry: Record<string, unknown> | undefined): boolean {
  return CRITERIA.every(c => scoreValue(entry, c.key) !== null);
}

function seriesAverage(entry: Record<string, unknown> | undefined, series: 'likeness' | 'quality'): number | null {
  const keys = series === 'likeness' ? LIKENESS_CRITERIA : QUALITY_CRITERIA;
  return finiteMean(keys.map(k => scoreValue(entry, k)).filter((v): v is number => v !== null));
}

export function analyzeEval(input: {
  manifest: EvalManifest;
  rows: RenderRow[];
  scores: ScoresFile | null;
  /** Training song planner code sequences (dataset.json semantic_tokens). */
  trainingCodes?: TrainingCodeSequence[];
  /** Rendered planner code sequences, keyed by render id. */
  codesById?: Record<string, number[]>;
}): EvalAnalysis {
  const { manifest, rows, scores, trainingCodes = [], codesById = {} } = input;
  const planned = plannedRenders(manifest);
  const rowById = new Map(rows.map(r => [r.id, r]));
  const scoreMap = scores?.scores ?? {};
  const missing = planned.filter(p => !rowById.has(p.id)).map(p => p.id);
  const gateFailures: Array<{ id: string; reasons: string[] }> = [];
  for (const p of planned) {
    const row = rowById.get(p.id);
    if (!row) continue;
    const reasons = [...(row.gateFailures ?? [])];
    if (!reasons.length) {
      if (typeof row.durationSec !== 'number' || !Number.isFinite(row.durationSec)) reasons.push('no WAV stats recorded');
      else reasons.push(...gateReasons({
        sampleRate: 48000, channels: 2, bitsPerSample: 16, frames: 0,
        durationSec: row.durationSec, peak: row.peak ?? NaN, rms: row.rms ?? NaN,
        clippedSamples: row.clippedSamples ?? 0, silent: row.silent === true,
      }));
    }
    if (reasons.length) gateFailures.push({ id: p.id, reasons });
  }
  const scoredIds = planned.filter(p => scoreComplete(scoreMap[p.id])).map(p => p.id);
  const incompleteScores = planned.filter(p => !scoreComplete(scoreMap[p.id])).map(p => p.id);
  const gatesPassed = gateFailures.length === 0 && missing.length === 0;

  // Memorisation: longest contiguous run a render shares with any training song.
  const training = trainingCodes.filter(t => t.codes.length > 0);
  const memHits: MemoHit[] = [];
  let checkedRenders = 0;
  for (const p of planned) {
    const codes = codesById[p.id];
    if (!codes?.length) continue;
    if (!training.length) break;
    checkedRenders++;
    let bestTokens = 0;
    let bestId = '';
    for (const t of training) {
      const n = lcsContiguousLen(codes, t.codes);
      if (n > bestTokens) { bestTokens = n; bestId = t.id; }
    }
    memHits.push({
      id: p.id, arm: p.arm, trackId: p.trackId, matchId: bestId,
      tokens: bestTokens, seconds: +(bestTokens / CODEC_FRAME_HZ).toFixed(2),
    });
  }
  memHits.sort((a, b) => b.seconds - a.seconds);
  const memorization: MemorizationSummary = {
    checked: training.length > 0 && checkedRenders > 0,
    checkedRenders,
    warnSec: MEMORIZATION_WARN_SEC,
    flagSec: MEMORIZATION_FLAG_SEC,
    arms: manifest.arms.map(arm => {
      const armHits = memHits.filter(h => h.arm === arm.id);
      const secs = armHits.map(h => h.seconds);
      return {
        id: arm.id,
        checked: armHits.length,
        maxSec: secs.length ? Math.max(...secs) : null,
        meanSec: finiteMean(secs),
        flagged: secs.filter(s => s > MEMORIZATION_FLAG_SEC).length,
      };
    }),
    hits: memHits,
    flag: !training.length || !checkedRenders ? 'unchecked'
      : memHits.some(h => h.seconds > MEMORIZATION_FLAG_SEC) ? 'critical'
        : memHits.some(h => h.seconds > MEMORIZATION_WARN_SEC) ? 'warn' : 'ok',
  };

  const armSummaries = manifest.arms.map(arm => {
    const mine = planned.filter(p => p.arm === arm.id);
    const rendered = mine.filter(p => rowById.has(p.id));
    const scored = mine.filter(p => scoreComplete(scoreMap[p.id]));
    const criteria: Record<string, number | null> = {};
    for (const c of CRITERIA) {
      criteria[c.key] = finiteMean(scored.map(p => scoreValue(scoreMap[p.id], c.key)).filter((v): v is number => v !== null));
    }
    const series = {
      likeness: finiteMean(scored.map(p => seriesAverage(scoreMap[p.id], 'likeness')).filter((v): v is number => v !== null)),
      quality: finiteMean(scored.map(p => seriesAverage(scoreMap[p.id], 'quality')).filter((v): v is number => v !== null)),
    };
    const rowsForArm = rendered.map(p => rowById.get(p.id)!).filter(Boolean);
    return {
      id: arm.id, label: arm.label, kind: arm.kind, renders: rendered.length, scored: scored.length,
      series, criteria,
      arKl: finiteMean(rowsForArm.map(r => r.ar_kl ?? NaN)),
      narDrift: finiteMean(rowsForArm.map(r => r.nar_drift ?? NaN)),
      diction: finiteMean(rowsForArm.map(r => r.diction?.mean ?? NaN)),
    };
  });

  const tracks = panelTracksFor(manifest);
  const armIds = new Set(manifest.arms.map(a => a.id));
  const primary = manifest.primary;
  let comparison: EvalAnalysis['comparison'] = null;
  if (armIds.has(primary.arm) && armIds.has(primary.reference) && primary.arm !== primary.reference) {
    const pairedTracks: string[] = [];
    const deltasByCriterion = new Map<string, number[]>();
    for (const c of CRITERIA) deltasByCriterion.set(c.key, []);
    const seriesDeltas = { likeness: [] as number[], quality: [] as number[] };
    for (const track of tracks) {
      const mine = planned.filter(p => p.trackId === track.id && p.arm === primary.arm && scoreComplete(scoreMap[p.id]));
      const ref = planned.filter(p => p.trackId === track.id && p.arm === primary.reference && scoreComplete(scoreMap[p.id]));
      if (!mine.length || !ref.length) continue;
      pairedTracks.push(track.id);
      const perTrackCriteria: Record<string, number> = {};
      for (const c of CRITERIA) {
        const a = finiteMean(mine.map(p => scoreValue(scoreMap[p.id], c.key)).filter((v): v is number => v !== null));
        const b = finiteMean(ref.map(p => scoreValue(scoreMap[p.id], c.key)).filter((v): v is number => v !== null));
        if (a === null || b === null) continue;
        perTrackCriteria[c.key] = a - b;
        deltasByCriterion.get(c.key)!.push(a - b);
      }
      for (const series of ['likeness', 'quality'] as const) {
        const keys = series === 'likeness' ? LIKENESS_CRITERIA : QUALITY_CRITERIA;
        const vals = keys.map(k => perTrackCriteria[k]).filter((v): v is number => v !== undefined);
        if (vals.length === keys.length) seriesDeltas[series].push(finiteMean(vals)!);
      }
    }
    if (pairedTracks.length) {
      const criteria: NonNullable<EvalAnalysis['comparison']>['criteria'] = {};
      for (const c of CRITERIA) {
        const armMean = armSummaries.find(a => a.id === primary.arm)?.criteria[c.key] ?? null;
        const refMean = armSummaries.find(a => a.id === primary.reference)?.criteria[c.key] ?? null;
        criteria[c.key] = { arm: armMean, reference: refMean, delta: bootstrapCI(deltasByCriterion.get(c.key)!) };
      }
      comparison = {
        arm: primary.arm, reference: primary.reference, tracks: pairedTracks.length,
        likeness: bootstrapCI(seriesDeltas.likeness),
        quality: bootstrapCI(seriesDeltas.quality),
        criteria,
      };
    }
  }

  const reasons: string[] = [];
  let status: EvalAnalysis['status'];
  if (!gatesPassed) {
    status = 'fail';
    if (gateFailures.length) reasons.push(`${gateFailures.length} render(s) failed a T0 gate`);
    if (missing.length) reasons.push(`${missing.length} planned render(s) missing`);
  } else if (memorization.flag === 'critical') {
    status = 'fail';
    const worst = memorization.hits[0]!;
    const flagged = memorization.hits.filter(h => h.seconds > MEMORIZATION_FLAG_SEC).length;
    reasons.push(`${flagged} render(s) replay a contiguous training code run over ${MEMORIZATION_FLAG_SEC}s (max ${worst.seconds.toFixed(1)}s in ${worst.id} vs ${worst.matchId})`);
  } else if (!comparison || incompleteScores.length) {
    status = 'incomplete';
    if (incompleteScores.length) reasons.push(`${incompleteScores.length}/${planned.length} renders still need a complete ear score`);
    if (!comparison) reasons.push('no paired scored tracks between the two arms yet');
  } else if (manifest.mode === 'noise-floor') {
    const maxNoise = primary.maxNoise ?? 0.3;
    const { mean, lo, hi } = comparison.likeness;
    const within = Math.abs(mean) < maxNoise && lo <= 0 && hi >= 0;
    status = within ? 'pass' : 'fail';
    reasons.push(`likeness delta ${mean.toFixed(2)} (95% CI ${lo.toFixed(2)} to ${hi.toFixed(2)}) ${within ? 'is within' : 'is outside'} the noise floor (|delta| < ${maxNoise}, CI contains 0)`);
  } else {
    const minDelta = primary.minDelta ?? 0.5;
    const maxQualityDrop = primary.maxQualityDrop ?? 0.3;
    const { mean, lo, hi } = comparison.likeness;
    const q = comparison.quality.mean;
    const guardOk = Number.isFinite(q) && q >= -maxQualityDrop
      && QUALITY_CRITERIA.every(k => (comparison!.criteria[k]?.delta.mean ?? 0) >= -0.5);
    const primaryOk = mean >= minDelta && lo > 0;
    status = guardOk && primaryOk ? 'pass' : 'not-demonstrated';
    reasons.push(`likeness delta ${mean.toFixed(2)} (95% CI ${lo.toFixed(2)} to ${hi.toFixed(2)}); need >= ${minDelta} with CI above 0`);
    reasons.push(`quality delta ${Number.isFinite(q) ? q.toFixed(2) : '—'}; need >= -${maxQualityDrop} and no quality criterion below -0.5`);
  }
  const summary = status === 'incomplete'
    ? `Incomplete: ${reasons.join('; ')}.`
    : status === 'pass'
      ? `Pass: ${reasons.join('; ')}.`
      : status === 'fail'
        ? `Fail: ${reasons.join('; ')}.`
        : `Not demonstrated: ${reasons.join('; ')}.`;

  return {
    id: manifest.id, mode: manifest.mode, status: status!, reasons,
    coverage: { planned: planned.length, rendered: planned.length - missing.length, missing, scored: scoredIds.length, incompleteScores },
    gates: { passed: gatesPassed, failures: gateFailures },
    arms: armSummaries,
    comparison,
    memorization,
    verdict: { status: status!, summary },
  };
}

// ── Score sheet (blinded per track) ───────────────────────────────────────

export interface StudyTrack {
  id: string;
  round: number;
  group: string;
  order: number;
  label: string;
  sublabel?: string;
  x?: number;
  reference?: boolean;
  file: string;
}

export interface Study {
  id: string;
  title: string;
  intro: string;
  criteria: typeof STUDY_CRITERIA;
  series: Record<string, { name: string; color: string }>;
  roundNames: Record<string, string>;
  axis: Record<string, string>;
  pickLabel: string;
  tracks: StudyTrack[];
}

/** Blind study: arm names and takes are hidden; order is shuffled per track. */
export function buildStudy(manifest: EvalManifest): Study {
  const planned = plannedRenders(manifest);
  const tracks = panelTracksFor(manifest);
  const out: StudyTrack[] = [];
  let order = 0;
  tracks.forEach((track, ti) => {
    const group = `${String(ti + 1).padStart(2, '0')} · ${track.title ?? track.id}`;
    const mine = planned.filter(p => p.trackId === track.id);
    const rng = mulberry32(parseInt(sha256Hex(`${manifest.id}:${track.id}`).slice(0, 8), 16));
    const shuffled = [...mine];
    for (let i = shuffled.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [shuffled[i], shuffled[j]] = [shuffled[j]!, shuffled[i]!];
    }
    shuffled.forEach((p, k) => {
      out.push({
        id: p.id, round: 1, group, order: ++order,
        label: `Version ${k + 1}`, sublabel: track.family, x: k + 1, reference: false,
        file: `renders/${p.id}.wav`,
      });
    });
  });
  return {
    id: manifest.id,
    title: manifest.title ?? `YuE2 eval · ${manifest.id}`,
    intro: manifest.intro ?? 'Play each version, score it 1-5 on every criterion, and save scores.json beside the page.',
    criteria: STUDY_CRITERIA,
    series: {
      likeness: { name: 'Likeness', color: 'var(--accent)' },
      quality: { name: 'Quality', color: 'var(--warn)' },
    },
    roundNames: { '1': manifest.title ?? 'Rung 1' },
    axis: { '1': 'Version' },
    pickLabel: 'Preferred version',
    tracks: out,
  };
}

// ── Markdown report ───────────────────────────────────────────────────────

const fmt = (v: number | null | undefined, digits = 2): string =>
  v === null || v === undefined || !Number.isFinite(v) ? '—' : v.toFixed(digits);

/** Human-readable report for one experiment folder. */
export function renderMarkdown(analysis: EvalAnalysis, manifest: EvalManifest): string {
  const lines: string[] = [];
  lines.push(`# YuE2 eval · ${manifest.id}`, '');
  lines.push(`- Mode: \`${manifest.mode}\``);
  lines.push(`- Engine commit: \`${manifest.engineCommit}\``);
  lines.push(`- Panel: \`${manifest.panelHash.slice(0, 16)}…\` (${manifest.panelTrackIds.length} tracks x ${manifest.arms.length} arms x ${manifest.takes} takes = ${analysis.coverage.planned} renders)`);
  lines.push(`- Coverage: ${analysis.coverage.rendered}/${analysis.coverage.planned} rendered, ${analysis.coverage.scored}/${analysis.coverage.planned} fully scored`);
  lines.push('');

  lines.push('## Verdict', '', `**${analysis.verdict.status}** — ${analysis.verdict.summary}`, '');
  if (analysis.status === 'incomplete') {
    lines.push('Score the blind sheet `index.html` in this folder, save `scores.json` beside it, then re-run `yue2-eval report <folder>` to compute the comparison.', '');
  }

  lines.push('## T0 gates', '');
  if (analysis.gates.passed) lines.push('All planned renders exist and pass the duration, silence and clipping checks.', '');
  else {
    lines.push('| Render | Failure |', '|---|---|');
    for (const f of analysis.gates.failures) lines.push(`| ${f.id} | ${f.reasons.join('; ')} |`);
    for (const id of analysis.coverage.missing) lines.push(`| ${id} | missing render |`);
    lines.push('');
  }

  lines.push('## Memorisation', '');
  const mem = analysis.memorization;
  if (!mem.checked) {
    lines.push('Not checked: no training code sequence or render semantic sidecar was available.', '');
  } else {
    lines.push(`Longest common contiguous code run between each render and any training song (${CODEC_FRAME_HZ} Hz codec frames). Warn above ${mem.warnSec}s, fail above ${mem.flagSec}s.`, '');
    lines.push('| Arm | Checked | Max replay (s) | Mean replay (s) | Flagged |', '|---|---|---|---|---|');
    for (const a of mem.arms) {
      lines.push(`| ${a.id} | ${a.checked} | ${fmt(a.maxSec)} | ${fmt(a.meanSec)} | ${a.flagged} |`);
    }
    lines.push('');
    if (mem.hits.length) {
      lines.push('| Render | Arm | Match | Replay (s) |', '|---|---|---|---|');
      for (const h of mem.hits.slice(0, 12)) {
        lines.push(`| ${h.id} | ${h.arm} | ${h.matchId} | ${h.seconds.toFixed(1)} |`);
      }
      lines.push('');
    }
  }

  lines.push('## Arm summary', '');
  lines.push('| Arm | Kind | Renders | Scored | Likeness | Quality | `ar_kl` | `nar_drift` | Diction |');
  lines.push('|---|---|---|---|---|---|---|---|---|');
  for (const a of analysis.arms) {
    lines.push(`| ${a.label} (\`${a.id}\`) | ${a.kind} | ${a.renders} | ${a.scored} | ${fmt(a.series.likeness)} | ${fmt(a.series.quality)} | ${fmt(a.arKl)} | ${fmt(a.narDrift)} | ${fmt(a.diction, 3)} |`);
  }
  lines.push('');

  lines.push('### Scores by criterion', '');
  lines.push(`| Arm | ${CRITERIA.map(c => c.key).join(' | ')} |`);
  lines.push(`|---|${CRITERIA.map(() => '---').join('|')}|`);
  for (const a of analysis.arms) lines.push(`| ${a.label} | ${CRITERIA.map(c => fmt(a.criteria[c.key])).join(' | ')} |`);
  lines.push('');

  lines.push('## Paired delta and interval', '');
  if (!analysis.comparison) {
    lines.push('No paired scored tracks yet.', '');
  } else {
    const c = analysis.comparison;
    lines.push(`Pairing: \`${c.arm}\` minus \`${c.reference}\`, averaged per track (${c.tracks} paired tracks), 95% bootstrap interval over tracks.`, '');
    lines.push('| Measure | Delta | 95% CI | n |', '|---|---|---|---|');
    for (const series of ['likeness', 'quality'] as const) {
      const d = c[series];
      lines.push(`| ${series} | ${fmt(d.mean)} | ${fmt(d.lo)} to ${fmt(d.hi)} | ${d.n} |`);
    }
    for (const crit of CRITERIA) {
      const d = c.criteria[crit.key]?.delta;
      if (d) lines.push(`| ${crit.key} | ${fmt(d.mean)} | ${fmt(d.lo)} to ${fmt(d.hi)} | ${d.n} |`);
    }
    lines.push('');
  }

  lines.push('## Limits', '');
  lines.push('- Ear scores are the user\'s blind 1-5 scoring of the sheet; automated meters and aligner diction are read as T1/T3 only and never as a quality claim.');
  lines.push('- The memorisation check reads the planner code sequence saved beside each render; it only compares code runs, not audio fingerprints.');
  lines.push('');
  return lines.join('\n');
}
