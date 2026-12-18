// training/flashTrain.ts — models, paths, recipe validation and argv for
// `ace-train flash-prepare` / `flash-lm-train` (Training Studio target `flash`).
//
// Defaults live in contracts/flashTraining.ts and nowhere else. The CLI is
// documented in engine/docs/ARCHITECTURE.md; run control (resume, pause, STOP)
// in docs/dev/training-internals.md.

import fs from 'node:fs';
import path from 'node:path';
import { config, PORTABLE_MODE, PROJECT_ROOT } from '../../config.js';
import {
  FLASH_ADAPTER_DIR, FLASH_LOKR_LIMIT, FLASH_PARALLEL_PREVIEW_MIN_VRAM_MB, FLASH_PREVIEW_DEFAULTS, FLASH_RECIPE_DEFAULTS,
  FLASH_LEGACY_ABC_SETTINGS, FLASH_PRESET_PASSES, flashSaveEveryFor, flashStepsForPasses,
  type FlashPreviewOptions, type FlashRecipe,
} from '../../contracts/flashTraining.js';
import { datasetDir } from './paths.js';
import { resolveYue2TokenizerModel } from './yue2Tokenize.js';

// ── models ───────────────────────────────────────────────────────────────

/** Registry file ids (flash-lm-training pack) and the file names they land as. */
const LM_FILE = 'flash-lm-bf16.gguf';
const HEAD_FILE = 'flash-token-head-f16.gguf';
/** The Flash decoder (registry `flash-decoder-f16`); the MS2 latent encoder renders its low band. */
const DECODER_FILE = 'flash-decoder-f16.gguf';
export const flashRegistryPath = () => path.join(PROJECT_ROOT, 'server', ...(PORTABLE_MODE ? ['data'] : ['src', 'data']), 'model-registry.json');

export function flashLatentEncoders(): Array<{ id: string; name: string; installed: boolean }> {
  const registry = JSON.parse(fs.readFileSync(flashRegistryPath(), 'utf8')) as { files: Array<{ id: string; displayName: string; role: string; variant?: string; subdir?: string; filename: string }> };
  return registry.files.filter(f => f.role === 'flash' && f.variant === 'latent-encoder').map(f => ({
    id: f.id, name: f.displayName, installed: fs.existsSync(path.join(config.aceServer.models, f.subdir ?? '', f.filename)),
  }));
}

const flashDirs = (modelsDir = config.aceServer.models): string[] => [path.join(modelsDir, 'flash'), modelsDir];

function findFile(name: string, modelsDir?: string): string {
  for (const dir of flashDirs(modelsDir)) {
    const file = path.join(dir, name);
    if (fs.existsSync(file)) return file;
  }
  return '';
}

export interface FlashTrainModels { lm: string; mert: string; head: string; decoder: string }

/** The three training files; an empty string is a missing one. The LM is the converter's F16 file,
 *  which the registry ships as `flash-lm-bf16` (HOTSTEP-1583). */
export function resolveFlashTrainModels(modelsDir?: string): FlashTrainModels {
  return { lm: findFile(LM_FILE, modelsDir), mert: resolveYue2TokenizerModel('v9'), head: findFile(HEAD_FILE, modelsDir), decoder: findFile(DECODER_FILE, modelsDir) };
}

/** Registry ids of the pack files that are not installed (empty = ready). `need` limits the check to a stage. */
export function missingFlashModels(need: 'prepare' | 'train' | 'all' = 'all', models = resolveFlashTrainModels()): string[] {
  const out: string[] = [];
  if (need !== 'train' && !models.mert) out.push('yue2-tok-f16');
  if (need !== 'train' && !models.head) out.push('flash-token-head-f16');
  if (need !== 'prepare' && !models.lm) out.push('flash-lm-bf16');
  return out;
}

// ── paths ────────────────────────────────────────────────────────────────

/** The prepared corpus (flash-prepare's --out): inside the dataset's own training folder. */
export function flashCorpusDir(slug: string): string { return path.join(datasetDir(slug), 'flash-corpus'); }

/** Where every Flash LM run lives, one level above a run folder; the generation picker lists it. */
export function flashAdapterRoot(): string { return path.join(config.aceServer.adapters, FLASH_ADAPTER_DIR); }

export function flashRunDir(run: string): string {
  if (!/^[A-Za-z0-9._-]{1,128}$/.test(run) || run === '.' || run === '..') throw new Error('Bad run name');
  return path.join(flashAdapterRoot(), run);
}

export function flashDitRunDir(run: string): string {
  if (!/^[A-Za-z0-9._-]{1,128}$/.test(run) || run === '.' || run === '..') throw new Error('Bad run name');
  return path.join(config.aceServer.adapters, 'flash-dit-adapters', run);
}

export function newFlashRunName(slug: string, now = new Date()): string {
  const p = (n: number) => String(n).padStart(2, '0');
  return `${slug.slice(0, 48)}-${now.getFullYear()}${p(now.getMonth() + 1)}${p(now.getDate())}-${p(now.getHours())}${p(now.getMinutes())}${p(now.getSeconds())}`;
}

/** adapter-stepNNNNNN.safetensors / state-stepNNNNNN.bin, as the trainer names them. */
export const flashAdapterFile = (dir: string, step: number) => path.join(dir, `adapter-step${String(step).padStart(6, '0')}.safetensors`);
export const flashStateFile = (dir: string, step: number) => path.join(dir, `state-step${String(step).padStart(6, '0')}.bin`);

// ── recipe ───────────────────────────────────────────────────────────────

const RANGES = {
  steps: [1, 20_000, true], saveEvery: [1, 20_000, true], rank: [1, 256, true], alpha: [0.001, 1024, false],
  lokrDim: [1, FLASH_LOKR_LIMIT, true], lokrFactor: [-1, FLASH_LOKR_LIMIT, true],
  learningRate: [1e-7, 1e-2, false], weightDecay: [0, 1, false], warmup: [0, 10_000, true], window: [2, 2048, true],
  seed: [0, 2 ** 31 - 1, true], holdout: [0, 50, true], abcDropout: [0, 1, false], scoreEvery: [0, 1000, true],
} as const satisfies Record<string, readonly [number, number, boolean]>;

function num(input: Record<string, unknown>, key: keyof typeof RANGES, fallback: number): number {
  const raw = input[key];
  if (raw === undefined || raw === null) return fallback;
  const [lo, hi, whole] = RANGES[key];
  if (typeof raw !== 'number' || !Number.isFinite(raw) || raw < lo || raw > hi || (whole && !Number.isInteger(raw))) {
    throw new Error(`${key} must be ${whole ? 'a whole number' : 'a number'} from ${lo} to ${hi}`);
  }
  return raw;
}

/** The request's recipe, validated, with the T2 defaults filled in. Steps default to ten passes over
 *  the prepared tokens (`tokens`), else the contract's flat default; saveEvery to a quarter of the steps. */
export function resolveFlashRecipe(input: unknown, prepared?: { tokens: number; hasTopK: boolean; songs: number; hasAbc?: boolean } | null): FlashRecipe {
  const b = (input && typeof input === 'object' && !Array.isArray(input) ? input : {}) as Record<string, unknown>;
  const window = num(b, 'window', FLASH_RECIPE_DEFAULTS.window);
  const scoreEvery = num(b, 'scoreEvery', FLASH_RECIPE_DEFAULTS.scoreEvery);
  if (scoreEvery === 1) throw new Error('scoreEvery must be 0 (off) or at least 2, so music steps remain');
  const defaultSteps = prepared && prepared.tokens > 0
    ? flashStepsForPasses(prepared.tokens, window, FLASH_PRESET_PASSES.balanced, prepared.hasAbc ? scoreEvery : 0)
    : FLASH_RECIPE_DEFAULTS.steps;
  const steps = num(b, 'steps', defaultSteps);
  const saveEvery = num(b, 'saveEvery', Math.min(steps, flashSaveEveryFor(steps)));
  if (saveEvery > steps) throw new Error('saveEvery cannot exceed steps');
  const depth = b.depth ?? FLASH_RECIPE_DEFAULTS.depth;
  if (depth !== 1 && depth !== 2 && depth !== 3) throw new Error('depth must be 1, 2 or 3');
  const targets = b.targets ?? FLASH_RECIPE_DEFAULTS.targets;
  if (targets !== 'hard' && targets !== 'soft') throw new Error('targets must be hard or soft');
  if (targets === 'soft' && prepared && !prepared.hasTopK) throw new Error('Soft targets need the head\'s top-8 files; prepare the dataset again');
  const holdout = num(b, 'holdout', FLASH_RECIPE_DEFAULTS.holdout);
  if (prepared && prepared.songs > 0 && holdout >= prepared.songs) throw new Error(`holdout must leave at least one of the ${prepared.songs} songs to train on`);
  const adapterType = b.adapterType ?? FLASH_RECIPE_DEFAULTS.adapterType;
  if (adapterType !== 'lora' && adapterType !== 'lokr' && adapterType !== 'dora') throw new Error('adapterType must be lora, lokr or dora');
  if (adapterType === 'dora' && typeof b.alpha === 'number' && b.alpha <= 0) throw new Error('DoRA needs alpha above 0');
  const lokrDim = adapterType === 'lokr' ? num(b, 'lokrDim', FLASH_RECIPE_DEFAULTS.lokrDim) : FLASH_RECIPE_DEFAULTS.lokrDim;
  const lokrFactor = adapterType === 'lokr' ? num(b, 'lokrFactor', FLASH_RECIPE_DEFAULTS.lokrFactor) : FLASH_RECIPE_DEFAULTS.lokrFactor;
  if (lokrFactor === 0) throw new Error('lokrFactor must be -1 or a positive whole number');
  return {
    steps, saveEvery, rank: adapterType === 'lokr' ? FLASH_RECIPE_DEFAULTS.rank : num(b, 'rank', FLASH_RECIPE_DEFAULTS.rank),
    alpha: num(b, 'alpha', FLASH_RECIPE_DEFAULTS.alpha), adapterType, lokrDim, lokrFactor,
    learningRate: num(b, 'learningRate', FLASH_RECIPE_DEFAULTS.learningRate), weightDecay: num(b, 'weightDecay', FLASH_RECIPE_DEFAULTS.weightDecay),
    warmup: num(b, 'warmup', FLASH_RECIPE_DEFAULTS.warmup), window, depth, seed: num(b, 'seed', FLASH_RECIPE_DEFAULTS.seed), holdout, targets,
    abcDropout: num(b, 'abcDropout', FLASH_RECIPE_DEFAULTS.abcDropout), scoreEvery,
  };
}

/** The request's preview block, defaults filled and ranges checked. */
export function resolveFlashPreview(input: unknown): FlashPreviewOptions {
  const b = (input && typeof input === 'object' && !Array.isArray(input) ? input : {}) as Record<string, unknown>;
  const flag = (key: 'enabled' | 'parallel' | 'baseline'): boolean => {
    const v = b[key] ?? FLASH_PREVIEW_DEFAULTS[key];
    if (typeof v !== 'boolean') throw new Error(`preview.${key} must be true or false`);
    return v;
  };
  const adapterScale = b.adapterScale ?? FLASH_PREVIEW_DEFAULTS.adapterScale;
  if (typeof adapterScale !== 'number' || !Number.isFinite(adapterScale) || adapterScale < 0 || adapterScale > 2) throw new Error('preview.adapterScale must be from 0 to 2');
  const seed = b.seed ?? FLASH_PREVIEW_DEFAULTS.seed;
  if (typeof seed !== 'number' || !Number.isInteger(seed) || seed < 0 || seed > 2 ** 32 - 1) throw new Error('preview.seed must be a whole number from 0 to 4294967295');
  const songId = b.songId;
  if (songId !== undefined && (typeof songId !== 'string' || !songId || songId.length > 128)) throw new Error('preview.songId must be a sample id');
  return { enabled: flag('enabled'), parallel: flag('parallel'), baseline: flag('baseline'), adapterScale, seed, ...(songId ? { songId } : {}) };
}

/** Steps and the save cadence may change on a resume; everything else the state's identity line checks. */
export function resumeRecipe(stored: FlashRecipe, asked: Partial<FlashRecipe> | undefined): FlashRecipe {
  const steps = asked?.steps ?? stored.steps;
  const saveEvery = asked?.saveEvery ?? stored.saveEvery;
  if (!Number.isInteger(steps) || steps < 1 || steps > RANGES.steps[1]) throw new Error(`steps must be a whole number from 1 to ${RANGES.steps[1]}`);
  if (!Number.isInteger(saveEvery) || saveEvery < 1 || saveEvery > steps) throw new Error('saveEvery must be from 1 to steps');
  return { ...stored, steps, saveEvery };
}

/** On a resume only whether previews run, and whether beside training, may change. The seed, strength, track and
 *  baseline are what the run's earlier takes were rendered with, so every rung stays comparable. */
export function resumePreview(stored: FlashPreviewOptions, asked: unknown): FlashPreviewOptions {
  const merged = resolveFlashPreview({ ...stored, ...(asked && typeof asked === 'object' && !Array.isArray(asked) ? asked : {}) });
  return { ...stored, enabled: merged.enabled, parallel: merged.parallel };
}

// ── preview mode ─────────────────────────────────────────────────────────

/** Previews render beside training when the card holds both (measured peaks, contracts/flashTraining.ts), else they pause it. */
export function flashPreviewMode(preview: Pick<FlashPreviewOptions, 'enabled' | 'parallel'>, vramMB: number | null): 'parallel' | 'pause' | 'off' {
  if (!preview.enabled) return 'off';
  return preview.parallel && vramMB !== null && vramMB >= FLASH_PARALLEL_PREVIEW_MIN_VRAM_MB ? 'parallel' : 'pause';
}

/** The next save a pause-mode segment stops at, after `from`; 0 when the run reaches its last step first. */
export function nextFlashPause(from: number, saveEvery: number, steps: number): number {
  const next = (Math.floor(from / saveEvery) + 1) * saveEvery;
  return next < steps ? next : 0;
}

// ── argv ─────────────────────────────────────────────────────────────────

export function buildFlashPrepareArgs(o: { dataset: string; out: string; mert: string; head: string; planLm?: string; latent?: { encoderId: string; registry: string; models: string; decoder?: string } }): string[] {
  const args = ['flash-prepare', '--dataset', o.dataset, '--out', o.out, '--mert', o.mert, '--head', o.head];
  if (o.latent) args.push('--latent-encoder', o.latent.encoderId, '--model-registry', o.latent.registry, '--models', o.latent.models);
  if (o.latent?.decoder) args.push('--decoder', o.latent.decoder);
  if (o.planLm) args.push('--plan-lm', o.planLm);
  return args;
}

type FlashAdapterRecipe = Pick<FlashRecipe, 'adapterType' | 'lokrDim' | 'lokrFactor'>;

function flashAdapterArgs(recipe?: FlashAdapterRecipe): string[] {
  const type = recipe?.adapterType ?? FLASH_RECIPE_DEFAULTS.adapterType;
  const args = ['--adapter-type', type];
  if (type === 'lokr') {
    args.push('--lokr-dim', String(recipe?.lokrDim ?? FLASH_RECIPE_DEFAULTS.lokrDim),
      '--lokr-factor', String(recipe?.lokrFactor ?? FLASH_RECIPE_DEFAULTS.lokrFactor));
  }
  return args;
}

export function buildFlashTrainArgs(o: {
  lm: string; corpus: string; out: string; recipe: FlashRecipe; resumeState?: string; pauseAt?: number; trigger?: string;
}): string[] {
  const r = o.recipe;
  const args = ['flash-lm-train', '--lm', o.lm, '--corpus', o.corpus, '--out', o.out,
    '--holdout', String(r.holdout), '--rank', String(r.rank), '--alpha', String(r.alpha),
    '--lr', String(r.learningRate), '--wd', String(r.weightDecay), '--warmup', String(r.warmup),
    '--steps', String(r.steps), '--save-every', String(r.saveEvery), '--window', String(r.window),
    '--depth', String(r.depth), '--seed', String(r.seed),
    '--abc-dropout', String(r.abcDropout ?? FLASH_LEGACY_ABC_SETTINGS.abcDropout), '--score-every', String(r.scoreEvery ?? FLASH_LEGACY_ABC_SETTINGS.scoreEvery), '--stats-every', '10'];
  args.push(...flashAdapterArgs(r));
  if (o.trigger) args.push('--trigger', o.trigger);
  if (r.targets === 'soft') args.push('--soft');
  if (o.resumeState) args.push('--resume', o.resumeState);
  if (o.pauseAt) args.push('--pause-at', String(o.pauseAt));
  return args;
}

export const FLASH_DIT_RECIPE = { rank: 16, alpha: 16, learningRate: 0.0001, weightDecay: 0, warmup: 50, steps: 2000, saveEvery: 250, window: 768, accum: 1, seed: 1 } as const;

export function buildFlashDitTrainArgs(o: { dit: string; lm: string; corpus: string; out: string; recipe?: Pick<FlashRecipe, 'steps' | 'saveEvery'> & FlashAdapterRecipe; resumeState?: string; pauseAt?: number; trigger?: string }): string[] {
  const r = FLASH_DIT_RECIPE;
  const args = ['flash-dit-train', '--dit', o.dit, '--lm', o.lm, '--corpus', o.corpus, '--out', o.out,
    '--rank', String(r.rank), '--alpha', String(r.alpha), '--lr', String(r.learningRate), '--wd', String(r.weightDecay),
    '--warmup', String(r.warmup), '--steps', String(o.recipe?.steps ?? r.steps), '--save-every', String(o.recipe?.saveEvery ?? r.saveEvery), '--window', String(r.window),
    '--accum', String(r.accum), '--seed', String(r.seed), '--stats-every', '10', ...flashAdapterArgs(o.recipe)];
  if (o.trigger) args.push('--trigger', o.trigger);
  if (o.resumeState) args.push('--resume', o.resumeState);
  if (o.pauseAt) args.push('--pause-at', String(o.pauseAt));
  return args;
}

export const resolveFlashDitModel = () => findFile('flash-dit-bf16.gguf');

/** Preserve only present, finite trainer diagnostics (including zero and false). */
export function flashStepStats(ev: Record<string, unknown>): import('../../contracts/flashTraining.js').FlashStepStats {
  const stats: import('../../contracts/flashTraining.js').FlashStepStats = {};
  for (const key of ['grad_norm', 'adapter_norm', 't', 'prefix'] as const) {
    if (typeof ev[key] === 'number' && Number.isFinite(ev[key])) stats[key] = ev[key];
  }
  if (typeof ev.abc === 'boolean') stats.abc = ev.abc;
  return stats;
}

