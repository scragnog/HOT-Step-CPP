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
  FLASH_JOINT_PARALLEL_PREVIEW_MIN_VRAM_MB, type FlashDitMode,
  FLASH_ADAPTER_DIR, FLASH_LOKR_LIMIT, FLASH_PARALLEL_PREVIEW_MIN_VRAM_MB, FLASH_PREVIEW_DEFAULTS, FLASH_RECIPE_DEFAULTS, flashHoldoutFor,
  FLASH_LEGACY_ABC_SETTINGS, FLASH_PRESET_PASSES, FLASH_RERANK_STRENGTH, flashLmFamily, flashSaveEveryFor, flashStepsForPasses, flashStepsWithCadence,
  type FlashPassPreset, type FlashPlanMeterPoint, type FlashPreviewOptions, type FlashRecipe, type FlashTrainingLm,
} from '../../contracts/flashTraining.js';
import type { RegistryFileEntry } from '../../contracts/modelManager.js';
import { datasetDir } from './paths.js';
import { resolveYue2TokenizerModel } from './yue2Tokenize.js';
import { FLASH_COPY_LIMIT } from '../backends/flash/copyGuard.js';

// ── models ───────────────────────────────────────────────────────────────

/** Registry file ids (flash-lm-training pack) and the file names they land as. */
export const FLASH_STOCK_LM = 'flash-lm-bf16.gguf';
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

/** Discover installed Flash LMs without asking the engine, which can be suspended during training. */
export function flashTrainingLms(modelsDir = config.aceServer.models): Array<FlashTrainingLm & { file: string }> {
  const { files } = JSON.parse(fs.readFileSync(flashRegistryPath(), 'utf8')) as { files: RegistryFileEntry[] };
  const stockFamily = flashLmFamily(FLASH_STOCK_LM);
  const priority = (name: string) => name === FLASH_STOCK_LM ? 0 : flashLmFamily(name) === stockFamily ? 1 : 2;
  return files.flatMap(entry => {
    if (entry.role !== 'flash' || entry.variant !== 'lm' || !entry.filename.toLowerCase().endsWith('.gguf')) return [];
    const file = [path.join(modelsDir, entry.subdir ?? 'flash', entry.filename), path.join(modelsDir, entry.filename)]
      .find(candidate => fs.statSync(candidate, { throwIfNoEntry: false })?.isFile());
    return file ? [{ filename: entry.filename, name: entry.displayName, file }] : [];
  }).sort((a, b) => priority(a.filename) - priority(b.filename));
}

export interface FlashTrainModels { mert: string; head: string; decoder: string }

export function resolveFlashTrainModels(modelsDir?: string): FlashTrainModels {
  return { mert: resolveYue2TokenizerModel('v9'), head: findFile(HEAD_FILE, modelsDir), decoder: findFile(DECODER_FILE, modelsDir) };
}

export function missingFlashPrepareModels(models = resolveFlashTrainModels()): string[] {
  const out: string[] = [];
  if (!models.mert) out.push('yue2-tok-f16');
  if (!models.head) out.push('flash-token-head-f16');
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
  ditSteps: [1, 20_000, true], ditSaveEvery: [1, 20_000, true],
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
 *  the prepared tokens (`tokens`), else the contract's flat default; saveEvery to a quarter of the steps.
 *  Plan & score defaults to on when `scoredTrainingSongs` finds a scored song outside the hold-out;
 *  an explicit `planScore` is kept as sent. */
export function resolveFlashRecipe(input: unknown, prepared?: { tokens: number; hasTopK: boolean; songs: number; hasAbc?: boolean } | null,
  scoredTrainingSongs?: (recipe: Pick<FlashRecipe, 'holdout' | 'window'>) => number,
  passPreset: FlashPassPreset = 'balanced'): FlashRecipe {
  const b = (input && typeof input === 'object' && !Array.isArray(input) ? input : {}) as Record<string, unknown>;
  const window = num(b, 'window', FLASH_RECIPE_DEFAULTS.window);
  const historyDropout = b.historyDropout === undefined ? FLASH_RECIPE_DEFAULTS.historyDropout : b.historyDropout;
  if (typeof historyDropout !== 'number' || !(historyDropout >= 0 && historyDropout < 1)) {
    throw new Error('historyDropout must be a number from 0 to below 1');
  }
  const scoreEvery = num(b, 'scoreEvery', FLASH_RECIPE_DEFAULTS.scoreEvery);
  if (scoreEvery === 1) throw new Error('scoreEvery must be 0 (off) or at least 2, so music steps remain');
  const defaultSteps = prepared && prepared.tokens > 0
    ? flashStepsForPasses(prepared.tokens, window, FLASH_PRESET_PASSES[passPreset], prepared.hasAbc ? scoreEvery : 0)
    : FLASH_RECIPE_DEFAULTS.steps;
  const steps = num(b, 'steps', defaultSteps);
  const saveEvery = num(b, 'saveEvery', Math.min(steps, flashSaveEveryFor(steps)));
  if (saveEvery > steps) throw new Error('saveEvery cannot exceed steps');
  const depth = b.depth ?? FLASH_RECIPE_DEFAULTS.depth;
  if (depth !== 1 && depth !== 2 && depth !== 3) throw new Error('depth must be 1, 2 or 3');
  const targets = b.targets ?? FLASH_RECIPE_DEFAULTS.targets;
  if (targets !== 'hard' && targets !== 'soft') throw new Error('targets must be hard or soft');
  if (targets === 'soft' && prepared && !prepared.hasTopK) throw new Error('Soft targets need the head\'s top-8 files; prepare the dataset again');
  const holdout = num(b, 'holdout', flashHoldoutFor(prepared?.songs));
  if (prepared && prepared.songs > 0 && holdout >= prepared.songs) throw new Error(`holdout must leave at least one of the ${prepared.songs} songs to train on`);
  const adapterType = b.adapterType ?? FLASH_RECIPE_DEFAULTS.adapterType;
  if (adapterType !== 'lora' && adapterType !== 'lokr' && adapterType !== 'dora') throw new Error('adapterType must be lora, lokr or dora');
  if (adapterType === 'dora' && typeof b.alpha === 'number' && b.alpha <= 0) throw new Error('DoRA needs alpha above 0');
  const lokrDim = adapterType === 'lokr' ? num(b, 'lokrDim', FLASH_RECIPE_DEFAULTS.lokrDim) : FLASH_RECIPE_DEFAULTS.lokrDim;
  const lokrFactor = adapterType === 'lokr' ? num(b, 'lokrFactor', FLASH_RECIPE_DEFAULTS.lokrFactor) : FLASH_RECIPE_DEFAULTS.lokrFactor;
  if (lokrFactor === 0) throw new Error('lokrFactor must be -1 or a positive whole number');
  const rerank = b.rerank ?? FLASH_RECIPE_DEFAULTS.rerank;
  if (typeof rerank !== 'boolean') throw new Error('rerank must be true or false');
  const planScore = b.planScore;
  if (planScore !== undefined && (!planScore || typeof planScore !== 'object'
      || typeof (planScore as FlashRecipe['planScore'])?.enabled !== 'boolean')) {
    throw new Error('planScore.enabled must be true or false');
  }
  const planEnabled = (planScore as FlashRecipe['planScore'])?.enabled;
  if (planEnabled && prepared && !prepared.hasAbc) throw new Error('Plan & score needs a prepared dataset with ABC scores');
  const planDefault = planScore === undefined && !!prepared?.hasAbc && (scoredTrainingSongs?.({ holdout, window }) ?? 0) > 0;
  const stopOn = b.stopOn === undefined ? FLASH_RECIPE_DEFAULTS.stopOn : b.stopOn;
  if (stopOn !== 'budget' && stopOn !== 'target') throw new Error('stopOn must be budget or target');
  const scoreStop = b.scoreStop ?? true;
  if (typeof scoreStop !== 'boolean') throw new Error('scoreStop must be true or false');
  const ditScoreStop = b.ditScoreStop ?? true;
  if (typeof ditScoreStop !== 'boolean') throw new Error('ditScoreStop must be true or false');
  return {
    ...(planScore === undefined ? planDefault ? { planScore: { enabled: true } } : {} : { planScore: { enabled: planEnabled! } }),
    steps, saveEvery, rank: adapterType === 'lokr' ? FLASH_RECIPE_DEFAULTS.rank : num(b, 'rank', FLASH_RECIPE_DEFAULTS.rank),
    alpha: num(b, 'alpha', FLASH_RECIPE_DEFAULTS.alpha), adapterType, lokrDim, lokrFactor,
    learningRate: num(b, 'learningRate', FLASH_RECIPE_DEFAULTS.learningRate), weightDecay: num(b, 'weightDecay', FLASH_RECIPE_DEFAULTS.weightDecay),
    warmup: num(b, 'warmup', FLASH_RECIPE_DEFAULTS.warmup), window, depth, seed: num(b, 'seed', FLASH_RECIPE_DEFAULTS.seed), holdout, targets, rerank,
    abcDropout: num(b, 'abcDropout', FLASH_RECIPE_DEFAULTS.abcDropout), historyDropout, scoreEvery, stopOn,
    ...(stopOn === 'target' ? { scoreStop, ...(scoreStop ? { ditScoreStop } : {}) } : {}),
    ...ditStepsOf(b, steps),
    ...(adapterType === 'lokr' ? { ditAlpha: lokrDim } : {}),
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
  const lyricsSource = b.lyricsSource;
  if (lyricsSource !== undefined && lyricsSource !== 'dataset') throw new Error("preview.lyricsSource must be 'dataset' or absent");
  return { enabled: flag('enabled'), parallel: flag('parallel'), baseline: flag('baseline'), adapterScale, seed, ...(songId ? { songId } : {}), ...(lyricsSource ? { lyricsSource } : {}) };
}

/** The optional DiT step count and save interval: absent, null or equal to the default leaves them out, so a run
 *  that does not use them keeps the recipe it always had. */
function ditStepsOf(b: Record<string, unknown>, steps: number): Pick<FlashRecipe, 'ditSteps' | 'ditSaveEvery'> {
  const ditSteps = num(b, 'ditSteps', steps);
  if (ditSteps > steps) throw new Error('ditSteps cannot exceed steps');
  const ditSaveEvery = num(b, 'ditSaveEvery', 0);
  if (ditSaveEvery > ditSteps) throw new Error('ditSaveEvery cannot exceed ditSteps');
  return { ...(ditSteps < steps ? { ditSteps } : {}), ...(ditSaveEvery > 0 ? { ditSaveEvery } : {}) };
}

/** Steps, the save cadence, the DiT's step count and save interval, and whether it stops with the LM may change on a resume;
 *  everything else the state's identity line checks. A null DiT value goes back to the default. */
export function resumeRecipe(stored: FlashRecipe, asked: Partial<Record<keyof FlashRecipe, unknown>> | undefined): FlashRecipe {
  const steps = (asked?.steps ?? stored.steps) as number;
  const saveEvery = (asked?.saveEvery ?? stored.saveEvery) as number;
  if (!Number.isInteger(steps) || steps < 1 || steps > RANGES.steps[1]) throw new Error(`steps must be a whole number from 1 to ${RANGES.steps[1]}`);
  if (!Number.isInteger(saveEvery) || saveEvery < 1 || saveEvery > steps) throw new Error('saveEvery must be from 1 to steps');
  const ditScoreStop = asked?.ditScoreStop ?? stored.ditScoreStop;
  if (ditScoreStop !== undefined && typeof ditScoreStop !== 'boolean') throw new Error('ditScoreStop must be true or false');
  const { ditSteps: _s, ditSaveEvery: _e, ...rest } = stored;
  const pick = (key: 'ditSteps' | 'ditSaveEvery') => asked && key in asked ? asked[key] : stored[key];
  return { ...rest, steps, saveEvery, historyDropout: stored.historyDropout ?? 0,
    ...(stored.scoreStop && ditScoreStop !== undefined ? { ditScoreStop } : {}), ...ditStepsOf({ ditSteps: pick('ditSteps'), ditSaveEvery: pick('ditSaveEvery') }, steps) };
}

/** Why a joint run cannot resume with `ditSteps`, or undefined. The DiT's state sits at the LM's step, or behind it
 *  once the DiT had stopped; a stopped DiT cannot start again, but one that is still running may stop sooner. */
export function flashJointDitResumeProblem(ditSteps: number, lmFrom: number, ditStates: number[]): string | undefined {
  const ditFrom = ditStates.filter(step => step <= lmFrom).at(-1) ?? 0;
  if (ditFrom === lmFrom || ditSteps <= ditFrom) return undefined;
  return ditFrom
    ? `The DiT stopped at step ${ditFrom} and cannot train further; set the DiT steps to ${ditFrom} or less to resume`
    : `The DiT has no saved state at or before step ${lmFrom}`;
}

/** On a resume only whether previews run, and whether beside training, may change. The seed, strength, track and
 *  baseline are what the run's earlier takes were rendered with, so every rung stays comparable. */
export function resumePreview(stored: FlashPreviewOptions, asked: unknown): FlashPreviewOptions {
  const merged = resolveFlashPreview({ ...stored, ...(asked && typeof asked === 'object' && !Array.isArray(asked) ? asked : {}) });
  return { ...stored, enabled: merged.enabled, parallel: merged.parallel };
}

// ── preview mode ─────────────────────────────────────────────────────────

/** Previews render beside training when the card holds both (measured peaks, contracts/flashTraining.ts), else they pause it.
 *  A target-mode run that reads the DiT's loss (joint) or tests the score at every save pauses there, so its previews pause with it. */
export function flashPreviewMode(preview: Pick<FlashPreviewOptions, 'enabled' | 'parallel'>, vramMB: number | null, ditMode?: FlashDitMode,
  recipe: Pick<FlashRecipe, 'stopOn' | 'scoreStop'> = {}): 'parallel' | 'pause' | 'off' {
  if (!preview.enabled) return 'off';
  if (ditMode === 'independent' || (recipe.stopOn === 'target' && (ditMode === 'together' || recipe.scoreStop))) return 'pause';
  const minVramMb = ditMode === 'together' ? FLASH_JOINT_PARALLEL_PREVIEW_MIN_VRAM_MB : FLASH_PARALLEL_PREVIEW_MIN_VRAM_MB;
  return preview.parallel && vramMB !== null && vramMB >= minVramMb ? 'parallel' : 'pause';
}

/** The next save a pause-mode segment stops at, after `from`; 0 when the run reaches its last step first.
 *  `ditStop` is a joint DiT's last step, which saves off the cadence and so is a stop of its own. */
export function nextFlashPause(from: number, saveEvery: number, steps: number, ditStop = 0): number {
  const cadence = (Math.floor(from / saveEvery) + 1) * saveEvery;
  const next = ditStop > from && ditStop < cadence ? ditStop : cadence;
  return next < steps ? next : 0;
}

/** Maximum gain in paired ABC LLR since the candidate for a save to confirm it. */
export const FLASH_PLAN_TARGET_GAIN_MARGIN = 0.015;

/** Replay the curve in save order so a retry makes the same decision. Step 0 keeps the base plan. */
export function chooseFlashPlanRung(curve: readonly FlashPlanMeterPoint[], budget: number): number | undefined {
  const eligible: Array<{ step: number; score: number; se: number }> = [];
  let best: (typeof eligible)[number] | undefined;
  let candidate: number | undefined;
  let confirmations = 0;
  for (const point of curve) {
    if (point.guard > FLASH_COPY_LIMIT) return eligible.at(-1)?.step ?? 0;
    if (point.eligible && point.score !== null && Number.isFinite(point.score)
        && point.se !== null && Number.isFinite(point.se) && point.se >= 0) {
      const rung = { step: point.step, score: point.score, se: point.se };
      eligible.push(rung);
      if (!best || rung.score > best.score) best = rung;
      const { score, se } = best;
      const next = eligible.find(r => r.score >= score - se && score - r.score < FLASH_PLAN_TARGET_GAIN_MARGIN)!.step;
      confirmations = next === candidate ? confirmations + 1 : 0;
      candidate = next;
      if (confirmations === 2) return candidate;
    } else {
      confirmations = 0;
      candidate = undefined;
    }
    if (point.step === budget) return budget;
  }
  return undefined;
}

// ── argv ─────────────────────────────────────────────────────────────────

export function buildFlashPrepareArgs(o: { dataset: string; out: string; mert: string; head: string; planLm?: string; latent?: { encoderId: string; registry: string; models: string; decoder?: string } }): string[] {
  const args = ['flash-prepare', '--dataset', o.dataset, '--out', o.out, '--mert', o.mert, '--head', o.head];
  if (o.latent) args.push('--latent-encoder', o.latent.encoderId, '--model-registry', o.latent.registry, '--models', o.latent.models);
  if (o.latent?.decoder) args.push('--decoder', o.latent.decoder);
  if (o.planLm) args.push('--plan-lm', o.planLm);
  return args;
}

export const buildFlashRerankArgs = (o: { lm: string; corpus: string }): string[] =>
  ['flash-rerank', '--lm', o.lm, '--corpus', o.corpus, '--strength', String(FLASH_RERANK_STRENGTH)];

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
  planScore?: boolean;
  jointDit?: { model: string; out: string; resumeState?: string };
}): string[] {
  const r = o.recipe;
  const args = ['flash-lm-train', '--lm', o.lm, '--corpus', o.corpus, '--out', o.out,
    '--holdout', String(r.holdout), '--rank', String(r.rank), '--alpha', String(r.alpha),
    '--lr', String(r.learningRate), '--wd', String(r.weightDecay), '--warmup', String(r.warmup),
    '--steps', String(r.steps), '--save-every', String(r.saveEvery), '--window', String(r.window),
    '--depth', String(r.depth), '--seed', String(r.seed),
    '--abc-dropout', String(r.abcDropout ?? FLASH_LEGACY_ABC_SETTINGS.abcDropout), '--score-every', String(r.scoreEvery ?? FLASH_LEGACY_ABC_SETTINGS.scoreEvery), '--stats-every', '10'];
  args.push(...flashAdapterArgs(r));
  if (!o.planScore && r.historyDropout) args.push('--history-dropout', String(r.historyDropout));
  if (o.trigger) args.push('--trigger', o.trigger);
  if (r.targets === 'soft') args.push('--soft');
  if (o.resumeState) args.push('--resume', o.resumeState);
  if (o.jointDit) {
    args.push('--dit', o.jointDit.model, '--dit-out', o.jointDit.out);
    if (o.jointDit.resumeState) args.push('--dit-resume', o.jointDit.resumeState);
    if (r.ditSteps && r.ditSteps < r.steps) args.push('--dit-steps', String(r.ditSteps));
    if (r.ditAlpha) args.push('--dit-alpha', String(r.ditAlpha));
  }
  if (o.planScore) args.push('--score-only', '--score-window', '8192', '--plan-every', String(FLASH_PLAN_EVERY));
  if (o.pauseAt) args.push('--pause-at', String(o.pauseAt));
  return args;
}

const FLASH_PLAN_EVERY = 4;

export function flashPlanRecipe(scoredSongs: number, music: FlashRecipe): FlashRecipe {
  const steps = flashStepsWithCadence(20 * scoredSongs, FLASH_PLAN_EVERY);
  return { ...FLASH_RECIPE_DEFAULTS, steps, saveEvery: Math.min(50, steps),
    depth: music.depth, holdout: music.holdout, window: music.window, rerank: music.rerank ?? false, stopOn: music.stopOn ?? 'budget' };
}

export const FLASH_DIT_RECIPE = { rank: 16, alpha: 16, learningRate: 0.0001, weightDecay: 0, warmup: 50, steps: 2000, saveEvery: 250, window: 768, accum: 1, seed: 1 } as const;

export function buildFlashDitTrainArgs(o: { dit: string; lm: string; corpus: string; out: string; recipe?: Pick<FlashRecipe, 'steps' | 'saveEvery' | 'ditAlpha'> & FlashAdapterRecipe; resumeState?: string; pauseAt?: number; trigger?: string }): string[] {
  const r = FLASH_DIT_RECIPE;
  const args = ['flash-dit-train', '--dit', o.dit, '--lm', o.lm, '--corpus', o.corpus, '--out', o.out,
    '--rank', String(r.rank), '--alpha', String(o.recipe?.ditAlpha ?? r.alpha), '--lr', String(r.learningRate), '--wd', String(r.weightDecay),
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

