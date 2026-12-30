import { randomInt, randomUUID } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { config } from '../../../config.js';
import { getDb } from '../../../db/database.js';
import { getSetting, setSetting } from '../../../db/lireekDb.js';
import { engineReady } from '../../../engineState.js';
import { aceClient, type AceJobStatus } from '../../aceClient.js';
import { isEngineSuspended } from '../../aceEngineProcess.js';
import { wavDurationSec } from '../../audioCrop.js';
import { storeRenders } from '../../audio/songFormat.js';
import { captionTitle, libraryAudioFilename } from '../../library/audioFilename.js';
import { flashCoverInput } from './cover.js';
import { flashCodesPath, validFlashCodes } from './codes.js';
import { guardFlashScore, readFlashTrainingScores } from './copyGuard.js';
import { flashYue2Options, renderWithYue2 } from './yue2Render.js';
import type { RegistryFileEntry } from '../../../contracts/modelManager.js';
import { flashRegistryPath } from '../../training/flashTrain.js';
import { flashManifestPath, flashMusicAdapterStep, flashPlanAdapter, flashRungAdapters, readFlashManifest } from '../../training/flashRuns.js';
import { flashLmMismatch, type FlashLmAdapterMeta } from '../../../contracts/flashTraining.js';
import type { GenerationJob } from '../../generation/jobTypes.js';
import { runPostProcessingChain, scoreRawTracks, type TrackQualityScores } from '../../generation/postProcessing.js';
import { startGenerationLog, logGeneration, logGenerationParams, finishGenerationLog, failGenerationLog } from '../../logger.js';
import { engineSupportsFlashTraining } from '../../training/aceTrain.js';
import { samplerPlugins } from '../samplerPlugins.js';
import { readAdapterTrigger } from '../../adapters/stMetadata.js';
import { requireAdapterFiles } from '../../generation/adapterFiles.js';
import { applyTriggers, resolveAdapterTriggers } from '../../generation/triggerWords.js';
import type {
  BackendCapabilities, BackendExtensionParam, BackendModels, BackendModelSelection, EngineBackend, GenerationArtifact, GenerationContext,
  GenerationOutcome, ResolvedRequest,
} from '../types.js';

const MAX_DURATION = 600;
const MIN_DURATION = 2 / 25;
// GH #477 reports ~4432 MiB of weights and KV cache, then OOM with ~7179 MiB free.
// Require 10 GiB free to leave room for the DiT and decoder compute graphs.
const FLASH_STREAM_MIN_FREE_MIB = 10 * 1024;
const adapterRoot = () => path.join(config.aceServer.adapters, 'flash-lm-adapters');
const ditAdapterRoot = () => path.join(config.aceServer.adapters, 'flash-dit-adapters');

const ADAPTER_SLOTS = [
  { prefix: 'flashLmAdapter', wire: 'lora', label: 'LM', root: adapterRoot },
  { prefix: 'flashDitAdapter', wire: 'dit_lora', label: 'DiT', root: ditAdapterRoot },
  { prefix: 'flashPlanAdapter', wire: 'plan_lora', label: 'Plan', root: adapterRoot },
] as const;
type AdapterSlot = typeof ADAPTER_SLOTS[number];

const SCALE_DIALS = [
  ['', 'Strength'], ['Attn', 'Attention'], ['Delta', 'Delta-net'], ['Mlp', 'MLP'],
  ['Early', 'Early third'], ['Mid', 'Middle third'], ['Late', 'Late third'],
] as const;
const adapterScales = ADAPTER_SLOTS.flatMap(slot => [
  ...(slot.label === 'Plan' ? SCALE_DIALS.slice(0, 1) : SCALE_DIALS).map(([suffix, label]) => ({
    slot, key: slot.prefix + 'Scale' + suffix, label: slot.label + ' adapter ' + label.toLowerCase(),
    wireKey: slot.wire + '_scale' + (suffix ? '_' + suffix.toLowerCase() : ''), max: 2,
  })),
  ...(slot.label === 'LM' ? [{
    slot, key: 'flashLmAdapterPlanScale', label: 'LM adapter plan scale', wireKey: 'lora_plan_scale', max: 1,
  }] : []),
]);

function scanAdapterSlot(slot: AdapterSlot): string[] {
  const settings = flashSettings();
  const folders = [slot.root(), settings[slot.prefix + 'Folder']];
  if (slot.label === 'Plan') folders.push(settings.flashLmAdapterFolder);
  const options = { skipPlanCheckpoints: slot.label === 'LM' };
  return [...new Set(folders.filter(Boolean).flatMap(folder => flashAdapters(folder, options)))].sort();
}

export function flashAdapters(root = adapterRoot(), { skipPlanCheckpoints = false } = {}): string[] {
  const files: string[] = [];
  const scan = (dir: string, depth: number) => {
    if (skipPlanCheckpoints && path.basename(dir).toLowerCase() === 'plan') {
      const runDir = path.dirname(dir);
      if (fs.existsSync(flashManifestPath(runDir)) && readFlashManifest(runDir)?.phases) return;
    }
    let entries: fs.Dirent[];
    try { entries = fs.readdirSync(dir, { withFileTypes: true }); } catch { return; }
    for (const entry of entries) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory() && depth < 3) scan(full, depth + 1);
      else if (entry.isFile() && entry.name.toLowerCase().endsWith('.safetensors')) files.push(path.resolve(full));
    }
  };
  scan(root, 0);
  return files.sort();
}

/** Read each run's manifest once even when the catalogue includes several checkpoints. */
export function flashAdapterLmMeta(adapters: readonly string[]): Record<string, FlashLmAdapterMeta> {
  const manifests = new Map<string, ReturnType<typeof readFlashManifest>>();
  const metadata: Record<string, FlashLmAdapterMeta> = {};
  for (const adapter of adapters) {
    const dir = path.dirname(adapter);
    const read = (folder: string) => {
      if (!manifests.has(folder)) {
        manifests.set(folder, fs.existsSync(flashManifestPath(folder)) ? readFlashManifest(folder) : null);
      }
      return manifests.get(folder);
    };
    const phase = path.basename(dir);
    const parent = phase === 'music' || phase === 'plan' ? read(path.dirname(dir)) : null;
    const manifest = parent?.phases ? parent : read(dir);
    const runDir = parent?.phases ? path.dirname(dir) : dir;
    const step = flashMusicAdapterStep(dir, adapter);
    if (!manifest) {
      metadata[adapter] = { flashKind: 'unknown' };
      continue;
    }

    let kind: FlashLmAdapterMeta['flashKind'] = 'unknown';
    if (parent?.phases) kind = phase === 'plan' ? 'plan' : 'music';
    else if (!manifest.phases) kind = 'combined';
    const pair = (kind === 'music' || kind === 'combined') && step !== undefined
      ? flashRungAdapters(path.basename(runDir), runDir, manifest, step)
      : undefined;
    metadata[adapter] = {
      flashKind: kind, datasetName: manifest.datasetName || manifest.datasetSlug, runCreatedAt: manifest.createdAt, step,
      ...(typeof manifest.lm === 'string' && manifest.lm.trim() ? { trainedLm: manifest.lm } : {}),
      ...(kind === 'plan' && flashPlanAdapter(runDir, manifest) === adapter ? { kept: true } : {}),
      ...(pair?.flashPlanAdapter ? { planAdapter: pair.flashPlanAdapter } : {}),
      ...(pair?.flashDitAdapter ? { ditAdapter: pair.flashDitAdapter } : {}),
    };
  }
  return metadata;
}

export function flashTriggerCaptions(caption: string, planCaption: string | undefined, adapterPaths: string[]) {
  const triggers = resolveAdapterTriggers(adapterPaths, [], readAdapterTrigger)
    .map(spec => ({ ...spec, placement: 'prepend' as const }));
  return {
    prompt: applyTriggers(caption, triggers, { skipPresent: true }),
    plan: planCaption === undefined ? undefined : applyTriggers(planCaption, triggers, { skipPresent: true }),
    words: [...new Set(triggers.map(spec => spec.word))],
  };
}
const stagesByPhase: Readonly<Record<string, readonly [string, number]>> = {
  plan: ['Flash: writing the plan', 10],
  score: ['Flash: writing the score', 20],
  music: ['Flash: composing music', 35],
  dit_inference: ['Flash: rendering latents', 65],
  vae_decode: ['Flash: decoding audio', 85],
};

interface FlashProps {
  synth_ready: boolean;
  lm: string[];
  dit: string[];
  decoder: string[];
}

interface FlashPlan {
  bpm: string;
  keyscale: string;
  timesignature: string;
  duration: number;
  language?: string;
  caption?: string;
  /** The stop token, or "length" / "context" when a limit cut the music off. */
  music_end?: string;
  /** One line per music-stage repeat-guard recovery (a stuck token run or a phrase loop dropped and resampled). */
  warnings?: string[];
  models?: { lm: string; dit: string; decoder: string };
  /** The music tokens that rendered it; saved beside the song, not in its params. */
  music_codes?: number[];
}

interface FlashStatus extends AceJobStatus {
  flash_plan?: FlashPlan;
  abc?: string;
  error?: string;
  /** Repeat-guard recoveries, recorded on the engine job as they fire (also on failure). */
  warnings?: string[];
}

async function props(): Promise<FlashProps | null> {
  if (!engineReady || isEngineSuspended()) return null;
  try {
    const response = await fetch(config.aceServer.url + '/flash/props', { signal: AbortSignal.timeout(2000) });
    return response.ok ? await response.json() as FlashProps : null;
  } catch {
    return null;
  }
}

async function flashFreeVramMiB(signal: AbortSignal): Promise<number | undefined> {
  try {
    const response = await fetch(config.aceServer.url + '/vram', {
      signal: AbortSignal.any([signal, AbortSignal.timeout(1500)]),
    });
    if (!response.ok) return;
    const { free_mb, total_mb } = await response.json() as { free_mb?: number; total_mb?: number };
    // The engine reports zero total when it cannot measure VRAM.
    if (typeof total_mb === 'number' && Number.isFinite(total_mb) && total_mb > 0
        && typeof free_mb === 'number' && Number.isFinite(free_mb) && free_mb >= 0 && free_mb <= total_mb) {
      return free_mb;
    }
  } catch {
    // Keep the requested mode if the probe is unavailable.
  }
}

// LM sampling per stage. The engine's defaults, which are upstream's evaluated recipe
// (acemusic/options.py); the ranges are upstream's too.
type Stage = 'plan' | 'abc' | 'music';
type Field = 'temperature' | 'top_k' | 'top_p' | 'penalty' | 'window';
const SAMPLING: Readonly<Record<Stage, Readonly<Record<Field, number>>>> = {
  plan: { temperature: 1, top_k: 30, top_p: 0.9, penalty: 1, window: 0 },
  abc: { temperature: 0.7, top_k: 30, top_p: 0.9, penalty: 1.005, window: 100 },
  music: { temperature: 1, top_k: 100, top_p: 0.95, penalty: 1.2, window: 50 },
};
const STAGES: readonly (readonly [Stage, string, string, string])[] = [
  ['plan', 'Plan', 'Plan sampling',
    'The LM first writes a plan: it restates the caption and picks the tempo, key, metre, length and language.'],
  ['abc', 'Abc', 'Score sampling', 'Then an ABC score: the melody and chords the music follows.'],
  ['music', 'Music', 'Music sampling',
    'Then the music tokens, 25 a second. Lower temperature gives safer, more repetitive songs; higher gives '
    + 'more variety and more mistakes.'],
];
const FIELDS: readonly (readonly [Field, string, string, number, number, number, string])[] = [
  ['temperature', 'Temperature', 'Temperature', 0.05, 2, 0.05, 'Higher is more varied, lower more predictable.'],
  ['top_k', 'TopK', 'Top K', 1, 1000, 1, 'Sample only from this many of the most likely tokens.'],
  ['top_p', 'TopP', 'Top P', 0.01, 1, 0.01, 'Sample from the smallest set of tokens whose probabilities add up to this.'],
  ['penalty', 'Penalty', 'Repetition penalty', 1, 2, 0.005,
    'Lowers a token\'s chance once for every time it appeared in the penalty window. 1 turns it off.'],
  ['window', 'Window', 'Penalty window', 0, 100, 1, 'How many recent tokens the repetition penalty counts. 0 turns it off.'],
];
const samplingKey = (stage: string, field: string) => `flash${stage}${field}`;
const SAMPLERS = ['ab3', 'midpoint', 'euler'] as const;
// Mirrors flow_default_steps in engine/src/flash/dit-generate.h.
const SOLVER_STEPS = { ab3: 15, midpoint: 16, euler: 16 } as const;
const DEFAULT_SAMPLER = 'midpoint';
const REDO = ['12', '16', '32'];

export const flashExtensions: BackendExtensionParam[] = [
  ...ADAPTER_SLOTS.map(({ prefix, label }) => ({
    key: prefix, group: 'adapter' as const, label: 'Flash ' + label + ' adapter', type: 'text' as const, default: '',
  })),
  ...adapterScales.map(({ key, label, max }) => ({
    key, group: 'adapter' as const, label, type: 'slider' as const, min: 0, max, step: 0.05, default: 1,
  })),
  {
    key: 'flashRenderer', label: 'Renderer', type: 'select', default: 'flash',
    options: [{ value: 'flash', label: 'Flash DiT' }, { value: 'yue2', label: 'YuE2' }],
    hint: 'What turns the music tokens into audio. Flash DiT is Flash’s own renderer. YuE2 renders the '
      + 'same tokens with the YuE2 model and decoder chosen below, using the ODE steps and solver last set '
      + 'in YuE2 mode: the same song with YuE2’s sound. YuE2 starts once the music is written, so Play '
      + 'While Rendering is off.',
  },
  {
    key: 'flashSampler', label: 'Native solver', type: 'select', default: DEFAULT_SAMPLER,
    options: ([['ab3', 'AB3'], ['midpoint', 'Midpoint'], ['euler', 'Euler']] as const)
      .map(([value, label]) => ({ value, label, default_steps: SOLVER_STEPS[value] })),
    hint: `Midpoint defaults to ${SOLVER_STEPS.midpoint} steps and runs ${SOLVER_STEPS.midpoint * 2} DiT passes per window. `
      + `For faster renders, AB3 defaults to ${SOLVER_STEPS.ab3} steps and runs ${SOLVER_STEPS.ab3 + 1} passes per window. `
      + 'Euler is the first-order solver. A selected Lua solver takes over the denoising loop.',
  },
  {
    key: 'flashSteps', label: 'DiT steps', type: 'slider', default: 0, min: 0, max: 100, step: 1,
    hint: `0 uses the solver's own count: ${SOLVER_STEPS.ab3} for AB3, ${SOLVER_STEPS.midpoint} for midpoint and ${SOLVER_STEPS.euler} for Euler. DiT passes per window are `
      + 'AB3 steps + 1, midpoint 2 x steps, Euler steps.',
  },
  {
    key: 'flashGuidance', label: 'Guidance', type: 'slider', default: 1, min: 1, max: 5, step: 0.1,
    hint: 'Pushes the sound harder towards the caption and lyrics. The tune and arrangement stay the same. 1 is off, '
      + 'which is the setting ACE tested. Above 1, every DiT pass runs twice, so the DiT takes about twice as long.',
  },
  {
    key: 'samplerPluginsEnabled', type: 'toggle', label: 'Sampler Plugins', default: false,
    hint: 'Use Lua solvers and schedulers for Flash denoising. Choose Native in the plugin solver picker to use the native solver above.',
  },
  {
    key: 'flashFlowShift', label: 'Schedule shift', type: 'slider', default: 1, min: 0.1, max: 10, step: 0.05,
    visible_when: { key: 'samplerPluginsEnabled', equals: 'true' },
    hint: 'Shift passed to the selected scheduler plugin. 1 leaves its curve as written.',
  },
  {
    key: 'flashLoopGuard', type: 'toggle', label: 'Loop Guard', default: true,
    hint: 'Stops a song getting stuck on a phrase. When most of the last 10 seconds has already been heard in '
      + 'the song, Flash drops those seconds and carries on with a new seed. Turn it off if it interrupts music '
      + 'that repeats on purpose. With Play While Rendering on, the song also starts a little sooner with it off.',
  },
  {
    key: 'flashStream', type: 'toggle', label: 'Play While Rendering', default: true,
    hint: 'Start listening while the language model is still writing the song. Flash renders it in '
      + '30-second windows that overlap by 10 seconds, so audio starts after the first window. '
      + 'Off renders the whole song in one pass; the two give slightly different audio for the same seed. '
      + 'Streaming keeps all three models loaded at once. Flash renders sequentially when free GPU memory is low.',
  },
  {
    key: 'flashRedo', label: 'Seam redo', type: 'select', default: '16',
    options: REDO.map(value => ({ value, label: value + ' frames' })),
    visible_when: { key: 'flashStream', equals: 'true' },
    hint: 'How many of the overlap frames each streaming window denoises again before it crossfades into '
      + 'the previous one (25 frames a second). More can smooth a seam.',
  },
  { key: 'flashDepth', group: 'lm', label: 'LM depth', type: 'slider', default: 2, min: 1, max: 8, step: 1,
    hint: 'How many times the LM runs its looped core layers. Upstream reports 3 scores slightly higher on '
      + 'SongBench but follows the prompt less closely than 1; 2 is its default. The model was trained for '
      + '1 to 3: above 3 is experimental, and each extra pass adds about a fifth to the LM time.' },
  { key: 'flashAbc', group: 'lm', label: 'Write a score', type: 'toggle', default: true,
    hint: 'Have the LM write an ABC score (melody and chords) between the plan and the music. Off skips it, '
      + 'which starts the music sooner.' },
  ...STAGES.flatMap(([stage, name, section, intro]) => FIELDS.map(([field, fieldName, label, min, max, step, hint]) => ({
    key: samplingKey(name, fieldName), group: 'lm' as const, label, type: 'slider' as const,
    default: SAMPLING[stage][field], min, max, step, hint, section,
    section_hint: intro + ' The defaults are upstream\'s evaluated settings.',
    ...(stage === 'abc' ? { visible_when: { key: 'flashAbc', equals: 'true' } } : {}),
  }))),
];

// Read a declared slider from the request, or its default; the range is the declared one.
function knob(input: Readonly<Record<string, unknown>>, key: string): number {
  const param = flashExtensions.find(p => p.key === key)!;
  const value = input[key] ?? param.default;
  const whole = param.step === 1;
  if (typeof value !== 'number' || !Number.isFinite(value) || value < param.min! || value > param.max!
      || (whole && !Number.isInteger(value))) {
    throw new Error(`Flash ${param.label.toLowerCase()} must be ${whole ? 'a whole number ' : ''}from ${param.min} to ${param.max}`);
  }
  return value;
}

const SETTING = 'flash_models';
const ROLES = ['lm', 'dit', 'decoder'] as const;
type FlashRole = typeof ROLES[number];
type FlashBuckets = Pick<FlashProps, FlashRole>;
const preferredFiles = { lm: '', dit: 'flash-dit-bf16.gguf', decoder: 'flash-decoder-f16.gguf' };
const FOLDER_KEYS = ADAPTER_SLOTS.map(slot => slot.prefix + 'Folder');

export function flashModelDefault(role: FlashRole, selected: string, available: readonly string[]): string {
  if (available.includes(selected)) return selected;
  const preferred = preferredFiles[role];
  return preferred && available.includes(preferred) ? preferred : available[0] ?? '';
}

function flashSettings(): BackendModelSelection {
  let saved: BackendModelSelection = {};
  try { saved = JSON.parse(getSetting(SETTING, '{}')); } catch { /* use defaults */ }
  return Object.fromEntries([...ROLES, ...FOLDER_KEYS].map(k => [k, typeof saved?.[k] === 'string' ? saved[k] : '']));
}

export function flashSelection(): BackendModelSelection {
  const saved = flashSettings();
  return Object.fromEntries(ROLES.map(k => [k, saved[k]]));
}

async function capabilities(): Promise<BackendCapabilities> {
  const model = await props();
  return {
    backend: 'flash',
    up: model?.synth_ready === true,
    core: {
      duration: { max: MAX_DURATION, auto: true },
      bpm: true, keyscale: true, negativePrompt: false, batch: { max: 1 }, seed: true,
      bpmKeyControls: true, timeSignature: true, languageMeans: 'lyrics',
      loraTrigger: true, modelsMissing: model?.synth_ready === false,
      modelsMissingHint: 'the Flash LM, DiT and decoder GGUFs',
    },
    features: {
      models: true, lm: false, plugins: false, samplerPlugins: true,
      adapters: false, lmAdapters: true, lmAdapterSelectable: false, lmAdapterCatalogue: true,
      postProcess: true, stableStep: false, whisper: false, lyricTimestamps: true,
      forcedAlignment: false, cover: true, repaint: false, lego: false, extract: false,
      streaming: false,
      // Training Studio's `flash` target: the trainer's backward ops run on CUDA and Metal.
      training: engineSupportsFlashTraining(), midi: false, stems: false, understand: false,
      conceptSteering: false,
    },
    extensions: flashExtensions,
  };
}

function firstText(input: Readonly<Record<string, unknown>>, keys: readonly string[]): string {
  for (const key of keys) {
    const value = input[key];
    if (typeof value === 'string' && value.trim()) return value.trim();
  }
  return '';
}

const modelMarker = /<\/?think>|<\|/;
const lineBreak = /[\r\n\v\f\u001c-\u001e\u0085\u2028\u2029]/;

function flashPlanText(value: unknown, label: string): string | undefined {
  if (value === undefined) return undefined;
  if (typeof value !== 'string' || Buffer.byteLength(value) > 512 || /\0/.test(value)
      || lineBreak.test(value) || modelMarker.test(value)) {
    throw new Error("Flash " + label + " must be one line without model markers");
  }
  return value.trim() || undefined;
}

function flashSolver(input: Readonly<Record<string, unknown>>): string {
  const sampler = input.flashSampler ?? DEFAULT_SAMPLER;
  if (!SAMPLERS.includes(sampler as typeof SAMPLERS[number])) throw new Error('Flash solver must be ab3, midpoint or euler');
  return sampler as string;
}

export interface FlashDitOptions { models: BackendModelSelection; sampler: string; steps: number; guidance: number }

/** Flash's DiT settings and file picks for a song YuE2 composes (yue2/flashRender.ts), captured at submit. */
export function flashDitOptions(raw: unknown = {}): FlashDitOptions {
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) throw new Error('YuE2 Flash renderer settings must be an object');
  const input = raw as Record<string, unknown>;
  return { models: flashSelection(), sampler: flashSolver(input), steps: knob(input, 'flashSteps'), guidance: knob(input, 'flashGuidance') };
}

/** Those picks as installed files. The LM never runs, but its file holds the tokenizer. */
export async function flashDitFiles(models: BackendModelSelection): Promise<Record<string, string>> {
  const listed = await props();
  if (!listed?.synth_ready) throw new Error('Renderer: Flash needs the Flash LM, DiT and decoder. Get them in the Model Manager.');
  return Object.fromEntries(ROLES.map(role => [role, flashModelDefault(role, models[role] ?? '', listed[role])]));
}

function flashPlanOptions(input: Readonly<Record<string, unknown>>): Record<string, unknown> {
  const bpm = input.flashPlanBpm;
  if (bpm !== undefined && bpm !== 0 && (typeof bpm !== 'number' || !(bpm >= 0.08 && bpm <= 300))) {
    throw new Error('Flash BPM must be between 0.08 and 300');
  }
  const language = flashPlanText(input.flashPlanLanguage, 'language')?.toLowerCase();
  if (language && !/^[a-z]{2,3}$/.test(language)) throw new Error('Flash language must be a two- or three-letter code');
  const caption = input.flashPlanCaption;
  if (caption !== undefined && (typeof caption !== 'string' || /\0/.test(caption))) {
    throw new Error('Flash plan caption must be text');
  }
  const description = caption?.replace(/[\t-\r\u001c-\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+/g, ' ').trim();
  if (description && ([...description].length > 2048 || modelMarker.test(description)
      || /^(?:n\/a|none|null|~|-1)$/i.test(description))) {
    throw new Error('Flash plan caption must be a description of at most 2048 characters without model markers');
  }
  const prompt = input.flashPlanCaptionPrompt ?? false;
  if (typeof prompt !== 'boolean') throw new Error('Flash plan caption prompt must be on or off');
  if (prompt && !description) throw new Error('Flash plan caption prompt needs a plan caption');
  return {
    flashPlanBpm: bpm || undefined,
    flashPlanKey: flashPlanText(input.flashPlanKey, 'key'),
    flashPlanTimeSignature: flashPlanText(input.flashPlanTimeSignature, 'time signature'),
    flashPlanLanguage: language,
    flashPlanCaption: description || undefined,
    flashPlanCaptionPrompt: prompt || undefined,
  };
}

/** The declared knobs of one request, validated, with the defaults filled in. */
export function flashOptions(
  input: Readonly<Record<string, unknown>>,
  adapters = scanAdapterSlot(ADAPTER_SLOTS[0]),
  ditAdapters = scanAdapterSlot(ADAPTER_SLOTS[1]),
  planAdapters = input.flashPlanAdapter ? scanAdapterSlot(ADAPTER_SLOTS[2]) : [],
): Record<string, unknown> {
  const renderer = input.flashRenderer ?? 'flash';
  if (renderer !== 'flash' && renderer !== 'yue2') throw new Error('Flash renderer must be flash or yue2');
  const adapter = input.flashLmAdapter ?? '';
  const planAdapter = input.flashPlanAdapter ?? '';
  // YuE2 renders the music, so Flash's DiT never runs: drop its adapter and trigger word.
  const ditAdapter = renderer === 'yue2' ? '' : input.flashDitAdapter ?? '';
  if (typeof adapter !== 'string' || (adapter && !adapters.includes(adapter))) throw new Error('Flash LM adapter is not installed');
  if (typeof planAdapter !== 'string' || (planAdapter && !planAdapters.includes(planAdapter))) throw new Error('Flash Plan adapter is not installed');
  if (typeof ditAdapter !== 'string' || (ditAdapter && !ditAdapters.includes(ditAdapter))) throw new Error('Flash DiT adapter is not installed');
  const scales = Object.fromEntries(adapterScales.map(({ key, label, max }) => {
    const value = input[key] === undefined ? 1 : input[key];
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > max) {
      throw new Error('Flash ' + label + ' must be from 0 to ' + max);
    }
    return [key, value];
  }));
  const depth = input.flashDepth ?? 2;
  if (typeof depth !== 'number' || !Number.isInteger(depth) || depth < 1 || depth > 8) throw new Error('Flash depth must be 1 to 8');
  const stream = input.flashStream ?? true;
  if (typeof stream !== 'boolean') throw new Error('Flash streaming must be on or off');
  const loopGuard = input.flashLoopGuard ?? true;
  if (typeof loopGuard !== 'boolean') throw new Error('Flash loop guard must be on or off');
  const sampler = flashSolver(input);
  const redo = String(input.flashRedo ?? '16');
  if (!REDO.includes(redo)) throw new Error('Flash seam redo must be 12, 16 or 32 frames');
  const abc = input.flashAbc ?? true;
  if (typeof abc !== 'boolean') throw new Error('Flash score writing must be on or off');
  const pluginsEnabled = input.samplerPluginsEnabled ?? false;
  if (typeof pluginsEnabled !== 'boolean') throw new Error('Flash sampler plugins must be on or off');
  const plugins = samplerPlugins(input, 'flashFlowShift');
  if (Array.isArray(plugins.plugin_params)) throw new Error('Flash plugin params must be an object');
  const flashCover = flashCoverInput(input.flashCover);
  const options: Record<string, unknown> = {
    flashRenderer: renderer, ...(renderer === 'yue2' ? flashYue2Options(input) : {}),
    ...flashPlanOptions(input),
    samplerPluginsEnabled: pluginsEnabled, flashFlowShift: plugins.flow_shift ?? 1,
    ...(plugins.flow_shift !== undefined ? {
      samplerPluginRequest: plugins, inferMethod: plugins.infer_method ?? '', scheduler: plugins.scheduler ?? '',
      pluginParams: plugins.plugin_params,
    } : {}),
    ...(flashCover ? { flashCover } : {}),
    flashDepth: depth, flashLoopGuard: loopGuard, flashStream: stream, flashSampler: sampler, flashSteps: knob(input, 'flashSteps'),
    flashGuidance: renderer === 'yue2' ? 1 : knob(input, 'flashGuidance'),  // YuE2 renders: no DiT to guide
    flashRedo: redo, flashAbc: flashCover ? true : abc, flashLmAdapter: adapter, flashDitAdapter: ditAdapter, flashPlanAdapter: planAdapter, ...scales,
  };
  for (const [, name] of STAGES) {
    for (const [, fieldName] of FIELDS) options[samplingKey(name, fieldName)] = knob(input, samplingKey(name, fieldName));
  }
  return options;
}

function resolveRequest(input: Readonly<Record<string, unknown>>): ResolvedRequest {
  const duration = input.duration === undefined || input.duration === 0 || input.duration === -1
    ? undefined : input.duration;
  if (duration !== undefined && (typeof duration !== 'number' || !Number.isFinite(duration)
      || duration < MIN_DURATION || duration > MAX_DURATION)) {
    throw new Error('Flash duration must be between 0.08 and 600 seconds');
  }
  const options = flashOptions(input);
  if (input.taskType === 'cover' && !options.flashCover) throw new Error('Flash cover requires an approved score');
  if (input.batchSize !== undefined && input.batchSize !== 1) throw new Error('Flash renders one song per request');
  const caption = firstText(input, ['caption', 'prompt', 'songDescription', 'style']);
  const lyrics = input.instrumental === true ? '' : input.lyrics ?? '';
  if (!caption || Buffer.byteLength(caption) > 4096 || caption.includes('\0')) {
    throw new Error('Flash requires a caption of at most 4096 bytes');
  }
  if (typeof lyrics !== 'string' || Buffer.byteLength(lyrics) > 16384 || lyrics.includes('\0')) {
    throw new Error('Flash lyrics must be text of at most 16384 bytes');
  }
  const seed = input.randomSeed === true || input.seed === -1 ? undefined : input.seed;
  if (seed !== undefined && (typeof seed !== 'number' || !Number.isSafeInteger(seed) || seed < 0)) {
    throw new Error('Flash seed must be a nonnegative integer');
  }
  return {
    operation: typeof input.taskType === 'string' ? input.taskType : 'text2music',
    common: { caption, lyrics, duration, seed, title: firstText(input, ['title']) },
    models: flashSelection(),
    options,
    policy: { retry: { maxAttempts: 1, reseedOnRetry: false } },
  };
}

// Test harnesses can import this module from a temp root without a registry.
let flashRegistryCache: Map<string, RegistryFileEntry> | undefined;
function flashRegistry(): Map<string, RegistryFileEntry> {
  if (!flashRegistryCache) {
    const files: RegistryFileEntry[] = JSON.parse(fs.readFileSync(flashRegistryPath(), 'utf8')).files;
    flashRegistryCache = new Map(files.filter(file => file.role === 'flash').map(file => [file.filename, file]));
  }
  return flashRegistryCache;
}

export function flashModelMeta(buckets: FlashBuckets): NonNullable<BackendModels['meta']> {
  return Object.fromEntries(ROLES.map(role => [role, Object.fromEntries(buckets[role].flatMap(name => {
    const entry = flashRegistry().get(name);
    if (entry?.variant !== role) return [];
    return [[name, {
      label: entry.displayName.replace(` (${entry.quant})`, ''),
      quant: entry.quant,
      bytes: entry.sizeBytes,
    }]];
  }))]));
}

export function flashLmScore(knobs: Readonly<Record<string, unknown>>, selected: string, available: readonly string[]) {
  const lm = flashModelDefault('lm', selected, available);
  if (!lm) throw new Error('No Flash LM is available on this worker');
  const cover = flashCoverInput(knobs.flashCover);
  const entry = flashRegistry().get(lm);
  if (entry?.variant === 'lm' && entry.noScore) {
    if (cover) throw new Error('Flash Cover needs an ABC-capable LM. Select a standard Flash LM in Models.');
    return { lm, abc: false };
  }
  const abc = cover ? true : knobs.flashAbc === undefined ? undefined : knobs.flashAbc !== false;
  return { lm, abc, ...(cover && { score: cover.score }) };
}

async function generate(job: GenerationJob, ctx: GenerationContext): Promise<GenerationOutcome> {
  const started = performance.now();
  const { caption, lyrics, duration, seed: requestedSeed, title: inputTitle } = ctx.envelope.common;
  const { samplerPluginRequest, ...knobs } = (ctx.envelope.options.flash ?? {}) as Record<string, unknown> & {
    samplerPluginRequest?: ReturnType<typeof samplerPlugins>;
  };
  const adapters: Record<string, unknown> = {};
  // Whatever the strength: a render with every adapter at 0 is the reference for the same adapters
  // turned up, and only an equal prompt gives both the same plan and score.
  const adapterPaths: string[] = [];
  requireAdapterFiles('Flash', ADAPTER_SLOTS.map(slot => ({ slot: slot.label, path: knobs[slot.prefix] as string | undefined })));
  for (const slot of ADAPTER_SLOTS) {
    const adapter = knobs[slot.prefix];
    if (typeof adapter !== 'string' || !adapter) continue;
    if (!scanAdapterSlot(slot).includes(adapter)) throw new Error('Flash ' + slot.label + ' adapter is no longer installed');
    adapters[slot.wire] = adapter;
    adapterPaths.push(adapter);
  }
  for (const { slot, key, wireKey } of adapterScales) {
    if (adapters[slot.wire]) adapters[wireKey] = knobs[key] ?? 1;
  }
  const depth = knobs.flashDepth;
  // Renderer YuE2: Flash only composes; YuE2 renders once the music is written.
  const yue2Renders = knobs.flashRenderer === 'yue2';
  const streamRequested = !yue2Renders && knobs.flashStream !== false;
  const seed = requestedSeed ?? randomInt(2 ** 32);
  // A chosen file deleted since falls back to the default, as the picker shows it.
  const listed = await props();
  if (!listed) throw new Error('Could not resolve Flash models on this worker');
  const { lm, abc, score } = flashLmScore(knobs, ctx.envelope.models.lm ?? '', listed.lm);
  const [dit, decoder] = (['dit', 'decoder'] as const).map(k =>
    flashModelDefault(k, ctx.envelope.models[k] ?? '', listed[k]));
  // A job queued before these knobs existed lacks them; JSON drops the undefined ones and the
  // engine keeps its defaults.
  const sampling = Object.fromEntries(STAGES.map(([stage, name]) => [stage, Object.fromEntries(
    FIELDS.map(([field, fieldName]) => [field, knobs[samplingKey(name, fieldName)]]))]));
  const { prompt, plan, words } = flashTriggerCaptions(caption,
    typeof knobs.flashPlanCaption === 'string' ? knobs.flashPlanCaption : undefined, adapterPaths);
  const freeVram = streamRequested ? await flashFreeVramMiB(ctx.signal) : undefined;
  const streamNote = freeVram !== undefined && freeVram < FLASH_STREAM_MIN_FREE_MIB
    ? `Flash switched to sequential rendering because only ${freeVram} MiB of VRAM is free. Play While Rendering needs ${FLASH_STREAM_MIN_FREE_MIB} MiB of free VRAM.`
    : undefined;
  const stream = streamRequested && !streamNote;
  const wire = {
    caption: prompt.caption, lyrics, duration, seed, depth, stream, lm, dit, decoder, sampling,
    score, abc,
    bpm: knobs.flashPlanBpm, keyscale: knobs.flashPlanKey, timesignature: knobs.flashPlanTimeSignature,
    language: knobs.flashPlanLanguage, plan_caption: plan?.caption, plan_caption_prompt: knobs.flashPlanCaptionPrompt,
    plan_triggers: words.length ? words : undefined,
    ...adapters,
    ...samplerPluginRequest,
    sampler: knobs.flashSampler,
    steps: knobs.flashSteps || undefined,  // 0: the solver's own count
    redo: knobs.flashRedo === undefined ? undefined : Number(knobs.flashRedo),
    cfg_scale: Number(knobs.flashGuidance) > 1 ? knobs.flashGuidance : undefined,
    compose_only: yue2Renders || undefined,
    loop_guard: knobs.flashLoopGuard,
    // The engine times the lines to its own render; YuE2's of the same tokens is not measured.
    get_lrc: !yue2Renders && !!lyrics.trim() && job.params.skipLrc !== true || undefined,
  };
  startGenerationLog(job.id, 'flash');
  if (streamNote) {
    logGeneration(job.id, 'WARNING', streamNote);
    ctx.attempt.effective.flashStreamNote = streamNote;
  }
  const lmAdapter = adapters.lora;
  const trainedLm = typeof lmAdapter === 'string' ? flashAdapterLmMeta([lmAdapter])[lmAdapter]?.trainedLm : undefined;
  if (flashLmMismatch(trainedLm, lm)) {
    logGeneration(job.id, 'WARNING', `Flash LM adapter was trained on ${trainedLm}. This generation uses ${lm}.`);
  }
  if (words.length && !plan) logGeneration(job.id, 'INFO', `[Trigger] Preserve "${words.join(', ')}" in the Flash model-written plan`);
  for (const [label, result] of [['caption', prompt], ['plan override', plan]] as const) {
    if (result?.applied.length) logGeneration(job.id, 'INFO', `[Trigger] Applied "${result.applied.join(', ')}" to Flash ${label}`);
    if (result?.skipped.length) logGeneration(job.id, 'INFO', `[Trigger] Already present in Flash ${label}: "${result.skipped.join(', ')}"`);
  }
  logGenerationParams(job.id, wire);
  logGeneration(job.id, 'INFO', `Flash parameters: ${JSON.stringify(wire)}`);
  ctx.signal.throwIfAborted();
  job.status = 'synth_running';
  job.stage = 'Starting ACE Music Flash';
  job.progress = 5;
  const planAdapter = adapters.plan_lora;
  if (typeof planAdapter === 'string' && Number(adapters.plan_lora_scale) > 0 && wire.abc !== false && !wire.score) {
    const pick = await guardFlashScore({
      seed, lyrics, training: readFlashTrainingScores(planAdapter),
      log: (level, text) => logGeneration(job.id, level, text),
      write: async attemptSeed => {
        ctx.signal.throwIfAborted();
        job.stage = 'Flash: checking the score';
        const sub = await submitFlash({ ...wire, seed: attemptSeed, stream: false, compose_only: undefined, score_only: true });
        job.aceJobId = sub.job_id;
        ctx.attempt.engineJobIds.push(sub.job_id);
        ctx.hooks.onEngineJob(sub.job_id);
        await ctx.pollUntilDone(sub.job_id, job, ctx.signal);
        return ((await aceClient.pollJob(sub.job_id)) as FlashStatus).abc ?? '';
      },
    });
    wire.seed = pick.seed;
    if (pick.attempts) {
      ctx.attempt.effective.flashCopyGuard = { notes: pick.notes, attempts: pick.attempts };
    }
  }
  ctx.attempt.effective.seed = wire.seed;
  ctx.attempt.effective.flashStream = wire.stream;
  ctx.signal.throwIfAborted();
  const { job_id: engineJob, streaming } = await submitFlash(wire);
  job.aceJobId = engineJob;
  // The live player (GET /api/generate/mm3/stream/:id) is shared with MM3 and keys on these.
  job.mm3Streaming = streaming === true;
  job.mm3Duration = duration ?? 0;
  job.mm3Takes = 1;
  ctx.attempt.engineJobIds.push(engineJob);
  ctx.hooks.onEngineJob(engineJob);
  return finishJob(job, ctx, engineJob, wire, knobs, inputTitle, started);
}

export async function submitFlash(body: object): Promise<{ job_id: string; streaming?: boolean }> {
  const response = await fetch(config.aceServer.url + '/flash/synth', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    // Once submitted, record the job id even if cancellation arrives before the response.
    signal: AbortSignal.timeout(10_000),
  });
  if (!response.ok) {
    const error = await response.json().catch(() => null) as { error?: string } | null;
    throw new Error(error?.error || 'Flash engine returned HTTP ' + response.status);
  }
  return await response.json() as { job_id: string; streaming?: boolean };
}

async function finishJob(
  job: GenerationJob, ctx: GenerationContext, engineJob: string,
  wire: { caption: string; lyrics: string; duration?: number; seed: number; stream: boolean; abc?: boolean;
    lm: string; dit: string; decoder: string },
  knobs: Record<string, unknown>, inputTitle: string | undefined, started: number,
): Promise<GenerationOutcome> {
  let yue2Ms = 0;
  // Use the phases the shared poller already fetched for this job.
  const ticker = setInterval(() => {
    const stage = stagesByPhase[job.acePhase ?? ''];
    if (!stage || ctx.signal.aborted || job.status !== 'synth_running') return;
    job.stage = stage[0];
    job.progress = stage[1];
  }, 250);
  try {
    await ctx.pollUntilDone(engineJob, job, ctx.signal);
  } catch (error) {
    if (!ctx.signal.aborted) {
      const status = await aceClient.pollJob(engineJob).catch(() => null) as FlashStatus | null;
      for (const warning of status?.warnings ?? []) logGeneration(job.id, 'WARNING', `Flash: ${warning}`);
      if (status?.error) throw new Error(status.error);
    }
    throw error;
  } finally {
    clearInterval(ticker);
  }
  const detail: FlashStatus = await aceClient.pollJob(engineJob);
  for (const warning of detail.warnings ?? []) logGeneration(job.id, 'WARNING', `Flash: ${warning}`);
  if (!detail.flash_plan) throw new Error('Flash returned no plan');
  let wav: Buffer;
  let lrc = '';
  if (knobs.flashRenderer === 'yue2') {
    const codes = detail.flash_plan.music_codes;
    if (!validFlashCodes(codes)) throw new Error('Flash returned no music codes for YuE2 to render');
    const yue2Started = performance.now();
    wav = await renderWithYue2(job, ctx, knobs, { caption: wire.caption, lyrics: wire.lyrics, seed: wire.seed,
      bpm: Number(detail.flash_plan.bpm) || undefined, keyScale: detail.flash_plan.keyscale }, codes);
    yue2Ms = Math.round(performance.now() - yue2Started);
  } else {
    const response = await aceClient.getJobResult(engineJob);
    if (!response.ok) throw new Error('Could not download the Flash render');
    wav = Buffer.from(await response.arrayBuffer());
    lrc = Buffer.from(response.headers.get('x-lrc-text') ?? '', 'base64').toString('utf8');
  }
  ctx.signal.throwIfAborted();

  job.status = 'saving';
  job.stage = 'Saving audio';
  job.progress = 95;
  const title = captionTitle(inputTitle, wire.caption);
  const filename = libraryAudioFilename(title, 'wav');
  const filepath = path.join(config.data.audioDir, filename);
  fs.writeFileSync(filepath, wav, { flag: 'wx' });
  let audioUrl = '/audio/' + filename;
  const id = randomUUID();
  // The engine reports the files that rendered the song, defaults resolved.
  const { flash_plan: { models, music_codes: codes, ...plan }, abc } = detail;
  const codesPath = flashCodesPath(filename);
  const lrcPath = filepath.replace(/\.[^.]+$/, '.lrc');
  const codeFrames = validFlashCodes(codes) ? codes.length : 0;
  const bpm = Number(plan.bpm) || 0;
  const log: Parameters<typeof runPostProcessingChain>[4] = (level, text) => logGeneration(job.id, level, text);
  const total = Math.round(performance.now() - started);
  const stages = yue2Ms ? [{ name: 'Flash compose', ms: total - yue2Ms }, { name: 'YuE2 render', ms: yue2Ms }]
    : [{ name: 'Flash render', ms: total }];
  let masteredUrl = '';
  let duration: number;
  let rendered = false;
  try {
    duration = wavDurationSec(filepath);
    if (!(duration > 0)) throw new Error('Flash returned an invalid WAV');
    if (codeFrames) fs.writeFileSync(codesPath, JSON.stringify(codes));
    if (lrc) {
      try {
        fs.writeFileSync(lrcPath, lrc);
        log('INFO', `[LRC] saved ${path.basename(lrcPath)} (${lrc.split('\n').length - 1} lines)`);
      } catch (error) {
        log('WARNING', `[LRC] not saved: ${error instanceof Error ? error.message : String(error)}`);
      }
    }
    let quality: TrackQualityScores | undefined;
    if (job.params.postProcessingEnabled !== false) {
      try {
        const processed = await runPostProcessingChain([audioUrl], {
          ...job.params, ppVaeReencode: false, spectralLifterEnabled: false, stableStepOn: false,
        }, 1, job.id, log, stage => { job.stage = stage; });
        masteredUrl = processed.masteredUrls[0] || '';
        quality = processed.qualityScores[0];
        stages.push(...processed.timing);
      } catch (error) {
        ctx.signal.throwIfAborted();
        log('WARNING', `Post-processing failed: ${error instanceof Error ? error.message : String(error)}`);
      }
    } else {
      quality = scoreRawTracks([audioUrl], log)[0];
    }
    ctx.signal.throwIfAborted();
    rendered = true;
    // Last: nothing reads or writes these files after this, and no row or client has the URLs yet.
    [audioUrl, masteredUrl] = await storeRenders([audioUrl, masteredUrl], log);
    const { submission } = ctx.envelope;
    const stored = {
      source: firstText(submission, ['source']) || undefined,
      artist: firstText(submission, ['artist']) || undefined,
      artistName: firstText(submission, ['artistName']) || undefined,
      sourceArtist: firstText(submission, ['sourceArtist']) || undefined,
      backend: 'flash', caption: wire.caption, lyrics: wire.lyrics, seed: wire.seed, randomSeed: false,
      duration: wire.duration, ...knobs, flashAbc: wire.abc, flashStream: wire.stream, flashPlan: plan, flashScore: abc ?? '',
      flashLm: models?.lm || wire.lm || undefined, flashDit: models?.dit || wire.dit || undefined,
      flashDecoder: models?.decoder || wire.decoder || undefined,
      ...(codeFrames ? { flashCodeFrames: codeFrames } : {}),
    };
    getDb().prepare(
      'INSERT INTO songs (id, user_id, title, lyrics, style, caption, audio_url, duration, bpm, key_scale, time_signature, generation_params, mastered_audio_url, quality_scores, backend)'
        + ' VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
    ).run(id, ctx.envelope.userId, title, wire.lyrics, wire.caption, wire.caption, audioUrl,
      duration, bpm, plan.keyscale, plan.timesignature, JSON.stringify(stored),
      masteredUrl, quality?.unmastered || quality?.mastered ? JSON.stringify(quality) : null, 'flash');
  } catch (error) {
    // The song is finished and only its library row is missing, so its files are kept.
    if (rendered) {
      throw new Error(`The song was rendered but could not be added to the library: ${error instanceof Error ? error.message : String(error)}. `
        + `Its audio is kept as ${path.basename(audioUrl)}`, { cause: error });
    }
    fs.rmSync(path.join(config.data.audioDir, path.basename(audioUrl)), { force: true });
    fs.rmSync(codesPath, { force: true });
    fs.rmSync(lrcPath, { force: true });
    if (masteredUrl) fs.rmSync(path.join(config.data.audioDir, path.basename(masteredUrl)), { force: true });
    throw error;
  }

  const totalMs = Math.round(performance.now() - started);
  const artifacts: GenerationArtifact[] = [{ kind: 'audio', trackIndex: 0, url: audioUrl }];
  if (masteredUrl) artifacts.push({ kind: 'mastered', trackIndex: 0, url: masteredUrl });
  const result = {
    audioUrls: [audioUrl], songIds: [id], duration, bpm: bpm || undefined,
    keyScale: plan.keyscale, timeSignature: plan.timesignature, timing: stages, totalMs,
    ...(masteredUrl ? { masteredAudioUrl: masteredUrl, masteredAudioUrls: [masteredUrl] } : {}),
  };
  job.result = result;
  job.stage = 'Complete';
  job.progress = 100;
  job.status = 'succeeded';
  return { endReason: 'completed', stages, artifacts, songIds: [id], result };
}

export const flashBackend: EngineBackend = {
  id: 'flash',
  displayName: 'ACE Music Flash',
  resourcePool: 'gpu',
  lifecycle: {
    async start() {},
    async stop() {},
    status: () => isEngineSuspended() ? 'suspended' : engineReady ? 'ready' : 'down',
  },
  capabilities,
  async models() {
    const model = await props();
    const buckets = { lm: model?.lm ?? [], dit: model?.dit ?? [], decoder: model?.decoder ?? [] };
    const saved = flashSettings();
    const defaults = Object.fromEntries(ROLES.map(key => [key, flashModelDefault(key, saved[key], buckets[key])]));
    for (const key of FOLDER_KEYS) defaults[key] = saved[key];
    const lmAdapters = scanAdapterSlot(ADAPTER_SLOTS[0]);
    const planAdapters = scanAdapterSlot(ADAPTER_SLOTS[2]);
    return {
      buckets, defaults, meta: flashModelMeta(buckets),
      planAdapters, lmAdapters,
      lmAdapterMeta: flashAdapterLmMeta([...new Set([...lmAdapters, ...planAdapters])]),
      adapters: scanAdapterSlot(ADAPTER_SLOTS[1]),
    };
  },
  async selectModel(update) {
    const previous = flashSettings();
    const next = { ...previous };
    for (const [key, value] of Object.entries(update)) {
      if (!Object.hasOwn(previous, key) || typeof value !== 'string') throw new Error('Unknown Flash model bucket: ' + key);
      if (FOLDER_KEYS.includes(key)) {
        const folder = value.trim();
        if (folder && (!path.isAbsolute(folder) || !fs.statSync(folder, { throwIfNoEntry: false })?.isDirectory())) {
          throw new Error('Flash adapter folder must be an absolute path to an existing folder');
        }
        next[key] = folder;
      } else {
        next[key] = value;
      }
    }
    setSetting(SETTING, JSON.stringify(next));
    return { changed: ROLES.some(k => previous[k] !== next[k]) };
  },
  operations: ['text2music', 'cover'],
  resolveRequest,
  async generate(job, ctx) {
    try {
      const outcome = await generate(job, ctx);
      finishGenerationLog(job.id, 'flash');
      return outcome;
    } catch (error) {
      failGenerationLog(job.id, error instanceof Error ? error.message : String(error), 'flash');
      if (!ctx.signal.aborted && job.status !== 'cancelled'
          && !(error instanceof Error && error.message.startsWith('Cancelled'))) throw error;
      job.status = 'cancelled';
      job.stage = 'Cancelled';
      return { endReason: 'cancelled', stages: [], artifacts: [], songIds: [] };
    }
  },
};
