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
import { captionTitle, libraryAudioFilename } from '../../library/audioFilename.js';
import type { GenerationJob } from '../../generation/jobTypes.js';
import { scoreRawTracks } from '../../generation/postProcessing.js';
import { logGeneration } from '../../logger.js';
import type {
  BackendCapabilities, BackendModelSelection, EngineBackend, GenerationContext, GenerationOutcome, ResolvedRequest,
} from '../types.js';

const MAX_DURATION = 600;
const MIN_DURATION = 2 / 25;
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
}

interface FlashStatus extends AceJobStatus {
  flash_plan?: FlashPlan;
  abc?: string;
  error?: string;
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

// The chosen LM, DiT and decoder files. Empty lets the engine take the largest installed.
const SETTING = 'flash_models';
const ROLES = ['lm', 'dit', 'decoder'] as const;
export function flashSelection(): BackendModelSelection {
  let saved: BackendModelSelection = {};
  try { saved = JSON.parse(getSetting(SETTING, '{}')); } catch { /* use defaults */ }
  return Object.fromEntries(ROLES.map(k => [k, typeof saved?.[k] === 'string' ? saved[k] : '']));
}

async function capabilities(): Promise<BackendCapabilities> {
  const model = await props();
  return {
    backend: 'flash',
    up: model?.synth_ready === true,
    core: {
      duration: { max: MAX_DURATION, auto: true },
      bpm: false, keyscale: false, negativePrompt: false, batch: { max: 1 }, seed: true,
      loraTrigger: false, modelsMissing: model?.synth_ready === false,
      modelsMissingHint: 'the Flash LM, DiT and decoder GGUFs',
    },
    features: {
      models: true, lm: false, plugins: false, samplerPlugins: false,
      adapters: false, lmAdapters: false, lmAdapterSelectable: false,
      postProcess: false, stableStep: false, whisper: false, lyricTimestamps: false,
      forcedAlignment: false, cover: false, repaint: false, lego: false, extract: false,
      streaming: false, training: false, midi: false, stems: false, understand: false,
      conceptSteering: false,
    },
    extensions: [
      { key: 'flashDepth', label: 'LM depth', type: 'slider', default: 2, min: 1, max: 3, step: 1 },
      {
        key: 'flashStream', type: 'toggle', label: 'Play While Rendering', default: true,
        hint: 'Start listening while the language model is still writing the song. Flash renders it in '
          + '30-second windows that overlap by 10 seconds, so audio starts after the first window. '
          + 'Off renders the whole song in one pass; the two give slightly different audio for the same seed. '
          + 'Streaming keeps all three models loaded at once.',
      },
    ],
  };
}

function firstText(input: Readonly<Record<string, unknown>>, keys: readonly string[]): string {
  for (const key of keys) {
    const value = input[key];
    if (typeof value === 'string' && value.trim()) return value.trim();
  }
  return '';
}

function resolveRequest(input: Readonly<Record<string, unknown>>): ResolvedRequest {
  const duration = input.duration === undefined || input.duration === 0 || input.duration === -1
    ? undefined : input.duration;
  if (duration !== undefined && (typeof duration !== 'number' || !Number.isFinite(duration)
      || duration < MIN_DURATION || duration > MAX_DURATION)) {
    throw new Error('Flash duration must be between 0.08 and 600 seconds');
  }
  const depth = input.flashDepth ?? 2;
  if (depth !== 1 && depth !== 2 && depth !== 3) throw new Error('Flash depth must be 1, 2 or 3');
  const stream = input.flashStream ?? true;
  if (typeof stream !== 'boolean') throw new Error('Flash streaming must be on or off');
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
    options: { flashDepth: depth, flashStream: stream },
    policy: { retry: { maxAttempts: 1, reseedOnRetry: false } },
  };
}

async function generate(job: GenerationJob, ctx: GenerationContext): Promise<GenerationOutcome> {
  const started = performance.now();
  const { caption, lyrics, duration, seed: requestedSeed, title: inputTitle } = ctx.envelope.common;
  const depth = ctx.envelope.options.flash?.flashDepth;
  const stream = ctx.envelope.options.flash?.flashStream !== false;
  const seed = requestedSeed ?? randomInt(2 ** 32);
  // A chosen file deleted since falls back to the default, as the picker shows it.
  const listed = await props();
  const [lm, dit, decoder] = ROLES.map(k => {
    const name = ctx.envelope.models[k] ?? '';
    return listed?.[k].includes(name) ? name : '';
  });
  const wire = { caption, lyrics, duration, seed, depth, stream, lm, dit, decoder };
  ctx.signal.throwIfAborted();
  ctx.attempt.effective.seed = seed;
  job.status = 'synth_running';
  job.stage = 'Starting ACE Music Flash';
  job.progress = 5;
  const response = await fetch(config.aceServer.url + '/flash/synth', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(wire),
    // Once submitted, record the job id even if cancellation arrives before the response.
    signal: AbortSignal.timeout(10_000),
  });
  if (!response.ok) {
    const body = await response.json().catch(() => null) as { error?: string } | null;
    throw new Error(body?.error || 'Flash engine returned HTTP ' + response.status);
  }
  const { job_id: engineJob, streaming } = await response.json() as { job_id: string; streaming?: boolean };
  job.aceJobId = engineJob;
  // The live player (GET /api/generate/mm3/stream/:id) is shared with MM3 and keys on these.
  job.mm3Streaming = streaming === true;
  job.mm3Duration = duration ?? 0;
  job.mm3Takes = 1;
  ctx.attempt.engineJobIds.push(engineJob);
  ctx.hooks.onEngineJob(engineJob);
  return finishJob(job, ctx, engineJob, wire, inputTitle, started);
}

async function finishJob(
  job: GenerationJob, ctx: GenerationContext, engineJob: string,
  wire: { caption: string; lyrics: string; duration?: number; seed: number; depth: unknown; stream: boolean;
    lm: string; dit: string },
  inputTitle: string | undefined, started: number,
): Promise<GenerationOutcome> {
  // Use the phases the shared poller already fetched for this job.
  const ticker = setInterval(() => {
    const stage = stagesByPhase[job.acePhase ?? ''];
    if (!stage || ctx.signal.aborted || job.status !== 'synth_running') return;
    job.stage = stage[0];
    job.progress = stage[1];
  }, 250);
  try {
    await ctx.pollUntilDone(engineJob, job, ctx.signal, ctx.envelope.policy.timeoutMinutes);
  } catch (error) {
    if (!ctx.signal.aborted) {
      const status = await aceClient.pollJob(engineJob).catch(() => null) as FlashStatus | null;
      if (status?.error) throw new Error(status.error);
    }
    throw error;
  } finally {
    clearInterval(ticker);
  }
  const detail: FlashStatus = await aceClient.pollJob(engineJob);
  if (!detail.flash_plan) throw new Error('Flash returned no plan');
  const response = await aceClient.getJobResult(engineJob);
  if (!response.ok) throw new Error('Could not download the Flash render');
  const wav = Buffer.from(await response.arrayBuffer());
  ctx.signal.throwIfAborted();

  job.status = 'saving';
  job.stage = 'Saving audio';
  job.progress = 95;
  const title = captionTitle(inputTitle, wire.caption);
  const filename = libraryAudioFilename(title, 'wav');
  const filepath = path.join(config.data.audioDir, filename);
  fs.writeFileSync(filepath, wav, { flag: 'wx' });
  const audioUrl = '/audio/' + filename;
  const id = randomUUID();
  const { flash_plan: plan, abc } = detail;
  const bpm = Number(plan.bpm) || 0;
  let duration: number;
  try {
    duration = wavDurationSec(filepath);
    if (!(duration > 0)) throw new Error('Flash returned an invalid WAV');
    // Flash has no post-processing chain, so score the raw render like the
    // other backends do when post-processing is off (#448).
    const quality = scoreRawTracks([audioUrl], (level, text) => logGeneration(job.id, level, text))[0];
    const stored = {
      backend: 'flash', caption: wire.caption, lyrics: wire.lyrics, seed: wire.seed, randomSeed: false,
      duration: wire.duration, flashDepth: wire.depth, flashStream: wire.stream, flashPlan: plan, flashScore: abc ?? '',
      flashLm: wire.lm || undefined, flashDit: wire.dit || undefined,
    };
    getDb().prepare(
      'INSERT INTO songs (id, user_id, title, lyrics, style, caption, audio_url, duration, bpm, key_scale, time_signature, generation_params, quality_scores, backend)'
        + ' VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
    ).run(id, ctx.envelope.userId, title, wire.lyrics, wire.caption, wire.caption, audioUrl,
      duration, bpm, plan.keyscale, plan.timesignature, JSON.stringify(stored),
      quality?.unmastered ? JSON.stringify(quality) : null, 'flash');
  } catch (error) {
    fs.rmSync(filepath, { force: true });
    throw error;
  }

  const totalMs = Math.round(performance.now() - started);
  const stages = [{ name: 'Flash render', ms: totalMs }];
  const result = {
    audioUrls: [audioUrl], songIds: [id], duration, bpm: bpm || undefined,
    keyScale: plan.keyscale, timeSignature: plan.timesignature, timing: stages, totalMs,
  };
  job.result = result;
  job.stage = 'Complete';
  job.progress = 100;
  job.status = 'succeeded';
  return { endReason: 'completed', stages, artifacts: [{ kind: 'audio', trackIndex: 0, url: audioUrl }], songIds: [id], result };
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
    // The engine lists the largest file first and renders with it when nothing is chosen.
    const saved = flashSelection();
    const defaults = Object.fromEntries(Object.entries(buckets).map(([key, names]) =>
      [key, names.includes(saved[key]) ? saved[key] : names[0] ?? '']));
    return { buckets, defaults };
  },
  async selectModel(update) {
    const previous = flashSelection();
    for (const key of Object.keys(update)) {
      if (!(key in previous) || typeof update[key] !== 'string') throw new Error(`Unknown Flash model bucket: ${key}`);
    }
    const next = { ...previous, ...update };
    setSetting(SETTING, JSON.stringify(next));
    return { changed: ROLES.some(k => previous[k] !== next[k]) };
  },
  operations: ['text2music'],
  resolveRequest,
  async generate(job, ctx) {
    try {
      return await generate(job, ctx);
    } catch (error) {
      if (!ctx.signal.aborted && job.status !== 'cancelled'
          && !(error instanceof Error && error.message.startsWith('Cancelled'))) throw error;
      job.status = 'cancelled';
      job.stage = 'Cancelled';
      return { endReason: 'cancelled', stages: [], artifacts: [], songIds: [] };
    }
  },
};
