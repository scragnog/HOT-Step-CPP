// Renderer: YuE2. Flash composes (plan, score, music tokens) and YuE2 renders
// those tokens as codec_ids, the same route as Render with YuE2: same music.
// The YuE2 settings are the ones last used in YuE2 mode, sent by the UI; the
// LM pack and decoder are YuE2's saved picks, frozen at submit, without
// adapters (the Flash bar shows no adapter picker for them).
import { aceClient } from '../../aceClient.js';
import { evictOtherFamilies } from '../../generation/residency.js';
import { logGeneration } from '../../logger.js';
import type { GenerationJob } from '../../generation/jobTypes.js';
import type { GenerationContext } from '../types.js';
import { splitMultipartMixed, yue2Synth } from '../yue2/client.js';
import { mapYue2Params } from '../yue2/generate.js';
import { yue2CoverPickBase, yue2PersistedSelection, type Yue2PersistedSelection } from '../yue2/index.js';

export type FlashRenderer = 'flash' | 'yue2';

/** YuE2 mode's settings as sent by the UI: plain yue2* values only. */
export function flashYue2Settings(raw: unknown): Record<string, unknown> {
  if (raw !== undefined && (typeof raw !== 'object' || raw === null || Array.isArray(raw))) {
    throw new Error('Flash YuE2 renderer settings must be an object');
  }
  return Object.fromEntries(Object.entries(raw ?? {}).filter(([key, value]) =>
    /^yue2[A-Z]/.test(key) && key !== 'yue2FlashCodes' && ['string', 'number', 'boolean'].includes(typeof value)));
}

/** The YuE2 pick and settings a Flash job renders with, captured when it is submitted. */
export function flashYue2Options(input: Readonly<Record<string, unknown>>): Record<string, unknown> {
  return { flashYue2: flashYue2Settings(input.flashYue2), flashYue2Pick: yue2CoverPickBase(yue2PersistedSelection()) };
}

export async function renderWithYue2(job: GenerationJob, ctx: GenerationContext, knobs: Record<string, unknown>,
  text: { caption: string; lyrics: string; seed: number; bpm?: number; keyScale?: string }, codes: number[]): Promise<Buffer> {
  const pick = knobs.flashYue2Pick as Yue2PersistedSelection;
  const settings = (knobs.flashYue2 ?? {}) as Record<string, unknown>;
  const { req, notes } = mapYue2Params({ ...settings, prompt: text.caption, lyrics: text.lyrics,
    instrumental: !text.lyrics.trim(), seed: text.seed, bpm: text.bpm, keyScale: text.keyScale,
    yue2BatchSize: 1, yue2Variations: 1 }, pick);
  for (const key of ['abc', 'lyric_schedule', 'semantic_retries', 'songs', 'continue_codec_ids', 'preview_max_frames',
    'render_from_frame', 'plan_only', 'plan_continue', 'semantic_only'] as const) delete req[key];
  Object.assign(req, { codec_ids: codes, cot: 'off', lm_batch_size: 1, synth_batch_size: 1 });
  for (const note of notes) logGeneration(job.id, 'INFO', `[YuE2] ${note}`);
  logGeneration(job.id, 'INFO', `[YuE2] Rendering ${codes.length} Flash codec frames with LM ${req.lm_type || '(default)'}`
    + `, decoder ${req.vae_variant || '(default)'}, style "${req.style}"`);
  job.stage = 'YuE2: rendering the Flash music';
  job.progress = 70;
  await evictOtherFamilies('yue2');
  ctx.signal.throwIfAborted();
  const sub = await yue2Synth(req);
  job.aceJobId = sub.job_id;
  ctx.attempt.engineJobIds.push(sub.job_id);
  ctx.hooks.onEngineJob(sub.job_id);
  await ctx.pollUntilDone(sub.job_id, job, ctx.signal, ctx.envelope.policy.timeoutMinutes);
  const response = await aceClient.getJobResult(sub.job_id);
  if (!response.ok) throw new Error('Could not download the YuE2 render');
  const body = Buffer.from(await response.arrayBuffer());
  const type = response.headers.get('content-type') ?? 'audio/wav';
  const wav = type.startsWith('multipart/mixed') ? splitMultipartMixed(body, type)[0] : body;
  if (!wav?.length) throw new Error('YuE2 returned no audio');
  return wav;
}
