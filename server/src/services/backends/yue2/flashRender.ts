// Renderer: Flash. YuE2 composes (plan, score, music codes) and Flash's DiT and
// decoder render those codes as music_codes: the same music with Flash's sound.
// The reverse of flash/yue2Render.ts. The choice is the job's own yue2Renderer,
// never a stored setting. Flash's DiT also reads a plan, which YuE2 does not
// write, so it gets this song's caption, lyrics, and the tempo, metre and key
// of the score YuE2 composed from.
import { aceClient, type AceJobStatus } from '../../aceClient.js';
import { evictOtherFamilies } from '../../generation/residency.js';
import type { GenerationJob } from '../../generation/jobTypes.js';
import { validFlashCodes } from '../flash/codes.js';
import { flashScoreMetas } from '../flash/cover.js';
import { flashDitFiles, submitFlash, type FlashDitOptions } from '../flash/index.js';
import type { Yue2SynthRequest, Yue2TrackDetail } from './client.js';
import type { Yue2GenerationDeps } from './generate.js';

/** Flash renders at most 600 s: 15000 codes. YuE2 can compose 900 s. */
export const FLASH_MAX_CODES = 15000;

export interface Yue2FlashRender extends Omit<FlashDitOptions, 'models'> {
  files: Record<string, string>;
  caption: string;
}

/** The Flash song whose codes this job renders as they are, if any. A cover, continuation or build
 *  session brings its own source and wins over an ID left in the params. */
export function yue2FlashSong(params: any): string | undefined {
  const song = params?.yue2FlashCodes;
  return typeof song === 'string' && song && params.yue2Build?.session === undefined
    && !params.yue2Cover && !params.yue2Continuation ? song : undefined;
}

/** Whether Flash renders this job. A build's kept takes and a Flash song's own codes are YuE2's to render. */
export function flashRendersYue2(params: any): boolean {
  return params?.yue2Renderer === 'flash' && !params.yue2Build && !yue2FlashSong(params);
}

/** Fits the YuE2 request to Flash and finds Flash's files, before YuE2 spends a minute composing. */
export async function prepareFlashRender(
  { models, ...dit }: FlashDitOptions, req: Yue2SynthRequest, caption: string, note: (text: string) => void,
): Promise<Yue2FlashRender> {
  // Flash refuses an empty caption; YuE2 takes one.
  const text = caption.trim() || req.style.trim();
  if (!text || Buffer.byteLength(text) > 4096) throw new Error('Renderer: Flash needs a style caption of at most 4096 bytes');
  if (Buffer.byteLength(req.lyrics ?? '') > 16384) throw new Error('Renderer: Flash takes at most 16384 bytes of lyrics');
  // Variations are takes of YuE2's own renderer over one song.
  if ((req.synth_batch_size ?? 1) > 1) note('Variations are off: Flash renders each song once.');
  delete req.synth_batch_size;
  if ((req.semantic_max_tokens ?? 0) > FLASH_MAX_CODES) {
    req.semantic_max_tokens = FLASH_MAX_CODES;
    note('Max Song Length lowered to 10 minutes, the longest song Flash renders.');
  }
  return { ...dit, files: await flashDitFiles(models), caption: text };
}

/** The /flash/synth request for one composed track. */
export function flashRenderRequest(
  flash: Yue2FlashRender, track: Yue2TrackDetail, req: Yue2SynthRequest, params: any,
): Record<string, unknown> {
  const metas = flashScoreMetas(track.abc ?? req.abc ?? '');
  const bpm = Number(params.bpm);
  const key = typeof params.keyScale === 'string' ? params.keyScale.trim().replace(/^([A-G])b/, '$1♭') : '';
  const seed = [track.noise_seed, track.seed].find(s => s !== undefined && Number(s) >= 0) ?? 0;
  return {
    ...flash.files, music_codes: track.semantic_ids, caption: flash.caption, lyrics: req.lyrics ?? '',
    // No score (Chain of Thought off): the song's own fields. Flash reads a blank one as N/A.
    bpm: metas.bpm ?? (bpm >= 0.08 && bpm <= 300 ? bpm : undefined),
    keyscale: metas.keyscale ?? (key || undefined), timesignature: metas.timesignature,
    seed: Number(BigInt(seed) % 4294967296n),  // YuE2 seeds run to uint64
    sampler: flash.sampler, steps: flash.steps || undefined,
    cfg_scale: flash.guidance > 1 ? flash.guidance : undefined,
  };
}

/** Each composed track as a Flash WAV, in track order. */
export async function renderWithFlash(
  job: GenerationJob, deps: Pick<Yue2GenerationDeps, 'attempt' | 'pollUntilDone' | 'signal'>, flash: Yue2FlashRender,
  tracks: readonly Yue2TrackDetail[], req: Yue2SynthRequest, log: (text: string) => void,
): Promise<Buffer[]> {
  if (!tracks.length || !tracks.every(t => validFlashCodes(t.semantic_ids))) {
    throw new Error('YuE2 returned no music codes for Flash to render');
  }
  job.stage = 'Flash: rendering the YuE2 music';
  job.progress = 70;
  await evictOtherFamilies('flash');
  const wavs: Buffer[] = [];
  for (const [i, track] of tracks.entries()) {
    deps.signal.throwIfAborted();
    if (tracks.length > 1) job.stage = `Flash: rendering the YuE2 music (${i + 1} of ${tracks.length})`;
    const wire = flashRenderRequest(flash, track, req, job.params);
    log(`[Flash] Rendering ${track.semantic_ids!.length} YuE2 codes: ${JSON.stringify({ ...wire, music_codes: undefined, lyrics: undefined })}`);
    const { job_id } = await submitFlash(wire);
    job.aceJobId = job_id;
    deps.attempt?.engineJobIds.push(job_id);
    await deps.pollUntilDone(job_id, job, deps.signal);
    // An engine from before music_codes ignores the field and writes a song of its own.
    const { flash_plan: plan } = await aceClient.pollJob(job_id) as AceJobStatus & { flash_plan?: { music_codes?: number[] } };
    if (plan?.music_codes?.join() !== track.semantic_ids!.join()) {
      throw new Error('This engine cannot render YuE2 codes with Flash yet. Rebuild or update the engine.');
    }
    const response = await aceClient.getJobResult(job_id);
    if (!response.ok) throw new Error('Could not download the Flash render');
    wavs.push(Buffer.from(await response.arrayBuffer()));
    job.progress = 70 + Math.round(25 * (i + 1) / tracks.length);
  }
  return wavs;
}
