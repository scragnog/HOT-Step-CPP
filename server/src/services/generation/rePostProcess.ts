// generation/rePostProcess.ts — run the PP chain on an already-rendered song
//
// The normal path post-processes a render as the generation finishes. When the
// global post-processing toggle was off at generation time the raw WAV is all
// that exists, and there was no way to change your mind afterwards. This runs
// the same chain over that raw WAV on demand.
//
// Two things make it safe to do after the fact:
//   - runPostProcessingChain() works on a COPY (<base>_mastered.wav) and never
//     touches the raw render, so a re-run cannot damage the original.
//   - a song only carries a mastered_audio_url when a stage actually ran, so
//     an empty column is a reliable "this has never been processed" signal.
//
// The second point is also the safety rule: PP is not idempotent — running a
// mastered file through mastering again overcooks it — so an already-processed
// song is refused rather than stacked.

import fs from 'fs';
import path from 'path';
import { v4 as uuidv4 } from 'uuid';
import { config } from '../../config.js';
import { storeRenders } from '../audio/songFormat.js';
import { getDb } from '../../db/database.js';
import { vstChainActive } from '../../routes/vst.js';
import {
  startGenerationLog, logGeneration, logGenerationParams,
  finishGenerationLog, failGenerationLog,
} from '../logger.js';
import { runOnGpuLane, gpuLaneAhead } from './gpuLane.js';
import { runPostProcessingChain, normalizePpParams, type PostProcessParams } from './postProcessing.js';
import { registerJobsBusyCheck, trackBusy } from '../../dataroot/pointer.js';

export interface RePostProcessJob {
  id: string;
  songId: string;
  status: 'pending' | 'running' | 'succeeded' | 'failed';
  stage: string;
  error?: string;
  warnings?: string[];
  /** Set on success — the URL now stored in songs.mastered_audio_url. */
  masteredAudioUrl?: string;
  createdAt: number;
  /** Set when the job reaches a terminal state; the TTL runs from here. */
  finishedAt?: number;
}

const jobs = new Map<string, RePostProcessJob>();
registerJobsBusyCheck('post-processing', jobs);

/** Songs with a re-run in flight, so a double-click cannot start two. */
const inFlight = new Set<string>();

// Terminal jobs are only kept long enough for the browser to poll the result.
export const JOB_TTL_MS = 30 * 60 * 1000;
/** Drops terminal jobs older than the TTL, counted from when they finished. */
export function pruneJobs(map: Map<string, RePostProcessJob>, now = Date.now()): void {
  for (const [id, job] of map) {
    if (job.finishedAt !== undefined && now - job.finishedAt > JOB_TTL_MS) map.delete(id);
  }
}
setInterval(() => pruneJobs(jobs), 5 * 60 * 1000).unref();

export function getRePostProcessJob(jobId: string): RePostProcessJob | undefined {
  const job = jobs.get(jobId);
  return job && withQueuePosition(job);
}

function withQueuePosition(job: RePostProcessJob): RePostProcessJob {
  if (job.status !== 'pending') return job;
  const ahead = gpuLaneAhead('postprocess:' + job.id);
  return ahead === null ? job : { ...job, stage: ahead ? `Queued (${ahead} ahead)` : 'Queued' };
}

/** The in-flight job for a song, if any. Lets the UI re-attach after a reload. */
export function findRePostProcessJobBySong(songId: string): RePostProcessJob | undefined {
  for (const job of jobs.values()) {
    if (job.songId === songId && (job.status === 'pending' || job.status === 'running')) return withQueuePosition(job);
  }
  return undefined;
}

/**
 * Names the stages this params object would actually run, in chain order.
 * Empty means the chain would copy the WAV, change nothing, delete the copy
 * and report success — which looks exactly like a bug from the outside, so
 * callers refuse the request instead of running it.
 *
 * Mirrors the gates in runPostProcessingChain(); keep the two in step.
 */
export function requestedPpStages(params: PostProcessParams): string[] {
  const stages: string[] = [];
  if (params.hissyEnabled && (params.hissyStrength ?? 1) > 0) stages.push('Hissyfilter');
  if (params.mm3RefinerEnabled && params.mm3RefinerMix !== 0) stages.push('MM3 refiner');
  if (params.stableStepOn ?? params.stableStep) stages.push('StableStep');
  if (params.ppVaeReencode) stages.push('PP-VAE re-encode');
  if (params.spectralLifterEnabled) stages.push('Spectral Lifter');
  if (params.vocalNaturalizerEnabled && !params.instrumental) stages.push('Vocal Naturalizer');
  if ((params.gainOffsetDb ?? 0) !== 0) stages.push('Gain Offset');
  const albumMaster = params.masterToAlbumLyricsSet !== undefined && params.masterToAlbumLyricsSet !== null;
  if (!albumMaster && vstChainActive()) stages.push('VST chain');
  if (params.masteringEnabled && (params.masteringReference || albumMaster)) stages.push('Mastering');
  if (params.lufsEnabled && params.lufsTarget !== undefined) stages.push('Final Normalizer');
  return stages;
}

/** A song row's generation_params, or {} if it is missing or malformed. */
function safeParseGenerationParams(song: any): Record<string, any> {
  try {
    return song.generation_params ? JSON.parse(song.generation_params) : {};
  } catch {
    return {};
  }
}

export type PpEligibility =
  | { ok: true; rawWavPath: string; audioUrl: string }
  | {
      ok: false;
      status: number;
      error: string;
      /** Set when the refusal is specifically "it already has a master". */
      alreadyProcessed?: boolean;
      masteredAudioUrl?: string;
    };

/**
 * Everything that must hold before a song can be post-processed after the fact.
 * Kept next to the runner so the route and the runner cannot disagree.
 */
export function checkPpEligibility(song: any): PpEligibility {
  if (!song) return { ok: false, status: 404, error: 'Song not found' };
  if (song.mastered_audio_url) {
    return {
      ok: false,
      status: 409,
      error: 'This track has already been post-processed. Running the chain again would overcook it.',
      // Handed back so a browser holding a stale copy of this song can correct
      // itself. Without it the client keeps believing the track is unprocessed:
      // it offers "Run Post-Processing" (which 409s) and hides "Remove
      // Post-Processed Version" (which is the thing actually needed).
      alreadyProcessed: true,
      masteredAudioUrl: song.mastered_audio_url,
    };
  }
  if (inFlight.has(song.id)) {
    return { ok: false, status: 409, error: 'Post-processing is already running for this track' };
  }

  const audioUrl: string = song.audio_url || '';
  if (!audioUrl) return { ok: false, status: 400, error: 'Song has no audio file' };
  if (!/\.(wav|flac)$/i.test(audioUrl)) {
    return { ok: false, status: 400, error: 'Post-processing needs the raw WAV or FLAC render, and this song is neither' };
  }

  const rawWavPath = path.join(config.data.audioDir, path.basename(audioUrl));
  if (!fs.existsSync(rawWavPath)) {
    return { ok: false, status: 404, error: 'Audio file not found on disk' };
  }
  return { ok: true, rawWavPath, audioUrl };
}

/**
 * Throw away a song's post-processed version: delete the file and clear the
 * column, leaving the raw render exactly as it was.
 *
 * This is the escape hatch for the no-double-cook rule. Refusing a second pass
 * is right — the chain is not idempotent — but without a way back, one bad
 * pass locks a keeper out of post-processing forever. That is not theoretical:
 * a pass run with an empty params object produced a VST-chain-only master and
 * blocked the real one.
 *
 * Returns false when the song had no mastered version to remove.
 */
export function revertPostProcessing(song: any): boolean {
  if (!song) throw Object.assign(new Error('Song not found'), { status: 404 });
  if (inFlight.has(song.id)) {
    throw Object.assign(
      new Error('Post-processing is still running for this track'),
      { status: 409 },
    );
  }

  const masteredUrl: string = song.mastered_audio_url || '';
  if (!masteredUrl) return false;

  // Clear the row first. A failed unlink (file locked by a player) must not
  // leave the song pointing at a file we have decided is gone.
  getDb().prepare(`UPDATE songs SET mastered_audio_url = '',
    quality_scores = CASE WHEN json_valid(quality_scores)
      THEN json_remove(quality_scores, '$.mastered') ELSE '' END WHERE id = ?`).run(song.id);

  const filePath = path.join(config.data.audioDir, path.basename(masteredUrl));
  try {
    if (fs.existsSync(filePath)) fs.unlinkSync(filePath);
  } catch (err: any) {
    console.warn(`[PostProcess] Could not delete ${filePath}: ${err.message}`);
  }

  // Any finished job record for this song is now describing a file that no
  // longer exists; drop it so the UI cannot offer a stale "complete".
  for (const [jobId, job] of jobs) {
    if (job.songId === song.id) jobs.delete(jobId);
  }

  console.log(`[PostProcess] Reverted song ${song.id} (removed ${masteredUrl})`);
  return true;
}

/**
 * Queue a post-processing pass for an already-rendered song and return its job
 * id immediately. The pass itself waits for the GPU lane, so it never competes
 * with a running generation.
 *
 * `params` arrives from the browser holding the live PP settings. The master
 * switch is forced on here: the request itself is the user overriding the
 * global toggle.
 */
export function startRePostProcess(song: any, params: PostProcessParams): RePostProcessJob {
  const eligibility = checkPpEligibility(song);
  if (!eligibility.ok) {
    throw Object.assign(new Error(eligibility.error), { status: eligibility.status });
  }

  const { audioUrl } = eligibility;
  const jobId = uuidv4();
  const job: RePostProcessJob = {
    id: jobId,
    songId: song.id,
    status: 'pending',
    stage: 'Queued',
    createdAt: Date.now(),
  };
  jobs.set(jobId, job);
  inFlight.add(song.id);

  // Three fields belong to the SONG, not to the current form state, and taking
  // them from the browser would post-process this render as if it were whatever
  // is loaded in the panel right now:
  //   instrumental — decides whether the Vocal Naturalizer runs at all
  //   caption      — the StableStep/SA3 refine prompt
  //   seed         — what stableStepSeedFollowsDit follows
  const genParams = safeParseGenerationParams(song);
  // The description SA3 refines against, best source first: what the track was
  // generated from, then what the Metadata Editor put on the row (the only
  // way an imported track — or any track whose caption was wrong — can get
  // one), then the style text.
  const songCaption: string = genParams.caption || song.caption || song.style || '';
  const ppParams: PostProcessParams = normalizePpParams(
    {
      ...params,
      // Forced on regardless of what the browser sent — the request itself is
      // the user overriding the global toggle.
      postProcessingEnabled: true,
      instrumental: !!genParams.instrumental,
      seed: typeof genParams.seed === 'number' ? genParams.seed : undefined,
    },
    [songCaption],
  );
  const stages = requestedPpStages(ppParams);

  // StableStep is the one stage that is CONDITIONED: SA3 refines the audio
  // towards a text prompt built from this description. With nothing to build
  // from, buildStableStepPrompt() falls back to a bare "Instrumental track",
  // and the refine pulls the track towards a generic instrumental instead of
  // towards itself. That is not a stage running badly, it is a stage running
  // on the wrong input — so say so rather than spend a GPU slot on it.
  // Imports are where this bites: nothing generated them, so nothing wrote a
  // caption.
  if (stages.includes('StableStep') && !songCaption.trim()) {
    inFlight.delete(song.id);
    jobs.delete(jobId);
    throw Object.assign(
      new Error(
        'StableStep needs a description of this track to refine towards, and this one has none. '
        + 'Add a genre or style in Edit Metadata (the "Genre / Style" field), or turn StableStep off '
        + 'and run the rest of the chain.'
      ),
      { status: 400 },
    );
  }
  // Gain, a VST chain, reference mastering and the normalizer are CPU work;
  // only StableStep, the PP-VAE re-encode, the Spectral Lifter and the Vocal
  // Naturalizer touch the engine. A chain made only of CPU stages does not
  // belong behind a render in the GPU lane (Rob, 2026-09-09).
  const CPU_ONLY_STAGES = new Set(['Gain Offset', 'VST chain', 'Mastering', 'Final Normalizer']);
  const cpuOnly = stages.length > 0 && stages.every(s => CPU_ONLY_STAGES.has(s));
  if (cpuOnly) job.stage = 'Queued (CPU only, runs now)';

  startGenerationLog(jobId, 'postprocess');
  logGeneration(jobId, 'INFO', `[Post-Processing] Re-run for song ${song.id} (${song.title || 'untitled'})`);
  logGeneration(jobId, 'INFO', `[Post-Processing] Source: ${audioUrl}`);
  logGeneration(jobId, 'INFO', `[Post-Processing] Stages: ${stages.join(' -> ')}`);
  logGenerationParams(jobId, ppParams as Record<string, any>);
  if (cpuOnly) logGeneration(jobId, 'INFO', '[Post-Processing] CPU-only chain: running beside the GPU lane');

  const lane = cpuOnly
    ? (fn: () => Promise<void>) => fn()
    : (fn: () => Promise<void>) => runOnGpuLane(fn, { label: 'postprocess:' + jobId });
  void trackBusy('post-processing', lane(async () => {
    job.status = 'running';
    job.stage = 'Starting...';

    const result = await runPostProcessingChain(
      [audioUrl],
      ppParams,
      1,
      jobId,
      (level, msg) => logGeneration(jobId, level, msg),
      (stage) => { job.stage = stage; },
    );

    let masteredUrl = result.masteredUrls[0] || '';
    if (result.warnings?.length) job.warnings = result.warnings;
    if (!masteredUrl && result.errors?.length) throw new Error(result.errors.join('; '));
    if (!masteredUrl && result.warnings?.length) {
      job.status = 'succeeded';
      job.stage = result.warnings.join('; ');
      finishGenerationLog(jobId, 'postprocess');
      return;
    }
    if (!masteredUrl) {
      // Every requested stage declined to run — a missing model, or a VST that
      // failed to load. Reporting success here would leave the user wondering
      // why nothing changed.
      throw new Error(
        'The chain ran but no stage produced audio — check the engine log for a missing model or a failed VST'
        + (stages.length ? ` (requested: ${stages.join(', ')})` : ''),
      );
    }

    [masteredUrl] = await storeRenders([masteredUrl], (level, msg) => logGeneration(jobId, level, msg));

    const quality = result.qualityScores[0];
    const qualityJson = (quality?.unmastered || quality?.mastered) ? JSON.stringify(quality) : '';
    if (qualityJson) {
      getDb().prepare('UPDATE songs SET mastered_audio_url = ?, quality_scores = ? WHERE id = ?')
        .run(masteredUrl, qualityJson, song.id);
    } else {
      getDb().prepare('UPDATE songs SET mastered_audio_url = ? WHERE id = ?')
        .run(masteredUrl, song.id);
    }

    job.masteredAudioUrl = masteredUrl;
    job.status = 'succeeded';
    job.stage = 'Complete';
    logGeneration(jobId, 'INFO', `[Post-Processing] Wrote ${masteredUrl}`);
    finishGenerationLog(jobId, 'postprocess');
    console.log(`[PostProcess] Song ${song.id}: ${masteredUrl}`);
  }).catch((err: any) => {
    const msg = err?.message || String(err);
    job.status = 'failed';
    job.error = msg;
    job.stage = 'Failed';
    logGeneration(jobId, 'ERROR', `[Post-Processing] ${msg}`);
    failGenerationLog(jobId, msg, 'postprocess');
    console.error(`[PostProcess] Song ${song.id} failed: ${msg}`);
  }).finally(() => {
    job.finishedAt = Date.now();
    inFlight.delete(song.id);
  }));

  return withQueuePosition(job);
}
