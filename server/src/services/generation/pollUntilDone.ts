import { aceClient, aceJobFailure } from '../aceClient.js';
import { engineCrashSeq } from '../aceEngineProcess.js';
import { currentWorker } from '../engineWorkers.js';
import { generationTimeoutMinutes } from './timeout.js';
import type { GenerationJob } from './jobTypes.js';

export interface PollWatchdogOptions {
  /** Submitted YuE2 chunk cap, bounded by the 22500-frame (15 min) song ceiling.
   *  Used only during NAR, including the completed semantic handoff. */
  narChunkFrames?: number;
  /** Completion phases with no guaranteed intermediate ticks. These use the
   *  wall-clock timeout instead of an inactivity deadline. Opt-in per backend. */
  quietCompletionPhases?: readonly string[];
}

/** Poll ace-server job until completion, with stall detection watchdog.
 *  If job.stage/progress don't change for STALE_TIMEOUT_MS, the job is
 *  considered stalled and is cancelled + failed. This prevents a single
 *  wedged generation from blocking the entire queue for 45 minutes. */
export async function pollUntilDone(aceJobId: string, job: GenerationJob, signal: AbortSignal, timeoutMinutes?: number, options: PollWatchdogOptions = {}): Promise<void> {
  const POLL_INTERVAL = 500;          // ms — 500ms is tight enough for UI, avoids hammering
  const clampedTimeout = generationTimeoutMinutes(timeoutMinutes ?? job.envelope?.policy?.timeoutMinutes);
  const MAX_WALL_MS = clampedTimeout * 60 * 1000;
  const STALE_TIMEOUT_MS = 120_000;   // 2 min with no progress = stalled
  // VAE decode reports once per tile and nothing in between, so its quiet
  // period is a whole tile. At chunk=1024 that is minutes on slower hardware,
  // and the flat 2 min window cancelled live decodes as wedged (#96). The
  // engine then finished the track anyway and the user was left with a job
  // marked red and no way to reach the audio.
  const STALE_TIMEOUT_VAE_MS = 900_000;  // 15 min — one tile, generously
  // The same shape applies to every stage that is one fixed string for the
  // whole of a long operation: model loads, the adapter merge (a LoKR with F32
  // promotion can take minutes and prints nothing until it is done, #106), FSQ
  // decode, DiT setup, the VAE encodes, and "Synthesizing..." before the first
  // step line (#96). Only a stage that ticks ("... Step n/total") can be
  // judged on a 2 min silence; everything else gets the quiet window, and the
  // wall-clock timeout below remains the backstop for a genuine hang.
  const STALE_TIMEOUT_QUIET_MS = STALE_TIMEOUT_VAE_MS;
  // Older engines report only at chunk boundaries. Budget 400 ms per frame
  // plus 2 min for setup, with the existing 15 min floor. This is a silence
  // allowance, never a heartbeat: a hung chunk still exhausts it or the wall
  // clock. Current engines reset the timer on every real ODE step.
  const frames = options.narChunkFrames;
  const narQuietMs = typeof frames === 'number' && Number.isFinite(frames) && frames > 0
    ? Math.max(STALE_TIMEOUT_QUIET_MS, Math.min(frames, 22500) * 400 + 120_000)
    : STALE_TIMEOUT_QUIET_MS;
  let inNar = false;
  let acePhase: string | undefined;
  const isTickingStage = (s: unknown): boolean => typeof s === 'string' && /: Step \d+/.test(s);
  // A failing poll means "I can't see the job", not "the job stopped". The
  // engine stops answering HTTP while a single long op holds its request
  // thread, and counting that blind time as no-progress is what cancelled a
  // YuE2 run that had already finished (#158). While blind, the wall-clock
  // timeout below is the only backstop — which is what it is for.
  const BLIND_GRACE_MS = 10_000;
  // A stage that WAS ticking and has gone silent is the ambiguous case, and it
  // is the one that keeps costing users renders (#96, #158). The tight window
  // is only honest while the ticks are arriving: the moment they stop, the
  // stage may have died, or it may simply have ENDED and handed over to a long
  // quiet operation whose own first report has not landed yet. #158 was the
  // second kind — the semantic stage's last step stayed on screen while an
  // 11-minute NAR chunk solved underneath it, on an Apple Silicon box where
  // that chunk is slow enough to matter.
  //
  // So the 2 min mark is where we ASK the engine, not where we kill the job.
  // If it answers "still running", the stage falls back to the quiet window
  // and the wall-clock timeout remains the backstop. A genuinely wedged engine
  // is still caught quickly, because it answers "failed" or stops answering at
  // all, and neither of those paths waits.
  const RUNNING_PROBE_MS = 30_000;
  let lastProbeAt = 0;
  let stillRunningSince = 0;
  const startedAt = Date.now();
  let lastProgressAt = Date.now();
  let lastPollOkAt = Date.now();
  let lastStage = job.stage;
  let lastProgress = job.progress;
  // A 404 from /job means the engine has no such job. One can be a race; three
  // in a row means the engine restarted under us (training stop, crash) and
  // the new one never had this id. Without this the loop polls until the
  // wall-clock timeout with the UI stuck at 0%.
  let notFoundRun = 0;
  const NOT_FOUND_LIMIT = 3;
  const crashSeqAtStart = engineCrashSeq();
  // The worker this poll talks to owns aceJobId; record it so calls made from
  // outside the job's scope (route cancel, streams) reach the same engine.
  job.workerId = currentWorker().id;
  // Heartbeat token from the ace-server poll body. adapter_progress is the
  // live delta index of an in-flight adapter precompute; during a lazy
  // inference-time DiT reload the phase is dit_inference and phase_step
  // stays 0 for the whole multi-minute precompute, so adapter_progress is
  // the only moving signal and without it the job is killed mid-load.
  let lastAceHeartbeat = '';

  while (true) {
    if (signal.aborted || job.status === 'cancelled') {
      await aceClient.cancelJob(aceJobId).catch(() => {});
      throw new Error('Cancelled');
    }

    // The engine process died under this job (#179). Whatever respawns has
    // never heard of it, so waiting out the wall clock only hides the crash.
    if (engineCrashSeq() !== crashSeqAtStart) {
      throw new Error('Generation lost: the engine crashed mid-render (see the engine log)');
    }

    // Detect progress changes (set by subscribeLines callbacks in runGeneration)
    if (job.stage !== lastStage || job.progress !== lastProgress) {
      lastProgressAt = Date.now();
      lastStage = job.stage;
      lastProgress = job.progress;
      stillRunningSince = 0;
    }

    // Stall detection: no progress update for the window this stage allows
    const stalledFor = Date.now() - lastProgressAt;
    const inVaeDecode = typeof lastStage === 'string' && lastStage.startsWith('Decoding audio (VAE)');
    const quietLimit = inNar ? narQuietMs : STALE_TIMEOUT_QUIET_MS;
    const staleLimit = inVaeDecode ? STALE_TIMEOUT_VAE_MS
                     : isTickingStage(lastStage) ? STALE_TIMEOUT_MS : quietLimit;
    const quietCompletion = acePhase !== undefined && options.quietCompletionPhases?.includes(acePhase);
    if (!quietCompletion && stalledFor > staleLimit && Date.now() - lastPollOkAt < BLIND_GRACE_MS
        && Date.now() - lastProbeAt > RUNNING_PROBE_MS) {
      lastProbeAt = Date.now();
      // Never let the watchdog destroy work the engine has already finished.
      // #158 and #96 both ended with a completed track thrown away because
      // this branch fired on a job that was already done.
      const final = await aceClient.pollJob(aceJobId).catch(() => null);
      if (final?.status === 'done') return;
      if (final?.status === 'failed') throw aceJobFailure(final);
      if (final?.status !== 'cancelled') {
        // The engine says it is still working. On a ticking stage that only
        // means the ticks stopped, so give it the quiet window before doing
        // anything irreversible — and say so once, because a user watching a
        // frozen step counter deserves to know it is being waited on rather
        // than ignored.
        if (isTickingStage(lastStage) && stalledFor < quietLimit) {
          if (!stillRunningSince) {
            stillRunningSince = Date.now();
            console.warn(
              `[Generate] ${aceJobId}: no progress for ${Math.round(stalledFor / 1000)}s at ` +
              `"${lastStage}", but the engine reports it is still running — waiting up to ` +
              `${Math.round(quietLimit / 60_000)} min before treating it as stalled.`
            );
          }
        } else {
          await aceClient.cancelJob(aceJobId).catch(() => {});
          throw new Error(
            `Generation stalled — no progress for ${Math.round(stalledFor / 1000)}s ` +
            `(last stage: "${lastStage}")`
          );
        }
      }
    }

    // Absolute wall-clock timeout
    if (Date.now() - startedAt > MAX_WALL_MS) {
      // Same rule as the stall branch: a render that finished right at the
      // limit is kept, not cancelled and thrown away (#180).
      const final = await aceClient.pollJob(aceJobId).catch(() => null);
      if (final?.status === 'done') return;
      if (final?.status === 'failed') throw aceJobFailure(final);
      await aceClient.cancelJob(aceJobId).catch(() => {});
      throw new Error(`Generation timed out (${clampedTimeout} min limit)`);
    }

    // Poll ace-server — wrap in try-catch so transient HTTP timeouts
    // (e.g. ace-server busy mid-DiT-step) don't kill the loop
    try {
      const status = await aceClient.pollJob(aceJobId);
      lastPollOkAt = Date.now();
      notFoundRun = 0;
      // Surface the engine's fine-grained phase + step counter so /status can
      // return ace_phase / ace_phase_progress. Optional on the wire (older
      // ace-server builds omit them), so guard.
      if (status.phase) {
        job.acePhase = status.phase;
        const step = status.phase_step ?? 0;
        const total = status.phase_total ?? 0;
        const phase = status.phase as string;
        acePhase = phase;
        inNar = phase === 'nar' || (phase === 'semantic' && total > 0 && step >= total);
        job.acePhaseProgress = total > 0 ? `step ${step}/${total}` : '';
        const aceHeartbeat = `${status.phase}|${step}|${total}|${status.adapter_progress ?? -1}`;
        if (aceHeartbeat !== lastAceHeartbeat) {
          lastProgressAt = Date.now();
          lastAceHeartbeat = aceHeartbeat;
          stillRunningSince = 0;
        }
      }
      if (status.status === 'done') return;
      if (status.status === 'failed') throw aceJobFailure(status);
      if (status.status === 'cancelled') throw new Error('Cancelled by ace-server');
    } catch (pollErr: any) {
      // Re-throw non-transient errors (actual generation failures)
      if (pollErr.message?.includes('Generation failed') ||
          pollErr.message?.includes('Cancelled')) {
        throw pollErr;
      }
      if (/\(404\)/.test(pollErr.message ?? '') && ++notFoundRun >= NOT_FOUND_LIMIT) {
        throw new Error('Generation lost: the engine no longer knows this job (it restarted mid-render)');
      }
      // Transient poll error (timeout, connection refused) — log and retry
      console.warn(`[Generate] Poll error for job ${aceJobId}: ${pollErr.message} (will retry)`);
    }

    await new Promise(resolve => setTimeout(resolve, POLL_INTERVAL));
  }
}
