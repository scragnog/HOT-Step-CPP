import { generateApi, withIntentTimeout } from '@/services/api';
import type { Generation, AlbumPreset } from '@/services/lireekApi';
import { readSnapshot } from '@/queries/cover-lyrics/reads';
import type { GenerationParams } from '../../types';
import type { AudioQueueItem, AudioQueueStatus } from '@/types/audioQueue';
import type { WrittenSongIntent } from '../../../../server/src/contracts/resolution';
import { yue2PickAtEnqueue, YUE2_BACKEND_ID } from '@/utils/lyrics/yue2CaptionSource';
import { useBackendStore } from '../backendStore';
import { audioQueueApi } from '@/services/audioQueueApi';
import { readAudioQueue, readGenerationStatus, readWorkflowJob } from '../../queries/shell-queue/queue';
import { workflowApi } from '../../services/workflowApi';
import { writtenSongIntentFor } from './migrationRun';
import { maybeAutoAddToPlaylist } from './playlistSink';
import { rt, _emit, _genId, queueOwner } from './runtime';
import { failedRenders, refreshServerProjection } from './serverProjection';
import { _notifySongCreated, _probeAudioDuration } from './songSync';

// ── Public API ───────────────────────────────────────────────────────────────

type LyricQueueOpts = {
  artistId: number;
  artistName: string;
  artistImageUrl?: string;
  profileId: number;
  lyricsSetId: number;
  sourceLyricsSetId?: number;
};

/** Capture a written song as an intent the server resolves itself
 *  (resolveWrittenSongIntent), for POST /api/lireek/workflow-renders: the
 *  browser settings, backend pick and caption selections it cannot read. */
export async function captureWrittenSongIntent(
  gen: Generation,
  opts: LyricQueueOpts,
  globalParams: Partial<GenerationParams>,
): Promise<WrittenSongIntent> {
  return withIntentTimeout(writtenSongIntentFor(await newLyricQueueItem(gen, opts, globalParams)));
}

async function newLyricQueueItem(
  gen: Generation,
  opts: LyricQueueOpts,
  globalParams: Partial<GenerationParams>,
): Promise<AudioQueueItem> {
  let preset: AlbumPreset | null = null;
  try {
    // Read through the album's query, not the transport: the queue is built
    // from the intent, and the preset is one of that intent's inputs.
    preset = (
      await readSnapshot<{ preset: AlbumPreset | null }>(
        'lireek',
        `/lireek/lyrics-sets/${opts.lyricsSetId}/preset`,
        {},
        0,
      )
    ).preset;
  } catch {
    /* no preset configured */
  }
  // The picker's dials ride in the pick; fetch them if the picker never has.
  if (!useBackendStore.getState().models[YUE2_BACKEND_ID]) {
    await useBackendStore.getState().fetchModels(YUE2_BACKEND_ID);
  }

  return {
    id: _genId(),
    generation: gen,
    artistId: opts.artistId,
    artistName: opts.artistName,
    artistImageUrl: opts.artistImageUrl,
    preset,
    profileId: opts.profileId,
    lyricsSetId: opts.lyricsSetId,
    sourceLyricsSetId: opts.sourceLyricsSetId,
    globalParams,
    yue2Pick: yue2PickAtEnqueue(preset),
    status: 'pending',
  };
}

export function removeFromAudioQueue(id: string): void {
  const failed = rt.state.items.find((item) => item.id === id)?.failedRender;
  if (failed) {
    failedRenders.dismiss([failed.key]);
    return;
  }
  if (queueOwner() === 'server') {
    const serverId = rt.state.items.find((item) => item.id === id)?.serverQueueId;
    if (serverId && rt.lastToken) {
      // Optimistic dismiss: the row leaves now, and the next projection puts it
      // back if the server refused.
      rt.state.items = rt.state.items.filter((i) => i.id !== id);
      _emit();
      void audioQueueApi
        .cancel(serverId)
        .catch(() => null)
        .then(() => audioQueueApi.dismiss(serverId))
        .then(() => refreshServerProjection());
    }
    return;
  }
  rt.state.items = rt.state.items.filter((i) => i.id !== id);
  if (rt.heldIds.delete(id)) rt.state.awaitingResume = rt.heldIds.size;
  _emit();
}

/** Force-dismiss an active/generating item (user clicked X).
 *  Also calls the server cancel API to stop the generation and C++ engine. */
export function forceFailQueueItem(id: string): void {
  const item = rt.state.items.find((i) => i.id === id);
  // A workflow-backed manual row (Insta-Gen): cancelling the workflow job also
  // cancels its audio intents, whichever side owns the queue.
  const workflowJobId = item?.workflowJobId;
  if (queueOwner() === 'server' && !workflowJobId) {
    const serverId = item?.serverQueueId;
    if (serverId && rt.lastToken)
      void audioQueueApi.cancel(serverId).then(() => refreshServerProjection());
    return;
  }
  if (item && (item.status === 'generating' || item.status === 'loading-adapter')) {
    if (workflowJobId) {
      if (rt.lastToken) workflowApi.cancel(workflowJobId).catch(() => {});
    } else if (item.jobId) {
      // Cancel on the server → triggers abort controller → cancels C++ engine job
      generateApi.cancel(item.jobId).catch(() => {});
    }
    item.status = 'failed';
    item.error = 'Cancelled by user';
    item.stage = undefined;
    item.progress = undefined;
    _emit();
  }
}

export function clearFinishedFromAudioQueue(): void {
  failedRenders.dismiss(
    rt.state.items.flatMap((item) => (item.failedRender ? [item.failedRender.key] : [])),
  );
  if (queueOwner() === 'server') {
    // Take rows share their render's server item; it goes once, with its owner
    // row, and the projection drops the takes with it.
    if (rt.lastToken)
      void Promise.all(
        rt.state.items
          .filter(
            (item) =>
              item.serverQueueId &&
              !item.mm3TakeOf &&
              (item.status === 'succeeded' || item.status === 'failed'),
          )
          .map((item) => audioQueueApi.dismiss(item.serverQueueId!)),
      ).then(() => refreshServerProjection());
    return;
  }
  rt.state.items = rt.state.items.filter((i) => i.status !== 'succeeded' && i.status !== 'failed');
  _emit();
}

/** Put every failed server item back in the queue, and submit again every
 *  Lyric Studio render that failed before reaching it. */
export function retryFailedInAudioQueue(): number {
  if (queueOwner() !== 'server' || !rt.lastToken) return 0;
  // A failed take row (a dropped candidate) belongs to its owner's render.
  const failed = rt.state.items.filter(
    (item) => item.status === 'failed' && item.serverQueueId && !item.mm3TakeOf,
  );
  const renders = rt.state.items.filter((item) => item.failedRender?.intent);
  void Promise.all(failed.map((item) => audioQueueApi.retry(item.serverQueueId!))).then(() =>
    refreshServerProjection(),
  );
  return failed.length + failedRenders.retry(renders);
}

// ── Manual queue API (for Cover Studio and other non-Lyric-Studio modules) ───

/** Add a pre-built item to the queue (no Lireek API calls, no preset lookup). */
export function addManualQueueItem(opts: {
  title: string;
  artistName?: string;
  caption?: string;
}): string {
  const id = _genId();
  const item: AudioQueueItem = {
    id,
    generation: {
      id: 0,
      profile_id: 0,
      provider: 'cover-studio',
      model: '',
      title: opts.title,
      caption: opts.caption || '',
      lyrics: '',
      created_at: new Date().toISOString(),
    },
    artistId: 0,
    artistName: opts.artistName || '',
    preset: null,
    profileId: 0,
    lyricsSetId: 0,
    globalParams: {},
    status: 'generating',
    stage: 'Submitting...',
  };
  rt.manualIds.add(id);
  rt.state.items.push(item);
  _emit();
  return id;
}

/** Update progress/stage of a manually-added queue item. */
export function updateManualQueueItem(
  id: string,
  update: {
    title?: string;
    jobId?: string;
    /** Workflow job behind the row; X cancels it through workflowApi. */
    workflowJob?: { id: string; token: string };
    progress?: number;
    stage?: string;
    elapsed?: number;
    status?: AudioQueueStatus;
  },
): void {
  const item = rt.state.items.find((i) => i.id === id);
  if (!item) return;
  if (update.title !== undefined) item.generation.title = update.title;
  if (update.jobId !== undefined) item.jobId = update.jobId;
  if (update.workflowJob) {
    const following = item.workflowJobId === update.workflowJob.id;
    item.workflowJobId = update.workflowJob.id;
    rt.lastToken = update.workflowJob.token;
    if (!following) _followWorkflowRender(id, update.workflowJob.id);
  }
  if (update.progress !== undefined) item.progress = update.progress;
  if (update.stage !== undefined) item.stage = update.stage;
  if (update.elapsed !== undefined) item.elapsed = update.elapsed;
  if (update.status !== undefined) item.status = update.status;
  _emit();
}

/** A studio's workflow-backed row (Cover, Auto-Gen) hears only its workflow's
 *  own status, and in a browser-owned queue nothing else polls the render that
 *  workflow queued, so the row showed "Generating…" with no stage or step.
 *  Follow the workflow's newest audio item to its engine job, as the
 *  server-owned projection does (refreshServerProjection), until the row ends. */
function _followWorkflowRender(id: string, workflowJobId: string): void {
  const ended = (status: AudioQueueStatus) => status === 'succeeded' || status === 'failed';
  const tick = async (): Promise<boolean> => {
    const item = rt.state.items.find((i) => i.id === id);
    if (!item || item.workflowJobId !== workflowJobId || ended(item.status)) return false;
    if (queueOwner() === 'server') return true; // the projection fills it in
    try {
      const { job } = await readWorkflowJob(workflowJobId);
      const intentId = job.audioIntentIds[job.audioIntentIds.length - 1];
      const intentItem = intentId
        ? (await readAudioQueue()).items.find((i) => i.id === intentId)
        : undefined;
      // Real generation time is the server's (intentQueue's follow() loop),
      // same source projectServerItem reads — never this loop's own poll
      // cadence, which can miss a fast job entirely (F19).
      if (intentItem?.elapsedSeconds != null) item.elapsed = intentItem.elapsedSeconds;
      const jobId = intentItem?.jobId;
      if (!jobId) return true;
      const status = await readGenerationStatus(jobId);
      if (ended(item.status)) return false;
      if (status.progress !== undefined)
        item.progress = Math.min(
          100,
          Math.max(0, (status.progress > 1 ? status.progress / 100 : status.progress) * 100),
        );
      if (status.stage) item.stage = status.stage;
      _emit();
    } catch {
      /* the studio's own workflow poll reports failures */
    }
    return true;
  };
  const loop = async () => {
    if (await tick()) setTimeout(loop, 1500);
  };
  void loop();
}

/** Mark a manually-added queue item as succeeded with audio results. */
export function completeManualQueueItem(
  id: string,
  result: {
    audioUrl: string;
    songId?: string;
    masteredAudioUrl?: string;
    noAdapterAudioUrl?: string;
    audioDuration?: number;
    /** The intent queue's own elapsed time for this render (finished.elapsedSeconds
     *  from ctx.audio.wait) — authoritative, unlike this loop's own poll cadence. */
    elapsedSeconds?: number | null;
  },
): void {
  const item = rt.state.items.find((i) => i.id === id);
  if (!item) return;
  item.status = 'succeeded';
  item.audioUrl = result.audioUrl;
  if (result.songId) item.songId = result.songId;
  if (result.masteredAudioUrl) item.masteredAudioUrl = result.masteredAudioUrl;
  if (result.noAdapterAudioUrl) item.noAdapterAudioUrl = result.noAdapterAudioUrl;
  if (result.audioDuration) item.audioDuration = result.audioDuration;
  if (result.elapsedSeconds != null) item.elapsed = result.elapsedSeconds;
  item.progress = 100;
  item.stage = 'Complete!';
  rt.state.completionCounter++;
  _emit();
  maybeAutoAddToPlaylist(item);

  // Notify App.tsx so Library updates in real-time
  if (result.songId) _notifySongCreated(result.songId);

  // If server didn't provide duration, probe the audio file
  if (!item.audioDuration && result.audioUrl) {
    _probeAudioDuration(id, result.audioUrl);
  }
}

/** Mark a manually-added queue item as failed. */
export function failManualQueueItem(id: string, error: string): void {
  const item = rt.state.items.find((i) => i.id === id);
  if (!item) return;
  item.status = 'failed';
  item.error = error;
  item.progress = undefined;
  item.stage = undefined;
  _emit();
}

/** Force-reset the server's generation queue and mark all local active items as failed. */
export async function resetServerQueue(): Promise<{ cancelled: number; drained: number }> {
  const result = await generateApi.resetQueue();
  // Mark all local active items as failed
  for (const item of rt.state.items) {
    if (
      item.status === 'pending' ||
      item.status === 'loading-adapter' ||
      item.status === 'generating'
    ) {
      item.status = 'failed';
      item.error = 'Queue reset';
      item.stage = undefined;
      item.progress = undefined;
    }
  }
  _emit();
  return result;
}
