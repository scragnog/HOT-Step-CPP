// audioQueueProjection.ts — server queue rows projected into the local queue.
//
// The queue store keeps the state machine; this module owns the shapes a server
// snapshot projects into. Everything here is pure: no module state, no reads, no
// subscribers. That is what makes it testable without the queue's lifecycle
//, and it is why it can be moved out of a 1,800-line store
// without changing a single transition.
//
// The store still owns WHEN these run (one serialized apply, the poll that
// refines live rows) and the dismissal storage a failed render needs.

import type { AudioQueueItem, AudioQueueStatus } from '@/types/audioQueue';
import type { AudioIntentItem } from '../../../../server/src/contracts/audioQueue';
import type { WrittenSongIntent } from '../../../../server/src/contracts/resolution';
import type { WorkflowJob } from '../../../../server/src/contracts/workflow';

function serverItemTitle(server: AudioIntentItem, take: number): string {
  const view = server.meta?.view as AudioQueueItem | undefined;
  return (
    server.songTitles?.[take] ??
    view?.generation?.title ??
    String(server.request.title ?? 'Untitled')
  );
}

export function projectServerItem(
  server: AudioIntentItem,
  previous?: AudioQueueItem,
): AudioQueueItem {
  const view = server.meta?.view as AudioQueueItem | undefined;
  const base = view?.generation
    ? view
    : ({
        id: server.id,
        generation: {
          id: 0,
          profile_id: 0,
          provider: 'server',
          model: '',
          title: String(server.request.title ?? 'Untitled'),
          caption: String(server.request.caption ?? ''),
          lyrics: String(server.request.lyrics ?? ''),
          created_at: new Date(server.createdAt).toISOString(),
        },
        artistId: 0,
        artistName: '',
        preset: null,
        profileId: 0,
        lyricsSetId: 0,
        globalParams: server.request,
      } as AudioQueueItem);
  const status: AudioQueueStatus =
    server.status === 'succeeded'
      ? 'succeeded'
      : ['failed', 'cancelled', 'interrupted'].includes(server.status)
        ? 'failed'
        : ['held', 'pending'].includes(server.status)
          ? 'pending'
          : 'generating';
  const result = server.result as {
    audioUrls?: string[];
    songIds?: string[];
    masteredAudioUrls?: string[];
    noAdapterAudioUrls?: string[];
    durations?: number[];
    duration?: number;
  } | null;
  const take = base.mm3Take ?? 0;
  return {
    // A server-built view (a Lyric Studio workflow render) has no browser row id.
    ...base,
    ...previous,
    id: base.id ?? server.id,
    serverQueueId: server.id,
    status,
    generation: {
      ...(previous?.generation ?? base.generation),
      title: serverItemTitle(server, take),
    },
    jobId: server.jobId ?? undefined,
    globalParams: base.globalParams ?? server.request,
    stage:
      server.waiting ??
      (server.status === 'held'
        ? 'Waiting for resume'
        : status === 'succeeded'
          ? 'Complete!'
          : previous?.stage),
    error: server.error ?? undefined,
    progress: status === 'succeeded' ? 100 : previous?.progress,
    audioUrl: result?.audioUrls?.[take] ?? previous?.audioUrl ?? base.audioUrl,
    songId: result?.songIds?.[take] ?? previous?.songId ?? base.songId,
    masteredAudioUrl:
      result?.masteredAudioUrls?.[take] ?? previous?.masteredAudioUrl ?? base.masteredAudioUrl,
    noAdapterAudioUrl:
      result?.noAdapterAudioUrls?.[take] ?? previous?.noAdapterAudioUrl ?? base.noAdapterAudioUrl,
    audioDuration:
      result?.durations?.[take] ??
      result?.duration ??
      previous?.audioDuration ??
      base.audioDuration,
    // Server-computed (intentQueue's follow() loop) so it is right regardless
    // of whether a client ever observed the job mid-run — see F19.
    elapsed: server.elapsedSeconds ?? previous?.elapsed ?? base.elapsed,
  };
}

/** The extra rows of a multi-song render (MM3 variations, a YuE2 or ACE
 *  batch). The server queue holds one intent per render, so the siblings
 *  `_expandTakes` made live only here: rebuilt from the last snapshot's rows on
 *  every refresh, or the next refresh drops them. A finished render fans out
 *  by its song count too, so a reload keeps one row per song. */
export function projectTakeSiblings(
  item: AudioQueueItem,
  server: AudioIntentItem,
  previous: Map<string, AudioQueueItem>,
): AudioQueueItem[] {
  const result = server.result as {
    audioUrls?: string[];
    songIds?: string[];
    masteredAudioUrls?: string[];
    noAdapterAudioUrls?: string[];
    durations?: number[];
  } | null;
  const songIds = server.status === 'succeeded' ? (result?.songIds ?? []) : [];
  const count = Math.max(item.mm3TakeCount ?? 1, songIds.length);
  if (item.mm3TakeOf || count <= 1) return [];
  item.mm3Take = 0;
  item.mm3TakeCount = count;
  item.batchId ??= item.jobId ?? item.id;
  const siblings: AudioQueueItem[] = [];
  for (let t = 1; t < count; t++) {
    const id = `${item.id}:take${t}`;
    const s: AudioQueueItem = previous.get(id) ?? {
      ...item,
      id,
      mm3Take: t,
      mm3TakeSeed: undefined,
      audioUrl: undefined,
      songId: undefined,
      masteredAudioUrl: undefined,
      noAdapterAudioUrl: undefined,
      audioDuration: undefined,
      coverUrl: undefined,
    };
    Object.assign(s, {
      mm3TakeCount: count,
      mm3TakeOf: item.id,
      batchId: item.batchId,
      jobId: item.jobId,
      serverQueueId: item.serverQueueId,
      elapsed: item.elapsed,
    });
    s.generation = { ...s.generation, title: serverItemTitle(server, t) };
    if (songIds[t]) {
      Object.assign(s, {
        status: 'succeeded',
        progress: 100,
        stage: 'Complete!',
        error: undefined,
        songId: songIds[t],
        audioUrl: result?.audioUrls?.[t] ?? s.audioUrl,
        masteredAudioUrl: result?.masteredAudioUrls?.[t] ?? s.masteredAudioUrl,
        noAdapterAudioUrl: result?.noAdapterAudioUrls?.[t] ?? s.noAdapterAudioUrl,
        audioDuration: result?.durations?.[t] ?? s.audioDuration,
      });
    } else if (item.status === 'succeeded') {
      Object.assign(s, {
        status: 'failed',
        progress: 0,
        stage: 'No natural ending',
        error: 'Reached the length cap without ending; dropped by Require Natural Ending',
      });
    } else {
      // Live progress: _syncTakeSiblings refines this from the job poll below.
      Object.assign(s, {
        status: item.status,
        progress: item.progress,
        stage: item.stage,
        error: item.error,
      });
    }
    siblings.push(s);
  }
  return siblings;
}

type RenderJobItem = { type: string; intent?: WrittenSongIntent; view?: Partial<AudioQueueItem> };
type RenderJobResult = {
  results?: Array<{ index: number; status: string; error?: string; unqueued?: boolean }>;
} | null;

/** Failed rows for one render job: each item flagged `unqueued`, or every
 *  item of a job that failed or was interrupted before it queued anything. */
export function failedRenderRows(job: WorkflowJob, dismissed: Set<string>): AudioQueueItem[] {
  const items = (job.input as { items?: RenderJobItem[] }).items ?? [];
  const failures =
    job.status === 'succeeded'
      ? ((job.result as RenderJobResult)?.results ?? [])
          .filter((r) => r.status === 'error' && r.unqueued)
          .map((r) => ({ index: r.index, error: r.error ?? 'Render failed' }))
      : (job.status === 'failed' || job.status === 'interrupted') && job.audioIntentIds.length === 0
        ? items.flatMap((item, index) =>
            item.intent ? [{ index, error: job.error ?? `Render ${job.status}` }] : [],
          )
        : [];
  return failures.flatMap(({ index, error }) => {
    const key = `${job.id}:${index}`;
    const item = items[index];
    if (dismissed.has(key) || !item) return [];
    const view = item.view ?? {};
    const generationId = item.intent?.generationId ?? 0;
    return [
      {
        artistId: 0,
        artistName: '',
        preset: null,
        profileId: 0,
        lyricsSetId: item.intent?.lyricsSetId ?? 0,
        ...view,
        id: `failed-render:${key}`,
        generation: {
          id: generationId,
          profile_id: 0,
          provider: 'lyric-studio',
          model: '',
          lyrics: '',
          created_at: new Date(job.createdAt).toISOString(),
          ...view.generation,
          title: view.generation?.title || `Written song ${generationId}`,
        },
        globalParams: item.intent?.params ?? {},
        status: 'failed',
        error,
        failedRender: { key, intent: item.intent },
      } as AudioQueueItem,
    ];
  });
}
