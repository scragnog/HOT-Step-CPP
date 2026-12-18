/**
 * audioQueue.ts — the queue entry the UI renders.
 *
 * This lived inside `stores/audioGenQueueStore.ts`, so every consumer that only
 * needed the shape (skin API, projection, tests) pulled in the store's whole
 * module graph. The store owns transitions; the entry's type is shared data.
 */

import type { Generation, AlbumPreset } from '@/services/lireekApi';
import type { GenerationParams } from '@/types';
import type { WrittenSongIntent } from '../../../server/src/contracts/resolution';

export type AudioQueueStatus =
  'pending' | 'loading-adapter' | 'generating' | 'succeeded' | 'failed';

// The optional fields below declare `| undefined` on purpose. This is a mutable
// record the store clears field by field (`item.stage = undefined`), so
// "present and undefined" is part of its contract, not an accident — which is
// exactly what `exactOptionalPropertyTypes` asks a shape to say out loud.
export interface AudioQueueItem {
  id: string;
  generation: Generation;
  artistId: number;
  artistName: string;
  artistImageUrl?: string | undefined;
  /** Track cover art URL — populated when the song resolves with cover_url from the DB.
   *  Preferred over artistImageUrl for playback backdrop / playlist thumbnail. */
  coverUrl?: string | undefined;
  preset: AlbumPreset | null;
  profileId: number;
  /** The album this renders AS: its preset, adapters and caption source, and
   *  the album the recording is listed under. */
  lyricsSetId: number;
  /** The lyrics' own album, when it differs from `lyricsSetId` ("Render as"). */
  sourceLyricsSetId?: number | undefined;
  /** Snapshot of getGlobalParams() captured at enqueue time — same as Create page */
  globalParams: Partial<GenerationParams>;
  /** YuE2 model pick captured at enqueue (yue2PickAtEnqueue): the adapters
   *  this song renders with, whatever the picker says when it runs (#204).
   *  Absent on items queued before this existed; they take it at run time. */
  yue2Pick?: Record<string, string | number> | undefined;
  status: AudioQueueStatus;
  jobId?: string | undefined;
  /** Manual rows run by a workflow job (Insta-Gen); cancel goes there. */
  workflowJobId?: string | undefined;
  serverQueueId?: string | undefined;
  progress?: number | undefined;
  stage?: string | undefined;
  elapsed?: number | undefined;
  /** Lead job id of the server batch this item rendered in (YuE2 queue
   *  coalescing); the queue boxes items sharing one. */
  batchId?: string | undefined;
  /** 'lm' when the batch only shared an ACE LM pass and rendered one by one. */
  batchKind?: string | undefined;
  /** Items in the submit wave this item went up with (ACE coalescing hint). */
  lmWave?: number | undefined;
  error?: string | undefined;
  audioUrl?: string | undefined;
  songId?: string | undefined;
  masteredAudioUrl?: string | undefined;
  noAdapterAudioUrl?: string | undefined;
  audioDuration?: number | undefined;
  /** MiniMax-Music3 "play while rendering": the ENGINE has confirmed it will
   *  serve this job's audio live. Only true once the job reaches the engine
   *  and streaming was both requested and accepted — the Create panel shows
   *  its Listen affordance off this request flag, never off a decline. */
  mm3Streaming?: boolean | undefined;
  /** True when the engine renders windows WHILE it plans (audio in seconds).
   *  False means it fell back to the serial path and audio starts once
   *  planning finishes — still a stream, just a later one. Undefined until the
   *  engine has decided. */
  mm3Interleaved?: boolean | undefined;
  /** Resolved render length in seconds (engine-side), for the streaming card's
   *  progress and the play bar's duration. */
  mm3Duration?: number | undefined;
  /** ── Ensemble takes ──
   *  One render can produce several DIFFERENT songs from the same prompt. Each
   *  becomes its OWN queue entry so it can be watched, streamed and played
   *  independently — a single entry holding three songs is a batch, not three
   *  tracks.
   *
   *  The entries share one `jobId`. Exactly one of them (`mm3Take === 0`, the
   *  one that was enqueued) polls it; the siblings are created by the store
   *  when the engine reports the take count, and are driven from that poll.
   *  `mm3TakeOf` being set is what marks an entry as a non-polling sibling. */
  mm3Take?: number | undefined;
  /** Total takes in this render. Present on every entry of the group. */
  mm3TakeCount?: number | undefined;
  /** Set on siblings only — the id of the entry that owns the polling. */
  mm3TakeOf?: string | undefined;
  /** This take's seed, lossless (decimal string). */
  mm3TakeSeed?: string | undefined;
  /** A Lyric Studio render that failed before it reached the server queue,
   *  projected from its lyric-render job (refreshFailedRenders). Retry submits
   *  `intent` again; X and Clear Done dismiss `key`. */
  failedRender?: { key: string; intent?: WrittenSongIntent } | undefined;
}
