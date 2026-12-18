import { logDebug } from '@/utils/log';
import type { GenerationJob } from '../../types';
import type { AudioQueueItem } from '@/types/audioQueue';
import { rt, _emit } from './runtime';

// ── MM3 live audio ───────────────────────────────────────────────────────────

/** Copy the MiniMax-Music3 streaming flags off a status poll onto the item.
 *  Every loop that polls a job for a row needs this, or the Create page shows
 *  no player while the engine streams; hence a function, not two statements. */
export function _captureMm3Stream(item: AudioQueueItem, status: GenerationJob): void {
  if (status.mm3_streaming === true && !item.mm3Streaming) item.mm3Streaming = true;
  if (status.mm3_interleaved !== null && status.mm3_interleaved !== undefined) {
    item.mm3Interleaved = status.mm3_interleaved;
  }
  if (status.mm3_duration) item.mm3Duration = status.mm3_duration;
  _expandTakes(item, status);
}

/** Split an ensemble render into one queue entry PER TAKE.
 *
 *  Runs the first time the engine reports a take count above one, which is as
 *  soon as it has the job — long before any audio. That timing is the whole
 *  point: the entries have to exist while the takes are still rendering, so
 *  each can be watched and listened to as it grows. Creating them at the end
 *  would just be a batch that reveals itself once there is nothing left to
 *  watch.
 *
 *  Only the ORIGINAL entry polls the job. The siblings carry `mm3TakeOf` and
 *  are driven from that one poll (_syncTakeSiblings), because K entries polling
 *  one job id would be K times the requests for one answer.
 *
 *  Idempotent: a poll tick runs several times a second and must not keep
 *  adding entries. */
function _expandTakes(item: AudioQueueItem, status: GenerationJob): void {
  const takes = Number(status.mm3_takes ?? 1);
  if (takes <= 1 || item.mm3TakeOf || item.mm3TakeCount) return;

  const seeds = status.mm3_take_seeds ?? [];
  item.mm3Take = 0;
  item.mm3TakeCount = takes;
  item.mm3TakeSeed = seeds[0];
  // One render, so one box in the queue, like a coalesced YuE2 batch.
  item.batchId ??= item.jobId;

  const at = rt.state.items.findIndex((i) => i.id === item.id);
  if (at < 0) return;
  if (rt.state.items.some((i) => i.mm3TakeOf === item.id)) return;
  const siblings: AudioQueueItem[] = [];
  for (let t = 1; t < takes; t++) {
    siblings.push({
      ...item,
      // A distinct id, because everything downstream keys on it — but the SAME
      // jobId, because there is one render behind all of them.
      id: `${item.id}:take${t}`,
      mm3Take: t,
      mm3TakeCount: takes,
      mm3TakeOf: item.id,
      mm3TakeSeed: seeds[t],
      // Nothing of take 0's output belongs to a sibling.
      audioUrl: undefined,
      songId: undefined,
      masteredAudioUrl: undefined,
      noAdapterAudioUrl: undefined,
      audioDuration: undefined,
    });
  }
  rt.state.items.splice(at + 1, 0, ...siblings);
  logDebug(
    'audioGenQueueStore',
    `[MM3 Takes] ${item.jobId}: ${takes} takes -> ${takes} queue entries`,
  );
}

/** Mirror the polling entry's live state onto its take siblings. They share one
 *  render, so progress, stage and streaming flags are common to all of them;
 *  only the finished OUTPUT differs, and that is assigned per take on success. */
export function _syncTakeSiblings(item: AudioQueueItem, status?: GenerationJob): void {
  if (!item.mm3TakeCount || item.mm3TakeCount <= 1) return;
  // Natural-ending candidates: the server's take count SHRINKS once the planner
  // has dropped the capped candidates. Any sibling past the surviving count is
  // a plan that never reached an ending and will never get audio; say so on
  // its card instead of leaving it spinning until the render finishes.
  const survived = status ? Number(status.mm3_takes ?? item.mm3TakeCount) : item.mm3TakeCount;
  for (const s of rt.state.items) {
    if (s.mm3TakeOf !== item.id) continue;
    if ((s.mm3Take ?? 0) >= survived) {
      if (s.status !== 'failed') {
        s.status = 'failed';
        s.progress = 0;
        s.stage = 'No natural ending';
        s.error = 'Reached the length cap without ending; dropped by Require Natural Ending';
      }
      continue;
    }
    s.status = item.status;
    s.progress = item.progress;
    s.stage = item.stage;
    s.elapsed = item.elapsed;
    s.error = item.error;
    s.jobId = item.jobId;
    s.mm3Streaming = item.mm3Streaming;
    s.mm3Interleaved = item.mm3Interleaved;
    s.mm3Duration = item.mm3Duration;
  }
}

