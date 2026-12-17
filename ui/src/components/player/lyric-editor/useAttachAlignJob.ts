// useAttachAlignJob.ts — picking up a run that is already going for this track.
//
// The run outlives the editor and the toast that announced it, so a song
// switched away from and back — or a second window — has to re-attach: otherwise
// the title shows nothing while Whisper works, and a diff nobody saw is thrown
// away an hour later. Only the first mount attaches; a run started from this
// editor owns the job from its first poll and `jobRef` is non-null while it
// does.
import { useEffect, useRef, type Dispatch, type MutableRefObject, type SetStateAction } from 'react';
import { toastInfo } from '@/utils/toast';
import { getLyricsAlignJob, latestLyricsAlignJob, type LyricsAlignJob } from '@/services/api';
import { POLL_MS, delay, stageLabel, type AlignPreview } from './model/alignRun';

export interface AttachAlignJobOptions {
  audioUrl: string;
  /** The job this editor owns; attaching stands down while it is set. */
  jobRef: MutableRefObject<string | null>;
  setRunning: Dispatch<SetStateAction<boolean>>;
  setStage: Dispatch<SetStateAction<string>>;
  setError: Dispatch<SetStateAction<string | null>>;
  setPreview: Dispatch<SetStateAction<AlignPreview | null>>;
}

export function useAttachAlignJob({
  audioUrl,
  jobRef,
  setRunning,
  setStage,
  setError,
  setPreview,
}: AttachAlignJobOptions): void {
  const attached = useRef(false);

  useEffect(() => {
    if (attached.current) return;
    attached.current = true;
    let dead = false;
    void (async () => {
      const job = await latestLyricsAlignJob(audioUrl).catch(() => null);
      if (dead || !job || jobRef.current) return;
      const attachWhere = job.result?.where ?? 'the whole track';
      if (job.status === 'running') {
        jobRef.current = job.jobId;
        setRunning(true);
        setStage(stageLabel(job.stage));
        let current: LyricsAlignJob | null = job;
        while (current && current.status === 'running' && !dead) {
          await delay(POLL_MS);
          current = await getLyricsAlignJob(job.jobId).catch(() => null);
        }
        jobRef.current = null;
        if (dead) return;
        setRunning(false);
        if (current?.status === 'succeeded' && current.result?.pending) {
          setPreview({
            jobId: current.jobId,
            where: current.result.where ?? attachWhere,
            result: current.result,
          });
          toastInfo(`The run on ${attachWhere} finished. Review the diff.`);
        } else if (current?.status === 'failed') {
          setError(current.error ?? 'The alignment failed');
        }
        return;
      }
      // A finished preview is still a decision to make, and it is the reason the
      // server keeps one for an hour.
      if (job.status === 'succeeded' && job.result?.pending) {
        setPreview({ jobId: job.jobId, where: attachWhere, result: job.result });
      }
    })();
    return () => {
      dead = true;
    };
  }, [audioUrl, jobRef, setRunning, setStage, setError, setPreview]);
}

