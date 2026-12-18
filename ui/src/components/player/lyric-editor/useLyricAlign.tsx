import { toast } from 'react-toastify';
import { toastError, toastInfo, toastSuccess } from '@/utils/toast';
import { plural } from '@/utils/format/plural';
// useLyricAlign.tsx — starting an alignment, following it, and asking for the
// diff to be accepted.
//
// Every run is a preview. Alignment is minutes of separation, Whisper windows
// and a CTC forward, and what it produces is a set of placements that overwrite
// whatever was there, so the server writes nothing until the user has seen what
// would change. This hook owns the polling, the preview, the two answers
// (apply, discard), and the toasts that carry them.
//
// A 409 on apply means the file moved on while the diff was on screen. The
// confirmation is in the toast, and taking it re-sends the same apply with
// `force`, so nothing is overwritten by accident and nothing is lost by a stale
// preview.
//
// What the run is *called* is `model/alignRun.ts` (stage names, range wording,
// counts) and what its toasts look like is `parts/AlignToasts.tsx`: this file is
// the state machine between the two.

import { useCallback, useEffect, useRef, useState } from 'react';
import { useLatest } from '@/hooks/useLatest';
import {
  applyLyricsAlign,
  cancelLyricsAlign,
  getLyricsAlignJob,
  startLyricsAlign,
  type LyricsAlignJob,
} from '@/services/api';
import type { RealignSettings } from '@/storage/lyricEditorSettings';
import { errorMessage } from '@/utils/format/errorMessage';
import {
  POLL_MS,
  counted,
  delay,
  errorStatus,
  stageLabel,
  whereLabel,
  type AlignMode,
  type AlignPreview,
  type AlignRunRange,
} from './model/alignRun';
import { AMBER_ACTION, ActionToast, AlignProgressToast, PINK_ACTION } from './parts/AlignToasts';
import { useAttachAlignJob } from './useAttachAlignJob';

export type { AlignPreview, AlignRunRange } from './model/alignRun';

export interface LyricAlignOptions {
  audioUrl: string;
  /** Called once a preview has been applied and the sidecars rewritten. */
  onDone: () => Promise<void> | void;
}

export function useLyricAlign({ audioUrl, onDone }: LyricAlignOptions) {
  const [running, setRunning] = useState(false);
  const [stage, setStage] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [preview, setPreview] = useState<AlignPreview | null>(null);
  const [applying, setApplying] = useState(false);
  const alive = useRef(true);
  const jobRef = useRef<string | null>(null);
  // The toast is built inside `run`, before `run` and `cancel` exist; the refs
  // are what let its buttons reach them without the callbacks naming themselves.
  const runRef = useRef<
    ((range: AlignRunRange | null, opts?: { force?: boolean; refineUniqueLines?: boolean }) => Promise<void>) | null
  >(null);
  const cancelRef = useRef<(() => Promise<void>) | null>(null);
  const applyRef = useRef<((opts?: { force?: boolean }) => Promise<void>) | null>(null);
  const previewRef = useLatest<AlignPreview | null>(preview);
  const applyingRef = useLatest(applying);

  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);

  // A run already going for this track — from this editor before a remount, or
  // from another window — is picked up rather than lost; see the hook for why.
  useAttachAlignJob({ audioUrl, jobRef, setRunning, setStage, setError, setPreview });

  const execute = useCallback(
    async (
      mode: AlignMode,
      range: AlignRunRange | null,
      opts: { force?: boolean; refineUniqueLines?: boolean } = {},
      polish?: RealignSettings,
    ) => {
      if (jobRef.current) return;
      setRunning(true);
      setError(null);
      setPreview(null);
      setStage('starting');

      const where = whereLabel(range);
      const headline = mode === 'polish' ? `Repairing timings on ${where}` : `Aligning ${where}`;
      // The loading toast carries Cancel at every stage, because the run can be
      // minutes long and the editor must not be a trap while it works.
      const progressToast = (label: string) => (
        <AlignProgressToast
          headline={headline}
          label={label}
          onCancel={() => {
            void cancelRef.current?.();
          }}
        />
      );
      // Dismissible even while it runs: the run continues in the background, and
      // a toast nobody can close is the one thing that makes a long job a trap.
      const toastId = toast.loading(progressToast('starting'), {
        closeButton: true,
        autoClose: false,
      });

      try {
        let job: LyricsAlignJob | null = await startLyricsAlign(audioUrl, {
          mode,
          // A polish run repairs the whole sidecar; the other two take a range.
          ...(mode === 'polish' ? {} : (range ?? {})),
          // Every run is a preview: the diff is reviewed before anything is
          // written. Separation is not requested either — a cached stem is used
          // when one exists, and the mix is aligned otherwise.
          dryRun: true,
          force: opts.force === true,
          ...(mode === 'full' && opts.refineUniqueLines === true
            ? { refineUniqueLines: true }
            : {}),
          // Only a repair run has passes; the others produce timings rather than
          // judging them, and sending the object would just be ignored.
          ...(mode === 'polish' && polish ? { polish } : {}),
        });
        jobRef.current = job.jobId;

        while (job && job.status === 'running' && alive.current) {
          const label = stageLabel(job.stage);
          setStage(label);
          toast.update(toastId, { render: progressToast(label) });
          await delay(POLL_MS);
          if (!alive.current) return;
          job = await getLyricsAlignJob(job.jobId).catch(() => null);
        }
        if (!alive.current) return;
        if (!job) throw new Error('The alignment job is no longer on the server');

        if (job.status === 'succeeded') {
          const result = job.result;
          if (result?.pending) {
            // The job's own wording wins: a run that was started in another window
            // knows its range even when this one does not.
            setPreview({ jobId: job.jobId, where: result.where ?? where, result });
            const ready = mode === 'polish' ? 'Timing repairs ready' : 'Alignment ready';
            toast.update(toastId, {
              render:
                `${ready} on ${where}: ${counted(result.lineCount, result.wordCount)}, ` +
                `${result.wordsMoved} ${plural(result.wordsMoved, 'word')} would move. Review the diff.`,
              type: 'info',
              isLoading: false,
              autoClose: 6000,
            });
          } else {
            // A run that wrote immediately is older than this editor expects;
            // adopt it rather than pretending there is something to review.
            await onDone();
            toast.update(toastId, {
              render: result
                ? `Lyrics aligned on ${where}: ${counted(result.lineCount, result.wordCount)} (${result.method})`
                : `Lyrics aligned on ${where}`,
              type: 'success',
              isLoading: false,
              autoClose: 6000,
            });
          }
          setStage('done');
        } else if (job.status === 'cancelled') {
          toast.update(toastId, {
            render: `${mode === 'polish' ? 'Repair' : 'Alignment'} cancelled on ${where}`,
            type: 'info',
            isLoading: false,
            autoClose: 4000,
          });
          setStage('');
        } else {
          throw new Error(job.error || 'The alignment failed');
        }
      } catch (err) {
        if (errorStatus(err) === 409) {
          toast.update(toastId, {
            render: (
              <ActionToast
                message={errorMessage(err) || 'These timings were placed by hand.'}
                actionLabel="Overwrite"
                actionClass={AMBER_ACTION}
                onAction={() => {
                  toast.dismiss(toastId);
                  void runRef.current?.(range, { ...opts, force: true });
                }}
              />
            ),
            type: 'warning',
            isLoading: false,
            autoClose: 12000,
          });
        } else {
          const message = errorMessage(err) || 'The alignment failed';
          // A repair run with no saved timings has nothing to repair. Saying so
          // in red leaves the person stuck; offer the run that does place them.
          if (mode === 'polish' && /no timings to repair/i.test(message)) {
            setStage('');
            toast.update(toastId, {
              render: (
                <ActionToast
                  message="This track has no saved word timings yet, so there is nothing to repair."
                  actionLabel="Align track"
                  actionClass={PINK_ACTION}
                  onAction={() => {
                    toast.dismiss(toastId);
                    void runRef.current?.(null);
                  }}
                />
              ),
              type: 'info',
              isLoading: false,
              autoClose: 12000,
            });
            return;
          }
          setError(message);
          setStage('');
          toast.update(toastId, {
            render: `Alignment failed: ${message}`,
            type: 'error',
            isLoading: false,
            autoClose: 12000,
          });
        }
      } finally {
        jobRef.current = null;
        if (alive.current) setRunning(false);
      }
    },
    [audioUrl, onDone],
  );

  /** Align the selection, or the whole track. Always a preview. */
  const run = useCallback(
    (range: AlignRunRange | null, opts: { force?: boolean; refineUniqueLines?: boolean } = {}) =>
      execute(range ? 'range' : 'full', range, opts),
    [execute],
  );

  /**
   * Re-run only the statistics pass over the current timings. No Whisper, no
   * aligner, no model: this is the loop for tuning the cut-back and snap rules,
   * and it previews like every other run.
   */
  const runPolish = useCallback(
    (polish?: RealignSettings) => execute('polish', null, {}, polish),
    [execute],
  );

  useEffect(() => {
    runRef.current = run;
  }, [run]);

  /** Ask the server to stop. Polling then reports the cancelled state. */
  const cancel = useCallback(async () => {
    const jobId = jobRef.current;
    if (!jobId) return;
    await cancelLyricsAlign(jobId).catch(() => null);
  }, []);

  useEffect(() => {
    cancelRef.current = cancel;
  }, [cancel]);

  /** Write the previewed diff. The only path from a run to the sidecar. */
  const apply = useCallback(
    async (opts: { force?: boolean } = {}) => {
      const pending = previewRef.current;
      if (!pending || applyingRef.current) return;
      applyingRef.current = true;
      setApplying(true);
      try {
        await applyLyricsAlign(pending.jobId, { force: opts.force === true });
        await onDone();
        // Not cleared: the strip stays as the receipt, and each row jumps to its
        // word at the time just written. Discard is what closes it.
        setPreview((prev) => (prev ? { ...prev, applied: true } : prev));
        toastSuccess(`Timings applied on ${pending.where}`);
      } catch (err) {
        if (errorStatus(err) === 409) {
          toastError(
            <ActionToast
              message={errorMessage(err) || 'The timings changed while you were reviewing.'}
              actionLabel="Apply anyway"
              actionClass={AMBER_ACTION}
              onAction={() => {
                void applyRef.current?.({ force: true });
              }}
            />,
            { autoClose: 12000 },
          );
        } else {
          toastError(errorMessage(err) || 'Could not apply the alignment');
        }
      } finally {
        applyingRef.current = false;
        if (alive.current) setApplying(false);
      }
    },
    [onDone, applyingRef, previewRef],
  );

  useEffect(() => {
    applyRef.current = apply;
  }, [apply]);

  /** Throw the preview away. Nothing was written, so there is nothing to undo. */
  const discard = useCallback(() => {
    if (!previewRef.current) return;
    setPreview(null);
    toastInfo('Alignment preview discarded');
  }, [previewRef]);

  /**
   * The diff was written by a mix, not by the server's accept.
   *
   * The strip stays as the receipt; without this it would keep asking which
   * rows to take after the choice has already been saved.
   */
  const markApplied = useCallback(() => {
    setPreview((prev) => (prev ? { ...prev, applied: true } : prev));
  }, []);

  return {
    data: { running, stage, error, preview, applying },
    run,
    runPolish,
    cancel,
    apply,
    discard,
    markApplied,
  };
}
