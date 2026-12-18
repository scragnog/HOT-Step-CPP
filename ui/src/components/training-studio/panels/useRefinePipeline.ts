// useRefinePipeline.ts — everything the Refine panel does to the server: which
// run is selected, the rung that starts a refinement, deleting a run, "Use this
// rung" (including the decoder follow-up it may start) and the two completion
// flags.
//
// The listening-ladder form values come in as one object, so this hook builds
// the request and never owns a field. The panel keeps the JSX and the notices;
// this keeps the cache reads, the poll and the five mutations.
import { yue2SamplerSnapshot } from '@/stores/globalParamsStore';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { pollWhile } from '@/queries/contract';
import { YUE2_JOINT_LADDER_PREVIEW } from '../../../../../server/src/contracts/trainingRecipes';
import { trainingQueries } from '@/queries/training-data/queries';
import { useTrainingDatasets } from '@/queries/training-data/hooks';
import { useJobSelection, useRunJob } from '@/queries/training-runs/hooks';
import { runQueries, trainingWritePlan } from '@/queries/training-runs/queries';
import {
  cancelJob,
  startYue2JointTrain,
  type Yue2JointTrainRequest,
} from '@/services/trainingApi';
import { decideReviewUse, pickFromLadder, type ReviewPick } from '@/services/trainingReviewApi';
import { useTrainingStore } from '@/stores/trainingStore';
import type { Yue2LadderReviewHandle } from '@/components/training-studio/runs/Yue2LadderReview';
import { errorMessage } from '@/utils/format/errorMessage';
import { byNumber } from '@/utils/sort';
import { lastResumable, runLabel } from './refine/runLabel';
import { useRefineRunAdmin } from './useRefineRunAdmin';

/** The form fields the request is built from — `useRefineForm`'s shape. */
export interface RefinePipelineForm {
  source: string;
  setSource: (id: string) => void;
  ceiling: number;
  rung: number;
  seconds: number;
  takes: number;
  autoPreview: boolean;
  parallel: boolean;
  draft: boolean;
  lrScale: number;
  narLrScale: number;
  narFurther: boolean;
  narTarget: number | '';
  narBudget: number;
  narKeepDelta: number;
  narKnee: boolean;
}

export function useRefinePipeline(form: RefinePipelineForm) {
  const { t } = useTranslation();
  const datasetId = useTrainingStore((s) => s.selectedDatasetId);
  const { data: datasets = [] } = useTrainingDatasets();
  const datasetName = datasets.find((d) => d.id === datasetId)?.name;
  const client = useQueryClient();
  const runsQuery = useQuery({ ...runQueries.jointRuns(datasetId ?? ''), enabled: !!datasetId });
  const runs = useMemo(() => runsQuery.data?.runs ?? [], [runsQuery.data]);
  const {
    source,
    setSource,
    ceiling,
    rung,
    seconds,
    takes,
    autoPreview,
    parallel,
    draft,
    lrScale,
    narLrScale,
    narFurther,
    narTarget,
    narBudget,
    narKeepDelta,
    narKnee,
  } = form;
  const draftOpts = draft ? { odeSteps: 12, narCacheRatio: 0 } : {};
  // Persisted in the store (not local state) so the running decoder follow-up
  // keeps being tracked, and the running ladder keeps being shown, across a
  // navigation away from this tab and back.
  const narJob = useTrainingStore((s) => s.refineNarJob);
  const setNarJob = useTrainingStore((s) => s.setRefineNarJob);
  const trainingWorker = useTrainingStore((s) => s.trainingWorker);
  const [job, setJob] = useJobSelection(narJob ? null : trainingWorker, datasetId);
  // The review page hands over a ladder by calling setRefineLadderRun; this IS
  // the tab's selection, so it survives navigating away and back.
  const ladderRun = useTrainingStore((s) => s.refineLadderRun) ?? '';
  const setLadderRun = useTrainingStore((s) => s.setRefineLadderRun);
  const previewsQuery = useQuery({
    ...runQueries.previews(datasetId ?? '', ladderRun),
    enabled: !!datasetId && !!ladderRun,
    refetchInterval: pollWhile(() => job?.status === 'queued' || job?.status === 'running', 5000),
  });
  const previews = previewsQuery.data?.previews ?? [];
  const [commandError, setError] = useState('');
  const error = commandError || runsQuery.error?.message || previewsQuery.error?.message || '';

  // The last live run this panel auto-switched the ladder to — so a server-
  // started follow-up (planner refinement after a primary run, or a decoder
  // follow-up) steals the selection once, even while some other run is
  // currently picked, without fighting the user's own picks afterwards.
  const lastAutoSelectedLive = useRef('');
  useEffect(() => {
    const r = runsQuery.data;
    if (!r) return;
    if (r.activeJob?.kind === 'yue2-joint-train') setJob(r.activeJob);
    const live = r.runs.find((x) => x.live);
    if (live && live.jobId !== lastAutoSelectedLive.current) {
      lastAutoSelectedLive.current = live.jobId;
      setLadderRun(live.jobId);
    } else if (!ladderRun || !r.runs.some((x) => x.jobId === ladderRun)) {
      // Keep the ladder selection live: default it to the running ladder,
      // or else the newest one with KL checkpoints, whenever it's empty or
      // names a run that's gone (deleted, or never set on this dataset
      // before).
      const newestKl = [...r.runs]
        .filter((x) => x.checkpoints.some((c) => c.kl !== undefined))
        .sort(byNumber((x) => x.createdAt, 'desc'))[0];
      const next = live?.jobId ?? newestKl?.jobId;
      if (next) setLadderRun(next);
      if (live && next === live.jobId) lastAutoSelectedLive.current = live.jobId;
    }
  }, [runsQuery.data, datasetId, trainingWorker, ladderRun, setJob, setLadderRun]);
  const observedNar = useRunJob(null, narJob?.jobId);
  useEffect(() => {
    if (observedNar.data) setJob(observedNar.data);
  }, [observedNar.data, setJob]);

  const finished = useMemo(
    () =>
      runs.filter((r) => !r.live && !r.resumeError && r.checkpoints.some((c) => !!c.optimizerPath)),
    [runs],
  );
  const lastOf = lastResumable;
  const ladder = useMemo(() => {
    const r = runs.find((x) => x.jobId === ladderRun);
    return r
      ? [...r.checkpoints].filter((c) => c.arPath && c.narPath).sort(byNumber((x) => x.step))
      : [];
  }, [runs, ladderRun]);
  const active = !!job && (job.status === 'running' || job.status === 'queued');

  const startMut = useMutation({
    mutationFn: async () => {
      const run = finished.find((r) => r.jobId === source);
      const last = run ? lastOf(run) : undefined;
      if (!datasetId || !run || !last) throw new Error('Pick a finished run to refine first.');
      const opts = run.options as Record<string, unknown>;
      const request = {
        trainingMethod: 'aitk',
        refinePlanner: true,
        resumeRunId: run.jobId,
        resumeStep: last.step,
        steps: last.step + 1000,
        stopMode: 'kl',
        targetKl: ceiling,
        klCheckpointEvery: rung,
        refineLrScale: lrScale,
        stopEngine: false,
        spikeFactor: 5,
        spikeStop: 3,
        spikeStopWindow: 20,
        lyricTiming: (opts.alignment as { enabled?: boolean } | undefined)?.enabled === true,
        autoPrepare: false,
        checkpoint: '',
        output: '',
        // Rung previews: the engine pauses after each rung checkpoint and the
        // server renders `takes` previews there before resuming.
        preview: {
          enabled: autoPreview,
          everySteps: 0,
          arScale:
            (opts.preview as Yue2JointTrainRequest['preview'])?.arScale ??
            YUE2_JOINT_LADDER_PREVIEW.arScale,
          takes,
          seconds,
          seed: 424242,
          previewMaxFrames: seconds * 25,
          baseline: false,
          control: false,
          parallel,
          sharedSheet: true,
          sampler: yue2SamplerSnapshot(),
          ...draftOpts,
        },
      } as unknown as Yue2JointTrainRequest;
      const result = await startYue2JointTrain(datasetId, request, { worker: trainingWorker });
      return {
        jobId: result.jobId,
        job: await client.query(trainingQueries.job(trainingWorker, result.jobId)),
      };
    },
    onSuccess: (r) => {
      setJob(r.job);
      setLadderRun(r.jobId);
      void trainingWritePlan(client, trainingWorker);
    },
    onError: (err) => setError(errorMessage(err)),
  });
  const busy = startMut.isPending;
  const start = () => {
    const run = finished.find((r) => r.jobId === source);
    if (!datasetId || !run || !lastOf(run)) return;
    setError('');
    startMut.mutate();
  };
  const { remove, deletingJobId, toggleReviewed, reviewedPending } = useRefineRunAdmin({
    datasetId,
    runs,
    source,
    setSource,
    ladderRun,
    setLadderRun,
    setError,
  });
  // "Use this rung": with Further training for NAR on, the decoder trains on
  // from the rung first and the ladder finishes when it stops; otherwise the
  // ladder component links the rung and opens its cleanup modal itself.
  const ladderRef = useRef<Yue2LadderReviewHandle>(null);
  const [cleanupNote, setCleanupNote] = useState('');
  const decideMut = useMutation({
    mutationFn: (v: {
      pick: ReviewPick;
      narFurther: boolean;
      nar: {
        budget: number;
        lrScale: number;
        keepDelta: number;
        target: number | null;
        knee: boolean;
      };
    }) => decideReviewUse(v.pick, v.narFurther, v.nar),
    onSuccess: () => {
      void trainingWritePlan(client, null);
    },
    onError: (err) => setError(errorMessage(err)),
  });
  const onUse = async (_dir: string, step: number): Promise<boolean> => {
    if (!datasetId || !ladderRun) return true;
    setError('');
    setCleanupNote('');
    let pick: ReviewPick;
    try {
      const ladderDoc = await client.query({
        ...runQueries.ladder(datasetId, ladderRun),
        staleTime: 0,
      });
      pick = pickFromLadder(ladderDoc, step);
      if (pick.checkpointDir !== _dir)
        throw new Error('The selected checkpoint changed. Reload the ladder.');
    } catch (err) {
      setError(errorMessage(err));
      return true;
    }
    const decision = await decideMut
      .mutateAsync({
        pick,
        narFurther,
        nar: {
          budget: narBudget,
          lrScale: narLrScale,
          keepDelta: narKeepDelta,
          target: narTarget === '' ? null : narTarget,
          knee: narKnee,
        },
      })
      .catch(() => null);
    if (!decision) return true;
    if (decision.outcome === 'skip') return false;
    if (decision.outcome === 'reject') {
      // Remote-origin NAR further training isn't supported yet (Reviewer/
      // Lead, round 3 #4) — reject outright rather than silently finishing/
      // linking/deleting instead, which would produce a different result
      // than what the user asked for with no clear sign anything was
      // skipped. Returning true tells the caller nothing further should run.
      setError(
        t(
          'trainingStudio.refine.narRemoteUnsupported',
          'NAR further training on a ladder trained on {{worker}} is not supported yet. Turn off Further training for NAR to finish this rung directly, or pick a different rung.',
          { worker: decision.worker },
        ),
      );
      return true;
    }
    // Node admitted the captured decoder continuation after rechecking the rung.
    if (!decision.jobId) {
      setError('The review server did not start decoder training.');
      return true;
    }
    setNarJob({ jobId: decision.jobId, step });
    setJob(await client.query(trainingQueries.job(null, decision.jobId)));
    setCleanupNote(
      t(
        'trainingStudio.refine.narStarted',
        'Decoder training on from step {{step}}; the adapter is linked when it stops.',
        { step },
      ),
    );
    return true;
  };
  // When the decoder follow-up ends, its last checkpoint is the adapter. A
  // Stop pressed during it means "no further": the same finish, on the last
  // complete checkpoint on disk.
  useEffect(() => {
    if (
      !narJob ||
      !job ||
      job.id !== narJob.jobId ||
      (job.status !== 'done' && job.status !== 'cancelled') ||
      !datasetId
    )
      return;
    const pending = narJob;
    setNarJob(null);
    void (async () => {
      try {
        const r = await client.query({ ...runQueries.jointRuns(datasetId), staleTime: 0 });
        const run = r.runs.find((x) => x.jobId === pending.jobId);
        const last = run?.checkpoints
          .filter((c) => c.arPath && c.narPath)
          .sort(byNumber((x) => x.step, 'desc'))[0];
        if (!run || !last) {
          setError(
            t(
              'trainingStudio.refine.narNoCheckpoint',
              'The decoder run left no complete checkpoint.',
            ),
          );
          return;
        }
        setLadderRun(run.jobId);
        await ladderRef.current?.finishPick(run.jobId, last.dir, last.step);
      } catch (err) {
        setError(errorMessage(err));
      }
    })();
  }, [client, datasetId, job, job?.id, job?.status, narJob, setJob, setLadderRun, setNarJob, t]);

  // Not silent and no onError: a failed Stop is the global toast's to report.
  const stopMut = useMutation({
    mutationFn: async (v: { jobId: string; worker: string | null }) => {
      await cancelJob(v.jobId, { worker: v.worker });
      return client.query(trainingQueries.job(v.worker, v.jobId));
    },
    onSuccess: (measured, vars) => {
      setJob(measured);
      void trainingWritePlan(client, vars.worker);
    },
  });
  const stop = () => {
    if (job) void stopMut.mutateAsync({ jobId: job.id, worker: trainingWorker }).catch(() => null);
  };

  const ladderRunRec = runs.find((r) => r.jobId === ladderRun);
  return {
    datasetId,
    datasetName,
    trainingWorker,
    runs,
    finished,
    ladder,
    ladderRun,
    setLadderRun,
    ladderRunRec,
    runLabel,
    previews,
    job,
    active,
    busy,
    error,
    setError,
    cleanupNote,
    start,
    stop,
    remove,
    deletingJobId,
    toggleReviewed,
    reviewedPending,
    onUse,
    ladderRef,
  };
}
