// useAitkRun.ts — the submit, batch, resume, cancel and preparation commands
// of the joint training card.

import { useEffect, useRef, useState, type Dispatch, type SetStateAction } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useTranslation } from 'react-i18next';
import { yue2SamplerSnapshot } from '@/stores/globalParamsStore';
import { confirmAction } from '@/stores/confirmStore';
import { useTrainingStore } from '@/stores/trainingStore';
import { trainingQueries } from '@/queries/training-data/queries';
import { runQueries, trainingWritePlan } from '@/queries/training-runs/queries';
import {
  cancelJob,
  dispatchYue2Batch,
  type TrainingJobSummary,
  type Yue2AitkRunRecord,
  type Yue2JointTrainRequest,
} from '@/services/trainingApi';
import { currentWorkerRef } from '@/services/trainingOperations';
import * as preparationApi from '@/services/trainingPreparationApi';
import type { PrepareForm } from '../yue2AitkFormStorage';
import { defaultPreview } from '../yue2AitkPresets';
import {
  attachHoldout,
  captureJointOverrides,
  submitJointStart,
} from '@/components/training-studio/lib/yue2JointCommand';
import { errorMessage } from '@/utils/format/errorMessage';

export function useAitkRun({
  datasetId,
  trainingWorker,
  setError,
  form,
  setForm,
  lyricTiming,
  onLyricTimingChange,
  prepare,
  prepareJob,
  prepareMut,
  setPrepareJob,
  setJob,
  defaultDevice,
  batchDraft,
  setBatchDraft,
  startBatch,
  setPhase,
  setTrainingWorker,
  presetLoadGate,
  aitkRuns,
  job,
  jointPipelineId,
  setJointPipelineId,
  autoCaption,
  captionMissing,
  exposeStart,
}: {
  datasetId: string;
  trainingWorker: string | null;
  setError: (message: string) => void;
  form: Yue2JointTrainRequest;
  setForm: Dispatch<SetStateAction<Yue2JointTrainRequest>>;
  lyricTiming: boolean;
  onLyricTimingChange: (value: boolean) => void;
  prepare: PrepareForm;
  prepareJob: TrainingJobSummary | null;
  prepareMut: { mutateAsync: () => Promise<unknown> };
  setPrepareJob: (job: TrainingJobSummary | null) => void;
  setJob: (job: TrainingJobSummary | null) => void;
  defaultDevice: string;
  batchDraft: string[] | null;
  setBatchDraft: (draft: string[] | null) => void;
  startBatch: (input: {
    datasetIds: string[];
    lyricTiming: boolean;
    clearCache?: boolean;
    recipe: Partial<Yue2JointTrainRequest>;
  }) => Promise<unknown>;
  setPhase: (phase: 'train') => void;
  setTrainingWorker: (worker: string | null) => Promise<void>;
  presetLoadGate: { current: { pending: boolean; capture: <T>(fn: () => T) => T } };
  aitkRuns: Yue2AitkRunRecord[];
  job: TrainingJobSummary | null;
  jointPipelineId: string;
  setJointPipelineId: (id: string) => void;
  autoCaption: { provider: 'gemini' | 'moss'; model?: string } | null;
  captionMissing: () => Promise<void> | undefined;
  exposeStart?: (fn: () => Promise<Record<string, unknown>>) => void;
}) {
  const { t } = useTranslation();
  const client = useQueryClient();
  const setPickedLadderRun = useTrainingStore((s) => s.setRefineLadderRun);
  const [starting, setStarting] = useState(false);
  const [batchStarting, setBatchStarting] = useState(false);
  const [batchClearCache, setBatchClearCache] = useState(false);
  const [resumeChoice, setResumeChoice] = useState('');
  const workersQuery = useQuery({
    ...trainingQueries.workers(),
    enabled: !!batchDraft?.length && !trainingWorker,
  });
  const workers = workersQuery.data ?? [];
  const [runOn, setRunOn] = useState('');
  // A batch draft turns this card into the recipe editor for N datasets: the
  // form is the same, Start sends it to the server-side batch instead of one
  // run, and the per-dataset paths are resolved per item by the runner.
  // The batch write targets runOn, so its invalidation plans for runOn too —
  // planning the local trainingWorker left the worker's queues stale. No
  // onError: runBatch's catch sets the error line (sole notifier).
  const dispatchMut = useMutation({
    mutationFn: async ({
      worker,
      ...input
    }: { worker: string } & Parameters<typeof dispatchYue2Batch>[1]) => {
      await dispatchYue2Batch(worker, input);
      return worker;
    },
    onSuccess: (worker) => {
      void trainingWritePlan(client, worker);
    },
  });
  const runBatch = async () => {
    if (!batchDraft?.length || presetLoadGate.current.pending) return;
    setBatchStarting(true);
    setError('');
    try {
      const batchTiming = form.method === 'fixed-recipe' ? false : lyricTiming;
      const timingWeight = batchTiming
        ? typeof form.cursorWeight === 'number' && Number.isFinite(form.cursorWeight)
          ? form.cursorWeight
          : 0.08
        : 0;
      const recipe = {
        ...form,
        gpuUuid: runOn ? undefined : form.gpuUuid,
        device: runOn ? '' : defaultDevice === 'CUDA0' ? 'CUDA0' : form.device,
        autoCaption: autoCaption ?? (false as const),
        cursorWeight: timingWeight,
        dataset: '',
        output: '',
        resume: '',
        ...(form.preview
          ? {
              preview: {
                ...defaultPreview(form.saveEvery),
                ...form.preview,
                previewSampleId: undefined,
                sampler: yue2SamplerSnapshot(),
                everySteps: form.preview.parallel ? 0 : form.saveEvery,
                previewMaxFrames: Math.max(8, Math.min(360, form.preview.seconds || 300)) * 25,
              },
            }
          : {}),
      };
      if (runOn) {
        await dispatchMut.mutateAsync({
          worker: runOn,
          datasetIds: batchDraft,
          lyricTiming: batchTiming,
          clearCache: batchClearCache,
          recipe,
        });
        setBatchDraft(null);
        await setTrainingWorker(runOn);
        return;
      }
      await startBatch({
        datasetIds: batchDraft,
        lyricTiming: batchTiming,
        clearCache: batchClearCache,
        recipe,
      });
      setPhase('train');
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBatchStarting(false);
    }
  };
  const captureJointRequest = async (): Promise<Record<string, unknown>> => {
    const request = presetLoadGate.current.capture(() =>
      captureJointOverrides(form, prepare, lyricTiming, defaultDevice, resumeChoice),
    );
    // The songs shown on the card are the songs held out: the ids go with the request.
    if (request.plannerGate && !request.resume && !resumeChoice) {
      const seed = form.plannerGate?.evalSeed ?? 42;
      const pick = await client.query({
        ...runQueries.holdout(trainingWorker, datasetId, seed),
        staleTime: 0,
      });
      if (pick.error) throw new Error(pick.error);
      attachHoldout(request, pick.holdoutIds);
    }
    if (!resumeChoice && !form.resume?.trim()) await captionMissing();
    return request;
  };
  // No onError: a failed start rejects into run's catch, which sets the
  // error line (sole notifier), as before.
  const prepareStartMut = useMutation({
    mutationFn: (snapshot: Parameters<typeof preparationApi.startYue2Preparation>[0]) =>
      preparationApi.startYue2Preparation(snapshot),
    onSuccess: () => trainingWritePlan(client, trainingWorker),
  });
  const run = async (): Promise<string | null> => {
    if (presetLoadGate.current.pending) return null;
    const worker = currentWorkerRef();
    setStarting(true);
    setError('');
    try {
      const request = await captureJointRequest();
      const pipeline = await submitJointStart(
        datasetId,
        request,
        {
          getContext: preparationApi.getYue2PreparationContext,
          start: (snapshot) => prepareStartMut.mutateAsync(snapshot),
        },
        undefined,
        worker,
      );
      // A new run takes the ladder over from whatever was picked before.
      setPickedLadderRun('');
      setJointPipelineId(pipeline.id);
      return pipeline.id;
    } catch (err) {
      setError(errorMessage(err));
      return null;
    } finally {
      setStarting(false);
    }
  };
  // The preparation command captures this form before any stage starts.
  const startRef = useRef<(() => Promise<Record<string, unknown>>) | null>(null);
  useEffect(() => {
    startRef.current = captureJointRequest;
    if (exposeStart)
      exposeStart(() =>
        startRef.current
          ? startRef.current()
          : Promise.reject(new Error('Joint form is unavailable')),
      );
  });
  const prepareDataset = () => {
    if (presetLoadGate.current.pending) return;
    setError('');
    void prepareMut.mutateAsync().catch(() => null);
  };
  const pipelineCancelMut = useMutation({
    mutationFn: (pipelineId: string) => preparationApi.commandYue2Preparation(pipelineId, 'cancel'),
    onSuccess: () => {
      void trainingWritePlan(client, trainingWorker);
    },
    onError: (err) => setError(errorMessage(err)),
  });
  // Shared by Stop (train job) and the prepare Stop: silent is threaded through
  // the target because this card's stop error line is the sole notifier.
  const cancelMut = useMutation({
    mutationFn: async (v: { jobId: string; worker: string | null }) => {
      await cancelJob(v.jobId, { worker: v.worker, silent: true });
      return client.query(trainingQueries.job(v.worker, v.jobId));
    },
    onSuccess: (_measured, v) => {
      void trainingWritePlan(client, v.worker);
    },
    onError: (err) => setError(errorMessage(err)),
  });
  const stop = async () => {
    if (!job && !jointPipelineId) return;
    const confirmed = await confirmAction({
      title: t('trainingStudio.yue2.method.stopTitle', 'Stop joint training?'),
      message: t(
        'trainingStudio.yue2.method.stopMessage',
        'The trainer stops immediately. Only checkpoints already saved are kept; progress since the last checkpoint is lost.',
      ),
      confirmLabel: t('trainingStudio.yue2.method.cancel', 'Stop'),
      danger: true,
    });
    if (!confirmed) return;
    setError('');
    if (jointPipelineId) void pipelineCancelMut.mutateAsync(jointPipelineId).catch(() => null);
    else if (job)
      void cancelMut
        .mutateAsync({ jobId: job.id, worker: trainingWorker })
        .then((measured) => setJob(measured))
        .catch(() => null);
  };
  const stopPrepare = () => {
    if (!prepareJob) return;
    setError('');
    void cancelMut
      .mutateAsync({ jobId: prepareJob.id, worker: trainingWorker })
      .then((measured) => setPrepareJob(measured))
      .catch(() => null);
  };
  const selectResume = (value: string) => {
    setResumeChoice(value);
    if (!value) {
      setForm((previous) => ({ ...previous, resume: '', dataset: '' }));
      return;
    }
    const [jobId, stepText] = value.split('|');
    const source = aitkRuns.find((item) => item.jobId === jobId);
    const step = Number(stepText);
    if (!source) return;
    const saved = source.options as Partial<Yue2JointTrainRequest> & {
      alignment?: { enabled?: boolean; cursorWeight?: number };
    };
    setForm((previous) => ({
      ...previous,
      ...saved,
      trainingMethod: 'aitk',
      checkpoint: '',
      output: '',
      resume: '',
      steps: Math.max(previous.steps, step + 400),
      saveEvery: saved.saveEvery ?? previous.saveEvery,
      saveEveryIsDefault: saved.saveEvery === undefined ? previous.saveEveryIsDefault : false,
      dataset: typeof saved.dataset === 'string' ? saved.dataset : '',
      lyricTiming: saved.alignment?.enabled ?? previous.lyricTiming,
      cursorWeight: saved.alignment?.cursorWeight ?? previous.cursorWeight,
    }));
    if (saved.alignment) onLyricTimingChange(saved.alignment.enabled === true);
  };
  // Switching dataset (or worker) clears the resume choice.
  const scope = `${datasetId}|${trainingWorker ?? ''}`;
  const [scopeSeen, setScopeSeen] = useState<string | null>(null);
  if (scopeSeen !== scope) {
    setScopeSeen(scope);
    setResumeChoice('');
  }
  return {
    starting,
    batchStarting,
    batchClearCache,
    setBatchClearCache,
    runOn,
    setRunOn,
    workers,
    runBatch,
    resumeChoice,
    selectResume,
    prepareDataset,
    cancelPending: cancelMut.isPending,
    pipelineCancelPending: pipelineCancelMut.isPending,
    run,
    stop,
    stopPrepare,
  };
}
