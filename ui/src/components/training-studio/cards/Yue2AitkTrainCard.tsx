import React, { useEffect, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { calibrateYue2Length } from '../../../../../server/src/contracts/trainingRecipes';
import { runQueries } from '@/queries/training-runs/queries';
import { useTrainingDatasets } from '@/queries/training-data/hooks';
import { useTrainingStore } from '@/stores/trainingStore';
import { PreviewField } from '@/components/training-studio/panels/TrainingPreviewPanel';
import type { Yue2JointTrainRequest } from '@/services/trainingApi';
import { FIXED_RECIPE_SCHEDULE } from './yue2AitkModel';
import { usesDefaultInterval } from './yue2AitkPresets';
import { useAitkForm } from './aitk/useAitkForm';
import { useAitkCaption } from './aitk/useAitkCaption';
import { useAitkPresets } from './aitk/useAitkPresets';
import { useAitkPrepare } from './aitk/useAitkPrepare';
import { useAitkJobs } from './aitk/useAitkJobs';
import { useAitkRun } from './aitk/useAitkRun';
import { useAitkLadder } from './aitk/useAitkLadder';
import { AitkCardBody, type AitkCardView } from './aitk/AitkCardBody';

export const Yue2AitkTrainCard: React.FC<{
  datasetId: string;
  legacyManifest?: string;
  cursorReady?: boolean;
  lyricTiming: boolean;
  onLyricTimingChange: (value: boolean) => void;
  onTimingLockedChange?: (locked: boolean) => void;
  exposeStart?: (fn: () => Promise<Record<string, unknown>>) => void;
}> = ({
  datasetId,
  legacyManifest,
  cursorReady = false,
  lyricTiming,
  onLyricTimingChange,
  onTimingLockedChange,
  exposeStart,
}) => {
  const trainingWorker = useTrainingStore((s) => s.trainingWorker);
  const yue2RunAllActive = useTrainingStore((s) => s.yue2RunAllActive);
  const batchDraft = useTrainingStore((s) => s.yue2BatchDraft);
  const setBatchDraft = useTrainingStore((s) => s.setYue2BatchDraft);
  const startBatch = useTrainingStore((s) => s.startYue2Batch);
  const setPhase = useTrainingStore((s) => s.setPhase);
  const setTrainingWorker = useTrainingStore((s) => s.setTrainingWorker);
  const { data: datasets = [] } = useTrainingDatasets();
  const [error, setError] = useState('');
  // Switching dataset (or worker) clears the card's error line.
  const cardScope = `${datasetId}|${trainingWorker ?? ''}`;
  const [cardScopeSeen, setCardScopeSeen] = useState<string | null>(null);
  if (cardScopeSeen !== cardScope) {
    setCardScopeSeen(cardScope);
    setError('');
  }
  const formState = useAitkForm({ datasetId, trainingWorker, lyricTiming, onLyricTimingChange });
  const form = formState.form;
  const caption = useAitkCaption({ datasetId, trainingWorker, form });
  const presets = useAitkPresets({
    form,
    storedForm: formState.storedForm,
    lyricTiming,
    setForm: formState.setForm,
    onLyricTimingChange,
  });
  const prepare = useAitkPrepare({
    datasetId,
    legacyManifest,
    trainingWorker,
    lyricTiming,
    form,
    setForm: formState.setForm,
    setError,
  });
  const jobs = useAitkJobs({
    datasetId,
    trainingWorker,
    setError,
    setPrepareJob: prepare.setPrepareJob,
  });
  const run = useAitkRun({
    datasetId,
    trainingWorker,
    setError,
    form,
    setForm: formState.setForm,
    lyricTiming,
    onLyricTimingChange,
    prepare: prepare.prepare,
    prepareJob: prepare.prepareJob,
    prepareMut: prepare.prepareMut,
    setPrepareJob: prepare.setPrepareJob,
    setJob: jobs.setJob,
    defaultDevice: prepare.defaultDevice,
    batchDraft,
    setBatchDraft,
    startBatch,
    setPhase,
    setTrainingWorker,
    presetLoadGate: presets.presetLoadGate,
    aitkRuns: jobs.aitkRuns,
    job: jobs.job,
    jointPipelineId: jobs.jointPipelineId,
    setJointPipelineId: jobs.setJointPipelineId,
    autoCaption: caption.autoCaption,
    captionMissing: caption.captionMissing,
    exposeStart,
  });
  const ladder = useAitkLadder({
    datasetId,
    trainingWorker,
    job: jobs.job,
    jobIsActive: jobs.jobIsActive,
    jobStartedAt: jobs.jobStartedAt,
    jointPipelineId: jobs.jointPipelineId,
    pipelineJobQuery: jobs.pipelineJobQuery,
    runsQuery: jobs.runsQuery,
    aitkRuns: jobs.aitkRuns,
  });
  const active = !!jobs.jointPipelineId || jobs.job?.status === 'queued' || jobs.job?.status === 'running';
  const preparing = prepare.prepareJob?.status === 'queued' || prepare.prepareJob?.status === 'running';
  const input =
    'w-full px-3 py-2 rounded-xl bg-zinc-100 dark:bg-zinc-800 border border-zinc-300 dark:border-white/10 text-sm text-zinc-800 dark:text-zinc-200 outline-none focus:border-amber-500/50 focus:ring-1 focus:ring-amber-500/20 disabled:opacity-50';
  // Shared with field()'s own input below — a reset needs the same lock its
  // input has, and 'seed' is also the resume-restored field name the preview
  // sub-object's own seed key collides with (field() has no notion of which
  // object it is reading from), so resumeChoice locks it too.
  const fieldLocked = (key: string, source: unknown = form) =>
    (source === form &&
      form.method === 'fixed-recipe' &&
      Object.hasOwn(FIXED_RECIPE_SCHEDULE, key)) ||
    (!!run.resumeChoice &&
      [
        'seed',
        'device',
        'rank',
        'alpha',
        'adapterType',
        'lokrDim',
        'lokrFactor',
        'saveEvery',
        'cursorWeight',
      ].includes(key)) ||
    active ||
    run.starting ||
    preparing ||
    yue2RunAllActive;
  const field = (
    label: string,
    key: string,
    type = 'text',
    source: unknown = form,
    update?: (value: string) => void,
    info?: string,
    meta?: string,
    onReset?: () => void,
  ) => (
    <PreviewField label={label} info={info} meta={meta} onReset={onReset}>
      <input
        className={input}
        type={type}
        step={key === 'arScale' ? 0.1 : undefined}
        min={key === 'arScale' ? 0 : undefined}
        value={String((source as Record<string, unknown>)[key] ?? '')}
        disabled={fieldLocked(key, source)}
        onChange={(event) =>
          update
            ? update(event.target.value)
            : formState.set(
                key as keyof Yue2JointTrainRequest,
                type === 'number' ? Number(event.target.value) : (event.target.value as never),
              )
        }
      />
    </PreviewField>
  );
  const busy =
    active || preparing || run.starting || prepare.prepareMut.isPending || yue2RunAllActive;
  const timingLocked = !!run.resumeChoice || active || preparing || run.starting;
  useEffect(() => {
    onTimingLockedChange?.(timingLocked);
  }, [timingLocked, onTimingLockedChange]);
  const progress = jobs.job && jobs.job.total > 0 ? ` · ${jobs.job.done}/${jobs.job.total}` : '';
  const errorLine =
    error ||
    prepare.prepareQuery.error?.message ||
    jobs.runsQuery.error?.message ||
    ladder.previewsQuery.error?.message ||
    jobs.pipelineQuery.error?.message ||
    jobs.pipelineJobQuery.error?.message ||
    '';
  const gate = form.plannerGate;
  // On a resume the run's own gate and split apply; the preview is for new runs.
  const gateResuming = !!run.resumeChoice || !!form.resume?.trim();
  const showCalibration =
    form.method === 'base-matched' && form.calibrated === true && !gateResuming;
  const calibrationDuration = useQuery({
    ...runQueries.calibrationDuration(trainingWorker, datasetId),
    enabled: showCalibration && !batchDraft?.length,
  });
  const minutes = calibrationDuration.data?.minutes;
  const calibrationEstimate =
    minutes &&
    Number.isInteger(form.steps) &&
    form.steps > 0 &&
    Number.isInteger(form.saveEvery) &&
    form.saveEvery > 0
      ? calibrateYue2Length(minutes, form.steps, form.saveEvery, !usesDefaultInterval(form))
      : null;
  const holdoutQuery = useQuery({
    ...runQueries.holdout(trainingWorker, datasetId, gate?.evalSeed ?? 42),
    enabled: !!gate && !gateResuming,
  });
  // What Decoder steps held before the gate raised it, so switching the gate off puts it back.
  const narBeforeGate = useRef<number | undefined>(undefined);
  const view: AitkCardView = {
    ...formState,
    ...caption,
    ...presets,
    ...prepare,
    ...jobs,
    ...run,
    ...ladder,
    datasetId,
    trainingWorker,
    lyricTiming,
    cursorReady,
    yue2RunAllActive,
    batchDraft,
    setBatchDraft,
    datasets,
    active,
    preparing,
    busy,
    input,
    field,
    fieldLocked,
    progress,
    error: errorLine,
    setError,
    gate,
    gateResuming,
    showCalibration,
    calibrationEstimate,
    calibrationFetching: calibrationDuration.isFetching,
    holdoutQuery,
    narBeforeGate,
    onLyricTimingChange,
    preparePending: prepare.prepareMut.isPending,
  };
  return <AitkCardBody view={view} />;
};
