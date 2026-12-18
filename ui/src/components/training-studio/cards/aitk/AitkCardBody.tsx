// AitkCardBody.tsx — the rendered sections of the joint training card, in
// order: header, preparation, presets, model, advanced, previews, batch,
// start/stop, live intervals and run results.

import type { ReactElement } from 'react';
import { useTranslation } from 'react-i18next';
import { AlertTriangle } from 'lucide-react';
import type { Yue2JointTrainRequest } from '@/services/trainingApi';
import { TrainingRunPanel } from '../Yue2StageCard';
import { LiveIntervals } from '../parts/LiveIntervals';
import { isJointJob } from '../yue2AitkJobs';
import { AitkRunHeader } from './AitkRunHeader';
import { AitkPrepareAdvanced } from './AitkPrepareAdvanced';
import { AitkPresetPicker } from './AitkPresetPicker';
import { AitkModelFields } from './AitkModelFields';
import { AitkAdvancedSettings } from './AitkAdvancedSettings';
import { AitkPreviewSettings } from './AitkPreviewSettings';
import { AitkBatchDraft } from './AitkBatchDraft';
import { AitkStartRow } from './AitkStartRow';
import { AitkRunResults } from './AitkRunResults';
import type { useAitkForm } from './useAitkForm';
import type { useAitkPrepare } from './useAitkPrepare';
import type { useAitkCaption } from './useAitkCaption';
import type { useAitkPresets } from './useAitkPresets';
import type { useAitkJobs } from './useAitkJobs';
import type { useAitkRun } from './useAitkRun';
import type { useAitkLadder } from './useAitkLadder';

export type AitkCardView = ReturnType<typeof useAitkForm> &
  ReturnType<typeof useAitkPrepare> &
  ReturnType<typeof useAitkCaption> &
  ReturnType<typeof useAitkPresets> &
  ReturnType<typeof useAitkJobs> &
  ReturnType<typeof useAitkRun> &
  ReturnType<typeof useAitkLadder> & {
    datasetId: string;
    trainingWorker: string | null;
    lyricTiming: boolean;
    cursorReady: boolean;
    yue2RunAllActive: boolean;
    batchDraft: string[] | null;
    setBatchDraft: (draft: string[] | null) => void;
    datasets: Array<{ id: string; name?: string }>;
    active: boolean;
    preparing: boolean;
    busy: boolean;
    input: string;
    field: (
      label: string,
      key: string,
      type?: string,
      source?: unknown,
      update?: (value: string) => void,
      info?: string,
      meta?: string,
      onReset?: () => void,
    ) => ReactElement;
    fieldLocked: (key: string, source?: unknown) => boolean;
    progress: string;
    error: string;
    setError: (message: string) => void;
    gate: Yue2JointTrainRequest['plannerGate'];
    gateResuming: boolean;
    showCalibration: boolean;
    calibrationEstimate: { steps: number; saveEvery: number } | null;
    calibrationFetching: boolean;
    holdoutQuery: {
      isError: boolean;
      error: unknown;
      data?: {
        error?: string;
        holdoutIds: string[];
        songs: number;
        training: number;
      } | null;
    };
    narBeforeGate: { current: number | undefined };
    onLyricTimingChange: (value: boolean) => void;
    preparePending: boolean;
  };

export function AitkCardBody({ view }: { view: AitkCardView }) {
  const { t } = useTranslation();
  const {
    form,
    setForm,
    set,
    field,
    fieldLocked,
    input,
    active,
    preparing,
    starting,
    yue2RunAllActive,
  } = view;
  return (
    <TrainingRunPanel
      title={t('trainingStudio.yue2.method.aitkTitle', 'Joint Training')}
      description={t(
        'trainingStudio.yue2.method.autoTrainHint',
        'Start training prepares the dataset automatically, then trains the planner (AR) and decoder (NAR) adapters together with the YuE2 report recipe. Unchanged prepared data is reused.',
      )}
    >
      <AitkRunHeader
        form={form}
        setForm={setForm}
        set={set}
        resumeChoice={view.resumeChoice}
        selectResume={view.selectResume}
        aitkRuns={view.aitkRuns}
        active={active}
        preparing={preparing}
        starting={starting}
        yue2RunAllActive={yue2RunAllActive}
        autoCaption={view.autoCaption}
        captionDefault={view.captionDefault}
        captionProvider={view.captionProvider}
        gemini={view.gemini}
        mossOk={view.mossOk}
        captioning={view.captioning}
        lyricTiming={view.lyricTiming}
        cursorReady={view.cursorReady}
      />
      <AitkPrepareAdvanced
        defaultsAvailable={view.defaultsAvailable}
        missingDefaults={view.missingDefaults}
        active={active}
        preparing={preparing}
        starting={starting}
        yue2RunAllActive={yue2RunAllActive}
        refreshDefaults={view.refreshDefaults}
        field={field}
        prepare={view.prepare}
        setPrepare={view.setPrepare}
        form={form}
        prepareDataset={view.prepareDataset}
        presetLoading={view.presetLoading}
        preparePending={view.preparePending}
        prepareJob={view.prepareJob}
        cancelPending={view.cancelPending}
        stopPrepare={view.stopPrepare}
      />
      <AitkPresetPicker
        form={form}
        setForm={setForm}
        onLyricTimingChange={view.onLyricTimingChange}
        active={active}
        starting={starting}
        preparing={preparing}
        yue2RunAllActive={yue2RunAllActive}
        busy={view.busy}
        presets={view.presets}
        presetLoading={view.presetLoading}
        presetState={view.presetState}
        userPresetActive={view.userPresetActive}
        loadPreset={view.loadPreset}
        showCalibration={view.showCalibration}
        batchDraft={view.batchDraft}
        calibrationEstimate={view.calibrationEstimate}
        calibrationFetching={view.calibrationFetching}
        changedSettings={view.changedSettings}
        resetSetting={view.resetSetting}
        resetAllSettings={view.resetAllSettings}
      />
      <AitkModelFields
        form={form}
        setForm={setForm}
        set={set}
        field={field}
        fieldLocked={fieldLocked}
        input={input}
        defaultBase={view.defaultBase}
        defaultDevice={view.defaultDevice}
        bases={view.bases}
        nvidiaGpus={view.nvidiaGpus}
        active={active}
        starting={starting}
        preparing={preparing}
        yue2RunAllActive={yue2RunAllActive}
        resumeChoice={view.resumeChoice}
      />
      <AitkAdvancedSettings
        form={form}
        setForm={setForm}
        set={set}
        input={input}
        busy={view.busy}
        resumeChoice={view.resumeChoice}
        active={active}
        starting={starting}
        preparing={preparing}
        yue2RunAllActive={yue2RunAllActive}
        gate={view.gate}
        gateResuming={view.gateResuming}
        holdoutQuery={view.holdoutQuery}
        narBeforeGate={view.narBeforeGate}
      />
      <AitkPreviewSettings
        form={form}
        setForm={setForm}
        active={active}
        preparing={preparing}
        starting={starting}
        yue2RunAllActive={yue2RunAllActive}
        busy={view.busy}
        datasetId={view.datasetId}
        batchDraft={view.batchDraft}
        field={field}
        fieldLocked={fieldLocked}
        input={input}
      />
      <p className="text-[11px] text-zinc-500 mt-2">
        {t(
          'trainingStudio.yue2.method.autoOutput',
          'Adapters are saved in your global adapters folder under yue2-joint-adapters/triggerword_date_time.',
        )}
      </p>
      {view.error && (
        <div className="mt-3 flex items-start gap-2 text-xs text-red-600 dark:text-red-400">
          <AlertTriangle size={14} className="mt-0.5 shrink-0" />
          {view.error}
        </div>
      )}
      {view.job?.error && (
        <div className="mt-2 text-xs text-red-600 dark:text-red-400">{view.job.error}</div>
      )}
      <AitkBatchDraft
        batchDraft={view.batchDraft}
        datasets={view.datasets}
        batchClearCache={view.batchClearCache}
        setBatchClearCache={view.setBatchClearCache}
        batchStarting={view.batchStarting}
        yue2RunAllActive={yue2RunAllActive}
        trainingWorker={view.trainingWorker}
        workers={view.workers}
        runOn={view.runOn}
        setRunOn={view.setRunOn}
        runBatch={view.runBatch}
        presetLoading={view.presetLoading}
        setBatchDraft={view.setBatchDraft}
      />
      <AitkStartRow
        job={view.job}
        jointPipelineId={view.jointPipelineId}
        presetLoading={view.presetLoading}
        batchDraft={view.batchDraft}
        active={active}
        preparing={preparing}
        starting={starting}
        yue2RunAllActive={yue2RunAllActive}
        cancelPending={view.cancelPending}
        pipelineCancelPending={view.pipelineCancelPending}
        progress={view.progress}
        liveMetric={view.liveMetric}
        gateReading={view.gateReading}
        run={view.run}
        stop={view.stop}
      />
      {view.job?.status === 'running' && isJointJob(view.job, view.datasetId) && (
        <LiveIntervals
          key={view.job.id}
          datasetId={view.datasetId}
          jobId={view.job.id}
          worker={view.trainingWorker}
          options={view.aitkRuns.find((r) => r.jobId === view.job?.id)?.options}
        />
      )}
      <AitkRunResults
        stepHistory={view.stepHistory}
        milestones={view.milestones}
        totalSteps={view.job?.total ?? 0}
        vramMb={view.chartVram}
        liveGate={view.liveGate}
        running={view.job?.status === 'running'}
        form={form}
        frozenAt={view.frozenAt}
        historyUnavailable={view.historyUnavailable}
        jobLogs={view.jobLogs}
        showJobLogs={view.showJobLogs}
        setShowJobLogs={view.setShowJobLogs}
        awaitingMirror={view.awaitingMirror}
        awaitingLadder={view.awaitingLadder}
        trainingWorker={view.trainingWorker}
        ladderRunRec={view.ladderRunRec}
        viewingPreviousRun={view.viewingPreviousRun}
        chartRunId={view.chartRunId}
        activeGateHistoryData={view.activeGateHistory.data}
        gateHistoryData={view.gateHistory.data}
        aitkRuns={view.aitkRuns}
        setPickedLadderRun={view.setPickedLadderRun}
        datasets={view.datasets}
        datasetId={view.datasetId}
        jointPreviews={view.jointPreviews}
        setError={view.setError}
        jobId={view.job?.id}
      />
    </TrainingRunPanel>
  );
}
