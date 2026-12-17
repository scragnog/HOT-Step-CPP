import { methodOf } from '../lib/adapterMethod';
// Mm3TrainCard.tsx — Training Studio phase 3, MiniMax-Music3 branch.
//
// Rendered instead of the ACE LM/DiT cards when the active backend is
// MiniMax-Music3: codes + the MM3-native captions -> an LM LoRA. The CODES
// export itself is phase 2 (`Mm3CodesCard`); this card only GATES on it.
//
// This file is the composition: the form, its gates, the run it launches. The
// fields live in `mm3/`, one part per section; the derivations in
// `mm3/mm3FormState.ts` (defaults), `mm3RunView.ts` (live-run maths),
// `useMm3Presets.ts` (both preset systems), `methodRules.ts` (method coupling)
// and `startMm3Train.ts` (the launch sequence). Nothing here duplicates a
// default: they arrive in the `mm3` status payload from
// services/training/mm3Train.ts, the one place the validated recipe lives.

import React, { useState } from 'react';
import { XCircle } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { useQuery, useQueryClient } from '@tanstack/react-query';

import { mm3FlashVramCalibrated } from '@/services/trainingApi';
import { useTrainingStore } from '@/stores/trainingStore';
import { Mm3RunsPanel } from '@/components/training-studio/runs/Mm3RunsPanel';
import { Yue2AitkBatchWizard } from '@/components/training-studio/panels/Yue2AitkBatchWizard';
import { useMm3Status } from '@/components/training-studio/hooks/useMm3Status';
import { useTrainCardForm } from '@/components/training-studio/hooks/useTrainCardForm';
import { checkpointRungs } from '@/components/training-studio/lib/trainingRunEta';
import { useActiveTrainingJob } from '@/queries/training-runs/hooks';
import { runQueries } from '@/queries/training-runs/queries';
import { trainingQueries } from '@/queries/training-data/queries';
import { useTrainingDatasets } from '@/queries/training-data/hooks';
import { useInterval } from '@/hooks/useInterval';
import { formatTimeOfDay } from '@/utils/format/dateUtils';
import { errorMessage } from '@/utils/format/errorMessage';
import { TrainingBatchCard, TrainingRunPanel } from './Yue2StageCard';
import { Mm3LiveRun } from './parts/Mm3LiveRun';
import { Mm3Previews } from './parts/Mm3Previews';
import { Mm3RecipeForm } from './parts/Mm3RecipeForm';
import { FORM_KEY, mm3FormBase } from './mm3/mm3FormState';
import { mm3RunView } from './mm3/mm3RunView';
import { mm3MethodRules } from './mm3/methodRules';
import { startMm3Train } from './mm3/startMm3Train';
import { useMm3Presets } from './mm3/useMm3Presets';
import { Mm3TrainGate } from './mm3/Mm3TrainGate';
import { Mm3LaunderToggle } from './mm3/Mm3LaunderToggle';
import { Mm3StoppingFields } from './mm3/Mm3StoppingFields';
import { Mm3MainFields } from './mm3/Mm3MainFields';
import { Mm3TriggerField } from './mm3/Mm3TriggerField';
import { Mm3PriorPreservation } from './mm3/Mm3PriorPreservation';
import { Mm3AdvancedDrawer } from './mm3/Mm3AdvancedDrawer';
import { Mm3TrainActions } from './mm3/Mm3TrainActions';

export const Mm3TrainCard: React.FC<{ datasetId: string; trigger?: string }> = ({
  datasetId,
  trigger,
}) => {
  const { t } = useTranslation();
  // A clock for the elapsed line: it stays true between progress events.
  const [now, setNow] = useState(() => Date.now());
  useInterval(() => setNow(Date.now()), 30_000);
  const activeJob = useActiveTrainingJob();
  const startMm3TrainLm = useTrainingStore((s) => s.startMm3TrainLm);
  // A batch draft (Train multiple…) turns this card into the recipe editor for N datasets.
  const batchDraft = useTrainingStore((s) => s.yue2BatchDraft);
  const setBatchDraft = useTrainingStore((s) => s.setYue2BatchDraft);
  const startMm3Batch = useTrainingStore((s) => s.startMm3Batch);
  // Run on: a batch started here can train on a training worker instead
  // (pushed there, then copied back by the mirror), as YuE2's does.
  const client = useQueryClient();
  const trainingWorker = useTrainingStore((s) => s.trainingWorker);
  const setTrainingWorker = useTrainingStore((s) => s.setTrainingWorker);
  const workersQuery = useQuery({
    ...trainingQueries.workers(),
    enabled: !!batchDraft?.length && !trainingWorker,
  });
  const workers = workersQuery.data ?? [];
  const [runOn, setRunOn] = useState('');
  // Which codes cache this run trains on. Off = the standard cache, exactly as
  // every run before the launder gate existed.
  const [trainLaunder, setTrainLaunder] = useState(false);
  const mm3Live = useTrainingStore((s) => s.mm3Live);
  const storeError = useTrainingStore((s) => s.error);
  const setPhase = useTrainingStore((s) => s.setPhase);
  const trainStepSeries = useTrainingStore((s) => s.trainStepSeries);
  const trainMilestones = useTrainingStore((s) => s.trainMilestones);
  const trainEvalSeries = useTrainingStore((s) => s.trainEvalSeries);
  const trainTargetLoss = useTrainingStore((s) => s.trainTargetLoss);
  const trainPreviews = useTrainingStore((s) => s.trainPreviews);

  const { status, error: statusError } = useMm3Status(datasetId);
  const [busy, setBusy] = useState(false);
  const [batchOpen, setBatchOpen] = useState(false);
  const [batchClearCache, setBatchClearCache] = useState(false);
  const [showLog, setShowLog] = useState(false);
  const { data: datasets = [] } = useTrainingDatasets();
  const jobLog = useTrainingStore((s) => s.jobLog);

  const jobKind = activeJob?.kind;
  const jobStatus = activeJob?.status;
  const jobRunning = jobStatus === 'queued' || jobStatus === 'running';
  const mine = jobKind === 'mm3-train-lm';
  // Nothing about the run is editable while it is being started or is going.
  const locked = busy || (mine && jobRunning);
  // The live run's ladder: the run the job is writing, else the one its
  // previews came from once the job has ended.
  const runsQuery = useQuery({ ...runQueries.mm3Runs(datasetId), enabled: mine });
  const liveRun =
    runsQuery.data?.runs.find((r) => r.running)?.runName ??
    trainPreviews[trainPreviews.length - 1]?.run ??
    '';

  // Muon normalises its update, so the schedule LR alone understates what the
  // optimizer applied by the scale factor.
  const lrScale = status?.defaults.optimizer === 'muon' ? (status.defaults.muonLrScale ?? 1) : 1;

  // `base` is what the form shows with no edits: the server's current defaults
  // (or a recommendation, where one overrides the default), resolved fresh on
  // every render.
  const base = status ? mm3FormBase(status, trigger) : null;
  // The form is DERIVED, not seeded: server defaults underneath, the user's
  // edits on top. `useTrainCardForm` owns that relationship and its per-dataset
  // persistence, so no effect has to copy one into the other.
  const { form, setEdits } = useTrainCardForm({ storageKey: `${FORM_KEY}${datasetId}`, base });
  const set = <K extends keyof NonNullable<typeof form>>(
    k: K,
    v: NonNullable<typeof form>[K],
  ) => setEdits((e) => ({ ...e, [k]: v }));
  // Deletes the edit rather than writing base[k] back — base is re-derived
  // every render, so a delete keeps tracking it if the server default moves.
  const reset = <K extends keyof NonNullable<typeof form>>(k: K) =>
    setEdits((e) => {
      const rest = { ...e };
      delete rest[k];
      return rest;
    });

  const presets = useMm3Presets({
    form,
    base,
    presets: status?.presets,
    setEdits,
  });
  const rules = mm3MethodRules({ form, base, set, setEdits, reset });

  // Whether this engine build can run --attn flash AT ALL. The fused
  // attention-training op is CUDA + CPU only, so on a Vulkan (AMD/Intel) or
  // Metal engine ace-train refuses to start — and since flash is the default,
  // that made the DEFAULT recipe unlaunchable with no way to see why (#149).
  // An older server does not report it; treat that as supported, as before.
  const flashSupported = status?.flashSupported !== false;
  const flashCalibrated = status
    ? (status.flashVramCalibrated ?? mm3FlashVramCalibrated(status.vramModel))
    : false;
  // What will ACTUALLY run, which is what the estimate and the checkbox both
  // have to show — the route coerces to exact on an unsupported build.
  const attnEffective: 'exact' | 'flash' =
    form && flashSupported && form.attnBackend === 'flash' ? 'flash' : 'exact';

  // The checkpoints the step cadence renders, and the ones picked to (the last two by default).
  const rungs = form ? checkpointRungs(form.steps, form.previewEverySteps) : [];
  const pick = form?.previewRungs;
  const pickedRungs = pick?.length && pick.every((r) => rungs.includes(r)) ? pick : rungs.slice(-2);
  // Sent only when it leaves some out; absent = every rung, as before.
  const rungPick = pickedRungs.length < rungs.length ? pickedRungs : null;

  // Time left, the loss reading the tiles show, and the target-loss ETA.
  const view = mm3RunView({
    form,
    status,
    jobKind,
    jobStatus,
    totalSteps: activeJob?.total ?? 0,
    stepSeries: trainStepSeries,
    evalSeries: trainEvalSeries,
    previews: trainPreviews,
    targetLoss: trainTargetLoss,
    rungPick,
    mine,
  });

  const hasLaundered = (status?.codesLaundered ?? 0) > 0;
  const hasBatch = !!batchDraft?.length;

  const onStart = async () => {
    if (!form) return;
    setBusy(true);
    try {
      await startMm3Train({
        form,
        rungPick,
        activePreset: presets.activePreset,
        trainLaunder,
        flashSupported,
        batchDraft,
        runOn,
        clearCache: batchClearCache,
        client,
        startMm3TrainLm,
        startMm3Batch,
        setTrainingWorker,
        setBatchDraft,
        setPhase,
      });
    } catch (err) {
      useTrainingStore.setState({ error: errorMessage(err) });
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="flex flex-col gap-4">
      {(statusError || storeError) && (
        <div className="rounded-xl border border-red-500/25 bg-red-500/10 p-3 flex items-start gap-2 text-sm text-red-500">
          <XCircle size={16} className="mt-0.5 flex-shrink-0" />
          <span className="min-w-0 break-words">{statusError || storeError}</span>
        </div>
      )}

      {!hasBatch && (
        <TrainingBatchCard
          disabled={jobRunning}
          onOpen={() => setBatchOpen(true)}
          description={t(
            'trainingStudio.mm3.batchCardInfo',
            'Choose datasets, then apply the recipe below to each in order: codes, then LoRA training. The queue survives closing the page and server restarts.',
          )}
        />
      )}
      <Yue2AitkBatchWizard open={batchOpen} family="mm3" onClose={() => setBatchOpen(false)} />

      {/* ── LM LoRA ── */}
      <TrainingRunPanel
        title={t('trainingStudio.mm3.trainTitle', 'LM LoRA training')}
        description={t(
          'trainingStudio.mm3.trainBlurb',
          'Trains the planner LM on this dataset. Checkpoints are written straight to the MiniMax-Music3 ' +
            "adapter folder, so they appear in the generation panel's adapter picker as soon as they are " +
            'saved — there is no install step. The engine is paused for the run.',
        )}
      >
        <Mm3TrainGate
          status={status}
          error={statusError}
          hasBatch={hasBatch}
          onGoToCodes={() => setPhase('preprocess')}
        >
          {form && base && (
            <>
              {/* -- Codes cache (the launder gate) -- */}
              {hasLaundered && (
                <Mm3LaunderToggle
                  laundered={status?.codesLaundered ?? 0}
                  checked={trainLaunder}
                  onChange={setTrainLaunder}
                />
              )}
              {/* -- Recipe: the three cards, saved presets and changed chips (34.2) -- */}
              {status?.presets && (
                <Mm3RecipeForm
                  form={form}
                  presets={status.presets}
                  activePreset={presets.activePreset}
                  presetState={presets.presetState}
                  isUserPresetActive={presets.isUserPresetActive}
                  onLoadPreset={presets.loadPreset}
                  onApplyPreset={presets.applyPreset}
                  locked={locked}
                  changed={presets.changedSettings}
                  onResetSetting={rules.resetSetting}
                  onResetAllSettings={rules.resetAllSettings}
                />
              )}
              {/* -- Stopping strategy, then cadence and shape ---------------- */}
              <Mm3StoppingFields
                form={form}
                base={base}
                set={set}
                reset={reset}
                songCount={status?.codes ?? 0}
              />
              <Mm3MainFields form={form} base={base} set={set} reset={reset} />
              <Mm3TriggerField form={form} base={base} set={set} reset={reset} />

              {/* -- Previews — the section's own notes live in Mm3Previews -- */}
              <Mm3Previews
                form={form}
                base={base}
                set={set}
                setEdits={setEdits}
                reset={reset}
                locked={locked}
                rungs={rungs}
                pickedRungs={pickedRungs}
                previewSongs={status?.previewSongs ?? []}
              />

              <Mm3PriorPreservation
                form={form}
                base={base}
                set={set}
                reset={reset}
                candidates={status?.regCandidates ?? []}
              />

              <Mm3AdvancedDrawer
                form={form}
                base={base}
                set={set}
                reset={reset}
                setEdits={setEdits}
                method={rules.method}
                baseMethod={methodOf(base)}
                onPick={rules.pickMethod}
                onResetMethod={rules.resetMethod}
                onResetPissa={rules.resetPissa}
                onResetHotPizza={rules.resetHotPizza}
                status={status}
                flashSupported={flashSupported}
                flashCalibrated={flashCalibrated}
                attnEffective={attnEffective}
              />

              <Mm3TrainActions
                batch={{
                  count: batchDraft?.length ?? 0,
                  label: (batchDraft ?? [])
                    .map((id) => datasets.find((d) => d.id === id)?.name ?? id)
                    .join(' · '),
                  clearCache: batchClearCache,
                  onClearCache: setBatchClearCache,
                  runOn,
                  onRunOn: setRunOn,
                  workers,
                  workerSet: !!trainingWorker,
                }}
                busy={busy}
                jobRunning={jobRunning}
                mine={mine}
                phase={activeJob?.phase}
                onStart={() => void onStart()}
                onDiscard={() => setBatchDraft(null)}
              />
            </>
          )}
        </Mm3TrainGate>
      </TrainingRunPanel>

      {/* ── Live run: the shared job machinery, in its own part (34.2) ── */}
      {mine && activeJob && (
        <Mm3LiveRun
          jobKind={jobKind}
          totalSteps={activeJob.total ?? 0}
          startedAtMs={activeJob.startedAt ?? null}
          now={now}
          targetEtaText={view.targetEtaText}
          eta={view.eta}
          lossMean={view.smoothLoss}
          gradNorm={mm3Live?.gradNorm}
          lr={mm3Live?.lr}
          lrScale={lrScale}
          stepMs={mm3Live?.stepMs}
          vramUsedMb={mm3Live?.usedMb}
          vramTotalMb={mm3Live?.totalMb}
          showStats={!!mm3Live}
          liveRun={liveRun}
          reloadKey={`${trainPreviews.length}:${trainMilestones.length}:${jobStatus}`}
          datasetId={datasetId}
          chartPoints={trainStepSeries.map((s) => ({ ...s, ep: s.step }))}
          chartMilestones={trainMilestones}
          chartEvals={trainEvalSeries.map((e) => ({ ep: e.step, loss: e.loss }))}
          chartTarget={trainTargetLoss}
          chartVramMb={mm3Live?.usedMb}
          chartOptions={
            view.stopLossLive
              ? {
                  stopMode: 'loss',
                  targetLoss: trainTargetLoss,
                  targetLossMetric: form?.targetLossMetric,
                  stopReading: view.stopReading,
                }
              : undefined
          }
          lossRate={view.descent !== null && view.stepsPerReading === 1 ? view.descent : null}
          logLines={jobLog
            .slice(-100)
            .map((l) => `${formatTimeOfDay(l.ts)} ${l.level}: ${l.message}`)}
          showLog={showLog}
          onShowLog={setShowLog}
        />
      )}
      <Mm3RunsPanel
        key={datasetId}
        datasetId={datasetId}
        renderOpts={{ seconds: form?.previewSeconds, scaleMlp: form?.previewScaleMlp }}
      />
    </div>
  );
};
