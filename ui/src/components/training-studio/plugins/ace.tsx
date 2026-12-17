// ACE owns its recipe forms, tensor gates and training progress.
// The shared Train panel dispatches here only for the ACE target.
import { useQuery } from '@tanstack/react-query';
import { AlertTriangle, Cpu, Database, FileCode2, PauseCircle } from 'lucide-react';
import React, { useEffect, useRef, useState } from 'react';
import { usePersistedState } from '@/hooks/usePersistedState';
import { useTranslation } from 'react-i18next';
import { trainingQueries } from '@/queries/training-data/queries';
import { runQueries } from '@/queries/training-runs/queries';
import type { TrainDitOptions, TrainLmOptions } from '@/services/trainingApi';
import { assertRecipeWorker, resolveTrainingRecipe } from '@/services/trainingRecipesApi';
import { useTrainingStore } from '@/stores/trainingStore';
import { useBackendStore } from '@/stores/backendStore';
import { useTrainingCapabilities, useTrainingDatasets } from '@/queries/training-data/hooks';
import { Yue2StageCard } from '@/components/training-studio/cards/Yue2StageCard';
import { JobProgress } from '@/components/training-studio/panels/JobProgress';
import {
  TRAIN_DIT_LOKR_DEFAULTS,
  type TrainDitFormState,
} from '@/components/training-studio/panels/TrainDitForm';
import { TrainingChart } from '@/components/training-studio/charts/TrainingChart';
import { TrainingRunStats } from '@/components/training-studio/charts/TrainingRunStats';
import {
  TRAIN_LM_DEFAULTS,
  TrainLmForm,
  type TrainLmFormState,
} from '@/components/training-studio/panels/TrainLmForm';
import {
  aceDitRecipeInput,
  aceLmRecipeInput,
  resolveTrainGate,
} from '@/components/training-studio/lib/trainGates';
import { useActiveTrainingJob } from '@/queries/training-runs/hooks';
import { errorMessage } from '@/utils/format/errorMessage';
import { formatLoss } from '@/utils/format/format';
import { CARD } from '@/components/training-studio/lib/yue2CardUi';
import { ACE_DIT_PREVIEW_DEFAULTS } from '@/components/training-studio/runs/aceDitPreviewDefaults';
import type { AceDitPreviewOptions } from '@/services/trainingApi';
import { AceGates, AceHeader } from './ace/AceGates';
import { AceLmDoneCard } from './ace/AceLmDoneCard';
import { AceDitStage } from './ace/AceDitStage';

const STATUS_RELOAD_DEBOUNCE_MS = 400;

export const AceTrainingPage: React.FC = () => {
  const { t } = useTranslation();
  // A backend with no training target of its own (Flash) falls back to this
  // page, but it cannot load what it trains: say so instead of "ready" (#446).
  const otherBackend = useBackendStore(s => {
    const active = s.backends.find(b => b.id === s.activeBackendId);
    return active && active.id !== 'ace' ? active.displayName : null;
  });
  const { data: capabilities } = useTrainingCapabilities();
  const { data: datasets = [] } = useTrainingDatasets();
  const detail = useTrainingStore((s) => s.detail);
  const selectedDatasetId = useTrainingStore((s) => s.selectedDatasetId);
  const activeJob = useActiveTrainingJob();
  const storeError = useTrainingStore((s) => s.error);
  const trainLmEpochs = useTrainingStore((s) => s.trainLmEpochs);
  const trainLmLast = useTrainingStore((s) => s.trainLmLast);
  const trainLmSkippedLong = useTrainingStore((s) => s.trainLmSkippedLong);
  const trainLmVram = useTrainingStore((s) => s.trainLmVram);
  const trainStepSeries = useTrainingStore((s) => s.trainStepSeries);
  const trainMilestones = useTrainingStore((s) => s.trainMilestones);
  const trainMaxEpochs = useTrainingStore((s) => s.trainMaxEpochs);
  const openDataset = useTrainingStore((s) => s.openDataset);
  const setPhase = useTrainingStore((s) => s.setPhase);
  const startTrainLm = useTrainingStore((s) => s.startTrainLm);
  const startTrainDit = useTrainingStore((s) => s.startTrainDit);
  const trainingWorker = useTrainingStore((s) => s.trainingWorker);

  // Both forms survive a page load. Fields added since the save take their
  // defaults; overwrite and resume are per run and start off again.
  const [form, setForm] = usePersistedState<TrainLmFormState>(
    'hs-ace-train-lm-form',
    TRAIN_LM_DEFAULTS,
    (saved) => ({ ...TRAIN_LM_DEFAULTS, ...saved, overwrite: false, resumeFromLatest: false }),
  );
  // LoKR remains the initial DiT recipe.
  const [ditForm, setDitForm] = usePersistedState<TrainDitFormState>(
    'hs-ace-train-dit-form',
    TRAIN_DIT_LOKR_DEFAULTS,
    (saved) => ({ ...TRAIN_DIT_LOKR_DEFAULTS, ...saved, overwrite: false }),
  );
  const lmRecipeRef = useRef(TRAIN_LM_DEFAULTS);
  const lmRecipe = useQuery(runQueries.recipe<TrainLmFormState>(trainingWorker, 'ace-lm'));
  const ditRecipe = useQuery(runQueries.recipe<TrainDitFormState>(trainingWorker, 'ace-dit'));
  const ditRecipeRef = useRef(TRAIN_DIT_LOKR_DEFAULTS);
  // Checkpoint previews ride beside the recipe (it has no preview fields).
  const [ditPreview, setDitPreview] = usePersistedState<AceDitPreviewOptions>(
    'hs-ace-dit-preview',
    ACE_DIT_PREVIEW_DEFAULTS,
    (saved) => ({ ...ACE_DIT_PREVIEW_DEFAULTS, ...saved }),
  );

  // Refresh untouched fields from Node. A field edited while the request is
  // in flight stays local; resets still use the shared recipe seed.
  useEffect(() => {
    const apply = <T extends object>(current: T, seed: T, incoming: T): T => {
      const next = { ...current } as Record<string, unknown>;
      for (const [key, value] of Object.entries(incoming)) {
        if (
          Object.is(
            (current as Record<string, unknown>)[key],
            (seed as Record<string, unknown>)[key],
          )
        )
          next[key] = value;
      }
      return next as T;
    };
    const lm = lmRecipe.data;
    if (lm) {
      setForm((current) => apply(current, lmRecipeRef.current, lm.resolved ?? lm.builtin));
      lmRecipeRef.current = lm.resolved ?? lm.builtin;
    }
    const dit = ditRecipe.data;
    if (dit) {
      setDitForm((current) => apply(current, ditRecipeRef.current, dit.resolved ?? dit.builtin));
      ditRecipeRef.current = dit.resolved ?? dit.builtin;
    }
  }, [trainingWorker, lmRecipe.data, ditRecipe.data, setDitForm, setForm]);
  const [starting, setStarting] = useState(false);
  const [ditStarting, setDitStarting] = useState(false);
  const tl = capabilities?.trainLm;
  const jobKind = activeJob?.kind;
  const jobStatus = activeJob?.status;
  const jobActive = jobStatus === 'queued' || jobStatus === 'running';
  const trainJobActive = jobKind === 'train-lm' && jobActive;
  const ditJobActive = jobKind === 'train-dit' && jobActive;

  // The adapter defaults to the dataset's own slug (L12), re-seeded whenever a
  // different dataset is opened.
  const slug = detail?.slug ?? '';
  useEffect(() => {
    if (slug) setForm((f) => ({ ...f, adapterName: slug }));
    if (slug) setDitForm((f) => ({ ...f, adapterName: slug }));
  }, [setDitForm, setForm, slug]);

  // Only form inputs debounce. Query owns the status and its pending/error state.
  const { lmSize, adapterName } = form;
  const ditAdapterName = ditForm.adapterName;
  const [debounced, setDebounced] = useState({ lmSize, adapterName, ditAdapterName });
  useEffect(() => {
    const handle = window.setTimeout(
      () => setDebounced({ lmSize, adapterName, ditAdapterName }),
      STATUS_RELOAD_DEBOUNCE_MS,
    );
    return () => window.clearTimeout(handle);
  }, [lmSize, adapterName, ditAdapterName]);
  const lmQuery = useQuery({
    ...trainingQueries.trainLmStatus(trainingWorker, selectedDatasetId ?? '', {
      lmSize: debounced.lmSize,
      adapterName: debounced.adapterName.trim() || undefined,
    }),
    enabled: !!selectedDatasetId,
  });
  const ditQuery = useQuery({
    ...trainingQueries.trainDitStatus(trainingWorker, selectedDatasetId ?? '', {
      adapterName: debounced.ditAdapterName.trim() || undefined,
    }),
    enabled: !!selectedDatasetId,
  });
  const error =
    storeError ||
    lmQuery.error?.message ||
    ditQuery.error?.message ||
    lmRecipe.error?.message ||
    ditRecipe.error?.message ||
    null;
  const trainLmStatus = lmQuery.data ?? null;
  const trainDitStatus = ditQuery.data ?? null;
  const trainLmLoading = lmQuery.isPending;
  const trainDitLoading = ditQuery.isPending;
  const statusPending =
    lmQuery.isPending || lmSize !== debounced.lmSize || adapterName !== debounced.adapterName;
  const ditStatusPending = ditQuery.isPending || ditAdapterName !== debounced.ditAdapterName;
  const patchForm = (patch: Partial<TrainLmFormState>) => setForm((f) => ({ ...f, ...patch }));
  const patchDitForm = (patch: Partial<TrainDitFormState>) =>
    setDitForm((f) => ({ ...f, ...patch }));

  const handleStart = async () => {
    setStarting(true);
    try {
      const recipe = await resolveTrainingRecipe<TrainLmFormState>(
        'ace-lm',
        aceLmRecipeInput(form, trainLmStatus?.variantKey),
      );
      assertRecipeWorker(recipe);
      if (useTrainingStore.getState().selectedDatasetId !== selectedDatasetId) {
        throw new Error(
          t(
            'trainingStudio.ace.datasetChanged',
            'Dataset changed while the recipe was resolved. Review the form and start again.',
          ),
        );
      }
      await startTrainLm(recipe.execution as TrainLmOptions);
    } catch (err) {
      useTrainingStore.setState({ error: errorMessage(err) });
    } finally {
      setStarting(false);
    }
  };

  const handleStartDit = async () => {
    setDitStarting(true);
    try {
      const recipe = await resolveTrainingRecipe<TrainDitFormState>(
        'ace-dit',
        aceDitRecipeInput(ditForm, trainDitStatus?.variantKey),
        ditForm.adapterType,
      );
      assertRecipeWorker(recipe);
      if (useTrainingStore.getState().selectedDatasetId !== selectedDatasetId) {
        throw new Error(
          t(
            'trainingStudio.ace.datasetChanged',
            'Dataset changed while the recipe was resolved. Review the form and start again.',
          ),
        );
      }
      await startTrainDit({ ...(recipe.execution as TrainDitOptions), preview: ditPreview });
    } catch (err) {
      useTrainingStore.setState({ error: errorMessage(err) });
    } finally {
      setDitStarting(false);
    }
  };



  // The gates below are decided by resolveTrainGate (trainGates.ts), which pins
  // their order per target; each branch only renders its page.
  const gate = resolveTrainGate({
    target: 'ace',
    section: 'train',
    hasSelectedDataset: !!selectedDatasetId,
    loaded: !!detail && !!capabilities,
    binaryAvailable: !!tl?.available,
    built: !!detail?.builtAt && !!detail.datasetJsonPath,
    statusPending: !trainLmStatus && (trainLmLoading || statusPending),
    noVariant: !!trainLmStatus && trainLmStatus.variantKey === '',
    jobActive,
    jobKind,
  });

  if (gate !== 'ace' || !detail || !capabilities) {
    return (
      <AceGates
        gate={gate}
        detail={detail}
        capabilities={capabilities}
        datasets={datasets}
        onOpenDataset={(id) => void openDataset(id)}
        onPhase={setPhase}
      />
    );
  }

  const enginePaused = form.stopEngine || !!capabilities.preprocess?.engineSuspended;
  const ditEnginePaused = ditForm.stopEngine || !!capabilities.preprocess?.engineSuspended;
  const status = trainLmStatus;
  const ditStatus = trainDitStatus;
  const ditStatusLoading = trainDitLoading || ditStatusPending;
  // NOTE: trainLmLast.etaMs / trainDitLast.etaMs (the engine's own
  // mean-epoch-ms x epochs-to-CAP) are deliberately NOT rendered any more. They
  // sat under the chart labelled "ETA" while JobProgress showed a loss-curve
  // estimate labelled the same thing, and the two answered different questions.
  // TrainingRunStats above the chart is now the single source (§Task 1b).

  return (
    <div className="flex flex-col gap-4">
      <AceHeader />

      <div className="flex items-center gap-2 text-[11px] text-zinc-500">
        <Database size={12} className="text-amber-500 flex-shrink-0" />
        <span className="font-semibold text-zinc-700 dark:text-zinc-300 truncate">
          {detail.name}
        </span>
        {status?.tensorsDir && (
          <span className="font-mono truncate" data-tooltip={status.tensorsDir}>
            {status.tensorsDir}
          </span>
        )}
      </div>

      {/* Codes freshness. The server computes these at real cost (every line of
          lm_codes.jsonl plus one statSync per row); without surfacing them the
          user has no signal that the extract stage is about to re-encode the
          whole dataset — or that they should tick "Re-extract codes". */}
      {status?.variantKey && (
        <div className="flex items-center gap-2 flex-wrap text-[11px] text-zinc-500 -mt-2">
          <FileCode2 size={12} className="text-amber-500 flex-shrink-0" />
          <span className="tabular-nums">
            {status.codesExists
              ? t('trainingStudio.train.codes', { count: status.codesCount })
              : t('trainingStudio.train.codesNone')}
          </span>
          {status.codesStale > 0 && (
            <span className="tabular-nums px-1.5 py-0.5 rounded-full border text-amber-600 dark:text-amber-400 bg-amber-500/10 border-amber-500/20">
              {t('trainingStudio.train.codesStale', { count: status.codesStale })}
            </span>
          )}
          {status.codesMissing > 0 && (
            <span className="tabular-nums px-1.5 py-0.5 rounded-full border text-amber-600 dark:text-amber-400 bg-amber-500/10 border-amber-500/20">
              {t('trainingStudio.train.codesMissing', { count: status.codesMissing })}
            </span>
          )}
        </div>
      )}

      {error && (
        <div className="px-3 py-2 rounded-lg border border-red-500/25 bg-red-500/10 text-xs text-red-500 dark:text-red-400">
          {error}
        </div>
      )}

      <section data-training-stage="lm" className="flex flex-col gap-3">
        {/* ── LM card ──────────────────────────────────────────────────────── */}
        <div className="flex flex-col gap-3">
          {trainJobActive && enginePaused && (
            <div className="flex items-start gap-2 px-3 py-2 rounded-lg border border-amber-500/25 bg-amber-500/10 text-xs text-amber-600 dark:text-amber-400">
              <PauseCircle size={13} className="mt-0.5 flex-shrink-0" />
              {t('trainingStudio.preprocess.enginePaused')}
            </div>
          )}

          <TrainLmForm
            renderLayout={(controls, action) => (
              <Yue2StageCard
                icon={<Cpu size={15} className="text-amber-500" />}
                title={t('trainingStudio.train.lmTitle')}
                done={!!status?.adapterExists}
                action={action}
              >
                <p className="text-xs text-zinc-500 mb-3">{t('trainingStudio.train.lmSubtitle')}</p>
                {controls}
              </Yue2StageCard>
            )}
            capabilities={capabilities}
            value={form}
            vram={trainLmVram}
            onChange={patchForm}
            disabled={jobActive || starting}
            starting={starting}
            onStart={() => void handleStart()}
          />
        </div>

        {/* ── Job area (LM) ────────────────────────────────────────────────── */}
        {/* Gate 5 above already returned for every other kind, so `jobActive`
          here means train-lm or train-dit — the DiT run has its own area. */}
        {jobKind === 'train-lm' && (
          <div className="flex flex-col gap-3">
            <JobProgress />

            {trainLmSkippedLong > 0 && (
              <div className="flex items-start gap-2 px-3 py-2 rounded-lg border border-amber-500/25 bg-amber-500/10 text-xs text-amber-600 dark:text-amber-400">
                <AlertTriangle size={13} className="mt-0.5 flex-shrink-0" />
                {t('trainingStudio.train.skippedLong', { count: trainLmSkippedLong })}
              </div>
            )}

            {/* The step layer arrives long before the second epoch does, so the
              chart is worth showing from the first handful of optimizer steps —
              on a long-epoch run that is the only live feedback there is. The
              stats strip renders from the first frame either way: elapsed time
              is useful before any curve exists. */}
            <div className={`${CARD} flex flex-col gap-2`}>
              <TrainingRunStats />
              {(trainLmEpochs.length >= 2 || trainStepSeries.length >= 2) && (
                <TrainingChart
                  epochs={trainLmEpochs}
                  steps={trainStepSeries}
                  milestones={trainMilestones}
                  target={form.targetLoss}
                  maxEpochs={trainMaxEpochs || form.epochs}
                />
              )}
            </div>

            {/* No ETA tile: the run's only ETA lives in TrainingRunStats above. */}
            {trainLmLast && (
              <div className={`${CARD} grid grid-cols-2 sm:grid-cols-3 gap-3`}>
                <div className="flex flex-col">
                  <span className="text-[10px] uppercase tracking-wide text-zinc-500">
                    {t('trainingStudio.train.epochLoss')}
                  </span>
                  <span className="text-sm font-bold tabular-nums text-zinc-900 dark:text-white">
                    {formatLoss(trainLmLast.loss)}
                  </span>
                </div>
                <div className="flex flex-col">
                  <span className="text-[10px] uppercase tracking-wide text-zinc-500">
                    {t('trainingStudio.train.learningRateShort')}
                  </span>
                  <span className="text-sm font-bold tabular-nums text-zinc-900 dark:text-white">
                    {trainLmLast.lr.toExponential(2)}
                  </span>
                </div>
                <div className="flex flex-col">
                  <span className="text-[10px] uppercase tracking-wide text-zinc-500">
                    {t('trainingStudio.train.gradNorm')}
                  </span>
                  <span className="text-sm font-bold tabular-nums text-zinc-900 dark:text-white">
                    {trainLmLast.gradNorm.toFixed(3)}
                  </span>
                </div>
              </div>
            )}
          </div>
        )}

        {/* ── Done state ───────────────────────────────────────────────────── */}
      {status && <AceLmDoneCard status={status} />}
      </section>

      <AceDitStage
        capabilities={capabilities}
        ditStatus={ditStatus}
        ditStatusLoading={ditStatusLoading}
        ditForm={ditForm}
        ditPreview={ditPreview}
        selectedDatasetId={selectedDatasetId}
        jobActive={jobActive}
        jobKind={jobKind}
        ditJobActive={ditJobActive}
        ditEnginePaused={ditEnginePaused}
        ditStarting={ditStarting}
        patchDitForm={patchDitForm}
        setDitPreview={setDitPreview}
        onStartDit={() => void handleStartDit()}
        onPhase={setPhase}
        otherBackend={otherBackend}
      />
    </div>
  );
};
