// ACE owns its recipe forms, tensor gates and training progress.
// The shared Train panel dispatches here only for the ACE target.
import { aceChips, aceReadiness } from './chips';
import { TRAINING_TARGETS } from '@/components/training-studio/lib/trainingTargets';
import type { TrainingPlugin } from '@/components/training-studio/lib/trainingPluginTypes';
import { useQuery } from '@tanstack/react-query';
import {
  AlertTriangle, Check, Copy, Cpu, Database, FileCode2, Flag, Layers, Loader2, PauseCircle, Target, Waves, XCircle,
} from 'lucide-react';
import React, { useEffect, useRef, useState } from 'react';
import { usePersistedState } from '@/hooks/usePersistedState';
import { useTranslation } from 'react-i18next';
import { trainingQueries } from '@/queries/training-data/queries';
import { runQueries } from '@/queries/training-runs/queries';
import type { TrainDitOptions, TrainLmOptions } from '@/services/trainingApi';
import { assertRecipeWorker, resolveTrainingRecipe } from '@/services/trainingRecipesApi';
import { copyTextThen } from '@/utils/storage/clipboard';
import { formatBytes, formatDecimal } from '@/utils/format/format';
import { useTrainingStore } from '@/stores/trainingStore';
import { useBackendStore } from '@/stores/backendStore';
import { formatDurationMs, totalEpochMs } from '@/utils/training/trainingEta';
import { Yue2StageCard } from '@/components/training-studio/cards/Yue2StageCard';
import { JobProgress } from '@/components/training-studio/panels/JobProgress';
import { TRAIN_DIT_LOKR_DEFAULTS, TrainDitForm, ditStepsPerEpoch, type TrainDitFormState } from '@/components/training-studio/panels/TrainDitForm';
import { TrainingChart } from '@/components/training-studio/charts/TrainingChart';
import { TrainingRunStats } from '@/components/training-studio/charts/TrainingRunStats';
import { TRAIN_LM_DEFAULTS, TrainLmForm, type TrainLmFormState } from '@/components/training-studio/panels/TrainLmForm';
import { aceDitRecipeInput, aceLmRecipeInput, resolveTrainGate } from '@/components/training-studio/lib/trainGates';
import { useActiveTrainingJob } from '@/queries/training-runs/hooks';
import { errorMessage } from '@/utils/format/errorMessage';
import { formatLoss } from '@/utils/format/format';
import { useCopiedFlag } from '@/hooks/useCopyFeedback';
import { CARD } from '@/components/training-studio/lib/yue2CardUi';
import { ACE_DIT_PREVIEW_DEFAULTS, AceDitPreviewPanel, AceDitPreviewSettings } from '@/components/training-studio/runs/AceDitPreviews';
import type { AceDitPreviewOptions } from '@/services/trainingApi';

const STATUS_RELOAD_DEBOUNCE_MS = 400;

export const AceTrainingPage: React.FC = () => {
  const { t } = useTranslation();
  // A backend with no training target of its own (Flash) falls back to this
  // page, but it cannot load what it trains: say so instead of "ready" (#446).
  const otherBackend = useBackendStore(s => {
    const active = s.backends.find(b => b.id === s.activeBackendId);
    return active && active.id !== 'ace' ? active.displayName : null;
  });
  const capabilities = useTrainingStore(s => s.capabilities);
  const datasets = useTrainingStore(s => s.datasets);
  const detail = useTrainingStore(s => s.detail);
  const selectedDatasetId = useTrainingStore(s => s.selectedDatasetId);
  const activeJob = useActiveTrainingJob();
  const storeError = useTrainingStore(s => s.error);
  const trainLmEpochs = useTrainingStore(s => s.trainLmEpochs);
  const trainLmLast = useTrainingStore(s => s.trainLmLast);
  const trainLmSkippedLong = useTrainingStore(s => s.trainLmSkippedLong);
  const trainLmVram = useTrainingStore(s => s.trainLmVram);
  const trainDitEpochs = useTrainingStore(s => s.trainDitEpochs);
  const trainDitLast = useTrainingStore(s => s.trainDitLast);
  const trainStepSeries = useTrainingStore(s => s.trainStepSeries);
  const trainMilestones = useTrainingStore(s => s.trainMilestones);
  const trainMaxEpochs = useTrainingStore(s => s.trainMaxEpochs);
  const openDataset = useTrainingStore(s => s.openDataset);
  const setPhase = useTrainingStore(s => s.setPhase);
  const startTrainLm = useTrainingStore(s => s.startTrainLm);
  const startTrainDit = useTrainingStore(s => s.startTrainDit);
  const trainingWorker = useTrainingStore(s => s.trainingWorker);

  // Both forms survive a page load. Fields added since the save take their
  // defaults; overwrite and resume are per run and start off again.
  const [form, setForm] = usePersistedState<TrainLmFormState>('hs-ace-train-lm-form', TRAIN_LM_DEFAULTS,
    saved => ({ ...TRAIN_LM_DEFAULTS, ...saved, overwrite: false, resumeFromLatest: false }));
  // LoKR remains the initial DiT recipe.
  const [ditForm, setDitForm] = usePersistedState<TrainDitFormState>('hs-ace-train-dit-form', TRAIN_DIT_LOKR_DEFAULTS,
    saved => ({ ...TRAIN_DIT_LOKR_DEFAULTS, ...saved, overwrite: false }));
  const lmRecipeRef = useRef(TRAIN_LM_DEFAULTS);
  const lmRecipe = useQuery(runQueries.recipe<TrainLmFormState>(trainingWorker, 'ace-lm'));
  const ditRecipe = useQuery(runQueries.recipe<TrainDitFormState>(trainingWorker, 'ace-dit'));
  const ditRecipeRef = useRef(TRAIN_DIT_LOKR_DEFAULTS);
  // Checkpoint previews ride beside the recipe (it has no preview fields).
  const [ditPreview, setDitPreview] = usePersistedState<AceDitPreviewOptions>('hs-ace-dit-preview', ACE_DIT_PREVIEW_DEFAULTS,
    saved => ({ ...ACE_DIT_PREVIEW_DEFAULTS, ...saved }));

  // Refresh untouched fields from Node. A field edited while the request is
  // in flight stays local; resets still use the shared recipe seed.
  useEffect(() => {
    const apply = <T extends object>(current: T, seed: T, incoming: T): T => {
      const next = { ...current } as Record<string, unknown>;
      for (const [key, value] of Object.entries(incoming)) {
        if (Object.is((current as Record<string, unknown>)[key], (seed as Record<string, unknown>)[key])) next[key] = value;
      }
      return next as T;
    };
    const lm = lmRecipe.data;
    if (lm) {
      setForm(current => apply(current, lmRecipeRef.current, lm.resolved ?? lm.builtin));
      lmRecipeRef.current = lm.resolved ?? lm.builtin;
    }
    const dit = ditRecipe.data;
    if (dit) {
      setDitForm(current => apply(current, ditRecipeRef.current, dit.resolved ?? dit.builtin));
      ditRecipeRef.current = dit.resolved ?? dit.builtin;
    }
  }, [trainingWorker, lmRecipe.data, ditRecipe.data]);
  const [starting, setStarting] = useState(false);
  const [ditStarting, setDitStarting] = useState(false);
  const [copied, markCopied] = useCopiedFlag();
  const [ditCopied, markDitCopied] = useCopiedFlag();
  const tl = capabilities?.trainLm;
  const jobKind = activeJob?.kind;
  const jobStatus = activeJob?.status;
  const jobActive = jobStatus === 'queued' || jobStatus === 'running';
  const trainJobActive = jobKind === 'train-lm' && jobActive;
  const ditJobActive = jobKind === 'train-dit' && jobActive;

  // The adapter defaults to the dataset's own slug (L12), re-seeded whenever a
  // different dataset is opened. Only a name the user typed picks the ladder's run.
  const slug = detail?.slug ?? '';
  const [ditNameTyped, setDitNameTyped] = useState(false);
  useEffect(() => {
    setDitNameTyped(false);
    if (slug) setForm(f => ({ ...f, adapterName: slug }));
    if (slug) setDitForm(f => ({ ...f, adapterName: slug }));
  }, [slug]);

  // Only form inputs debounce. Query owns the status and its pending/error state.
  const { lmSize, adapterName } = form;
  const ditAdapterName = ditForm.adapterName;
  const [debounced, setDebounced] = useState({ lmSize, adapterName, ditAdapterName });
  useEffect(() => {
    const handle = window.setTimeout(() => setDebounced({ lmSize, adapterName, ditAdapterName }), STATUS_RELOAD_DEBOUNCE_MS);
    return () => window.clearTimeout(handle);
  }, [lmSize, adapterName, ditAdapterName]);
  const lmQuery = useQuery({ ...trainingQueries.trainLmStatus(trainingWorker, selectedDatasetId ?? '', {
    lmSize: debounced.lmSize, adapterName: debounced.adapterName.trim() || undefined }), enabled: !!selectedDatasetId });
  const ditQuery = useQuery({ ...trainingQueries.trainDitStatus(trainingWorker, selectedDatasetId ?? '', {
    adapterName: debounced.ditAdapterName.trim() || undefined }), enabled: !!selectedDatasetId });
  const error = storeError || lmQuery.error?.message || ditQuery.error?.message || lmRecipe.error?.message || ditRecipe.error?.message || null;
  const trainLmStatus = lmQuery.data ?? null;
  const trainDitStatus = ditQuery.data ?? null;
  // The run picked in the ladder, forgotten when the worker, dataset or typed name changes.
  const [ditPick, setDitPick] = useState({ key: '', run: '' });
  const ditTypedName = ditNameTyped ? debounced.ditAdapterName.trim() : '';
  const ditPickKey = `${trainingWorker ?? ''}|${selectedDatasetId}|${ditTypedName}`;
  const ditRun = !ditJobActive && ditPick.key === ditPickKey ? ditPick.run : '';
  const ditRunQuery = useQuery({ ...trainingQueries.trainDitStatus(trainingWorker, selectedDatasetId ?? '', { run: ditRun }), enabled: !!selectedDatasetId && !!ditRun });
  /** What the finished-run card describes: the picked run, else the form's. */
  const ditShown = ditRun ? ditRunQuery.data ?? null : trainDitStatus;
  const trainLmLoading = lmQuery.isPending;
  const trainDitLoading = ditQuery.isPending;
  const statusPending = lmQuery.isPending || lmSize !== debounced.lmSize || adapterName !== debounced.adapterName;
  const ditStatusPending = ditQuery.isPending || ditAdapterName !== debounced.ditAdapterName;
  const patchForm = (patch: Partial<TrainLmFormState>) => setForm(f => ({ ...f, ...patch }));
  const patchDitForm = (patch: Partial<TrainDitFormState>) => {
    // Method and adapter-type swaps resend the name unchanged; that is not typing.
    if (patch.adapterName !== undefined && patch.adapterName !== ditForm.adapterName) setDitNameTyped(true);
    setDitForm(f => ({ ...f, ...patch }));
  };

  const handleStart = async () => {
    setStarting(true);
    try {
      const recipe = await resolveTrainingRecipe<TrainLmFormState>('ace-lm', aceLmRecipeInput(form, trainLmStatus?.variantKey));
      assertRecipeWorker(recipe);
      if (useTrainingStore.getState().selectedDatasetId !== selectedDatasetId) {
        throw new Error(t('trainingStudio.ace.datasetChanged', 'Dataset changed while the recipe was resolved. Review the form and start again.'));
      }
      await startTrainLm(recipe.execution as TrainLmOptions);
    } catch (err) { useTrainingStore.setState({ error: errorMessage(err) }); } finally { setStarting(false); }
  };

  const handleStartDit = async () => {
    setDitStarting(true);
    setDitPick({ key: '', run: '' });
    try {
      const recipe = await resolveTrainingRecipe<TrainDitFormState>('ace-dit', aceDitRecipeInput(ditForm, trainDitStatus?.variantKey), ditForm.adapterType);
      assertRecipeWorker(recipe);
      if (useTrainingStore.getState().selectedDatasetId !== selectedDatasetId) {
        throw new Error(t('trainingStudio.ace.datasetChanged', 'Dataset changed while the recipe was resolved. Review the form and start again.'));
      }
      await startTrainDit({ ...(recipe.execution as TrainDitOptions), preview: ditPreview });
    } catch (err) { useTrainingStore.setState({ error: errorMessage(err) }); } finally { setDitStarting(false); }
  };

  const copyAdapterDir = () => {
    const dir = trainLmStatus?.adapterDir;
    if (!dir) return;
    copyTextThen(dir, markCopied); // the path is selectable on screen anyway
  };

  const copyDitAdapterDir = () => {
    const dir = ditShown?.adapterDir;
    if (!dir) return;
    copyTextThen(dir, markDitCopied); // the path is selectable on screen anyway
  };

  const header = (
    <div className="flex items-start gap-3">
      <Cpu size={18} className="text-amber-500 mt-0.5 flex-shrink-0" />
      <div className="min-w-0">
        <h2 className="text-sm font-bold text-zinc-900 dark:text-white">{t('trainingStudio.train.title')}</h2>
        <p className="text-xs text-zinc-600 dark:text-zinc-400 mt-0.5">{t('trainingStudio.train.subtitle')}</p>
      </div>
    </div>
  );

  // The gates below are decided by resolveTrainGate (trainGates.ts), which pins
  // their order per target; each branch only renders its page.
  const gate = resolveTrainGate({
    target: 'ace', section: 'train', hasSelectedDataset: !!selectedDatasetId, loaded: !!detail && !!capabilities,
    binaryAvailable: !!tl?.available, built: !!detail?.builtAt && !!detail.datasetJsonPath,
    statusPending: !trainLmStatus && (trainLmLoading || statusPending),
    noVariant: !!trainLmStatus && trainLmStatus.variantKey === '',
    jobActive, jobKind,
  });

  // ── Gate 1: no dataset selected ─────────────────────────────────────────
  if (gate === 'pick-dataset') {
    return (
      <div className="flex flex-col gap-4">
        {header}
        <div className={`${CARD} flex flex-col gap-3`}>
          <p className="text-sm text-zinc-600 dark:text-zinc-400">{t('trainingStudio.train.pickDataset')}</p>
          <div className="grid grid-cols-[repeat(auto-fill,minmax(240px,1fr))] gap-2">
            {datasets.map(ds => (
              <button
                key={ds.id}
                onClick={() => void openDataset(ds.id)}
                className="flex items-center gap-2 px-3 py-2 rounded-lg border border-zinc-200 dark:border-white/10 hover:border-amber-500/40 text-left transition-colors"
              >
                <Database size={14} className="text-amber-500 flex-shrink-0" />
                <span className="flex-1 min-w-0">
                  <span className="block text-sm font-semibold text-zinc-900 dark:text-white truncate">{ds.name}</span>
                  <span className="block text-[11px] text-zinc-500 truncate">
                    {ds.builtAt
                      ? t('trainingStudio.list.samples', { count: ds.sampleCount })
                      : t('trainingStudio.list.notBuilt')}
                  </span>
                </span>
              </button>
            ))}
          </div>
        </div>
      </div>
    );
  }

  if (gate === 'loading' || !detail || !capabilities) {
    return (
      <div className="flex items-center justify-center py-20 text-zinc-500 text-sm">
        <Loader2 size={18} className="animate-spin mr-2" /> …
      </div>
    );
  }

  // ── Gate 2: no ace-train binary ─────────────────────────────────────────
  if (gate === 'no-binary') {
    return (
      <div className="flex flex-col gap-4">
        {header}
        <div className="rounded-xl border border-red-500/25 bg-red-500/10 p-5 flex items-start gap-2 text-sm text-red-500 dark:text-red-400">
          <XCircle size={16} className="mt-0.5 flex-shrink-0" />
          {t('trainingStudio.train.noBinary')}
        </div>
      </div>
    );
  }

  // ── Gate 3: not built ───────────────────────────────────────────────────
  if (gate === 'needs-build') {
    return (
      <div className="flex flex-col gap-4">
        {header}
        <div className="rounded-xl border border-amber-500/25 bg-amber-500/10 p-5 flex flex-col items-start gap-3">
          <div className="flex items-start gap-2 text-sm text-amber-600 dark:text-amber-400">
            <AlertTriangle size={16} className="mt-0.5 flex-shrink-0" />
            {t('trainingStudio.train.needsBuild')}
          </div>
          <button
            onClick={() => setPhase('dataset')}
            className="px-3 py-1.5 rounded-lg text-xs font-semibold bg-amber-500/15 border border-amber-500/25 text-amber-600 dark:text-amber-400 hover:bg-amber-500/25 transition-colors"
          >
            {t('trainingStudio.preprocess.goToDataset')}
          </button>
        </div>
      </div>
    );
  }

  // Status still in flight on first open — deciding gate 4 needs it. Covers the
  // debounce window too (statusPending), not just the request itself.
  if (gate === 'status-loading') {
    return (
      <div className="flex items-center justify-center py-20 text-zinc-500 text-sm">
        <Loader2 size={18} className="animate-spin mr-2" /> …
      </div>
    );
  }

  // ── Gate 4: no preprocessed tensors ─────────────────────────────────────
  // Only when the status actually loaded — a failed read must not masquerade
  // as "you never preprocessed".
  if (gate === 'needs-preprocess') {
    return (
      <div className="flex flex-col gap-4">
        {header}
        <div className="rounded-xl border border-amber-500/25 bg-amber-500/10 p-5 flex flex-col items-start gap-3">
          <div className="flex items-start gap-2 text-sm text-amber-600 dark:text-amber-400">
            <AlertTriangle size={16} className="mt-0.5 flex-shrink-0" />
            {t('trainingStudio.train.needsPreprocess')}
          </div>
          <button
            onClick={() => setPhase('preprocess')}
            className="px-3 py-1.5 rounded-lg text-xs font-semibold bg-amber-500/15 border border-amber-500/25 text-amber-600 dark:text-amber-400 hover:bg-amber-500/25 transition-colors"
          >
            {t('trainingStudio.train.goToPreprocess')}
          </button>
        </div>
      </div>
    );
  }

  // ── Gate 5: another kind of job owns this dataset ───────────────────────
  // train-dit is NOT "another kind" — it is the second card on this very panel.
  if (gate === 'other-job') {
    return (
      <div className="flex flex-col gap-4">
        {header}
        <div className="flex items-start gap-2 px-3 py-2 rounded-lg border border-amber-500/25 bg-amber-500/10 text-xs text-amber-600 dark:text-amber-400">
          <PauseCircle size={13} className="mt-0.5 flex-shrink-0" />
          {t('trainingStudio.train.otherJobRunning')}
        </div>
        <JobProgress />
      </div>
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
      {header}

      <div className="flex items-center gap-2 text-[11px] text-zinc-500">
        <Database size={12} className="text-amber-500 flex-shrink-0" />
        <span className="font-semibold text-zinc-700 dark:text-zinc-300 truncate">{detail.name}</span>
        {status?.tensorsDir && (
          <span className="font-mono truncate" title={status.tensorsDir}>{status.tensorsDir}</span>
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
        <div className="px-3 py-2 rounded-lg border border-red-500/25 bg-red-500/10 text-xs text-red-500 dark:text-red-400">{error}</div>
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
          renderLayout={(controls, action) => <Yue2StageCard
            icon={<Cpu size={15} className="text-amber-500" />} title={t('trainingStudio.train.lmTitle')}
            done={!!status?.adapterExists} action={action}>
            <p className="text-xs text-zinc-500 mb-3">{t('trainingStudio.train.lmSubtitle')}</p>
            {controls}
          </Yue2StageCard>}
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
                <span className="text-[10px] uppercase tracking-wide text-zinc-500">{t('trainingStudio.train.epochLoss')}</span>
                <span className="text-sm font-bold tabular-nums text-zinc-900 dark:text-white">{formatLoss(trainLmLast.loss)}</span>
              </div>
              <div className="flex flex-col">
                <span className="text-[10px] uppercase tracking-wide text-zinc-500">{t('trainingStudio.train.learningRateShort')}</span>
                <span className="text-sm font-bold tabular-nums text-zinc-900 dark:text-white">{trainLmLast.lr.toExponential(2)}</span>
              </div>
              <div className="flex flex-col">
                <span className="text-[10px] uppercase tracking-wide text-zinc-500">{t('trainingStudio.train.gradNorm')}</span>
                <span className="text-sm font-bold tabular-nums text-zinc-900 dark:text-white">{trainLmLast.gradNorm.toFixed(3)}</span>
              </div>
            </div>
          )}
        </div>
      )}

      {/* ── Done state ───────────────────────────────────────────────────── */}
      {status?.adapterExists && (
        <div className={`${CARD} flex flex-col gap-3 border-emerald-500/30`}>
          <div className="flex items-center gap-2">
            <Check size={15} className="text-emerald-500 flex-shrink-0" />
            <h3 className="text-sm font-bold text-zinc-900 dark:text-white">{t('trainingStudio.train.done')}</h3>
            {status.stoppedOnTarget && (
              <span className="flex items-center gap-1 text-[10px] font-semibold px-1.5 py-0.5 rounded-full border text-emerald-500 bg-emerald-500/10 border-emerald-500/20">
                <Target size={10} /> {t('trainingStudio.train.stoppedOnTarget')}
              </span>
            )}
          </div>

          <div className="flex items-center gap-2">
            <code className="flex-1 min-w-0 truncate font-mono text-[11px] text-zinc-600 dark:text-zinc-400" title={status.adapterDir}>
              {status.adapterDir}
            </code>
            <button
              onClick={copyAdapterDir}
              className="p-1.5 rounded-lg text-zinc-500 hover:text-amber-500 hover:bg-amber-500/10 transition-colors flex-shrink-0"
              title={status.adapterDir}
            >
              {copied ? <Check size={13} className="text-emerald-500" /> : <Copy size={13} />}
            </button>
          </div>

          <div className="flex items-center gap-3 flex-wrap text-[11px] text-zinc-600 dark:text-zinc-400">
            {status.finalLoss >= 0 && (
              <span className="tabular-nums">
                {t('trainingStudio.train.finalLoss')}: <strong>{formatLoss(status.finalLoss)}</strong>
              </span>
            )}
            {status.epochsRun > 0 && (
              <>
                <span className="text-zinc-400 dark:text-zinc-600">·</span>
                <span className="tabular-nums">
                  {t('trainingStudio.train.epochsRun')}: <strong>{status.epochsRun}</strong>
                </span>
              </>
            )}
            {/* Time taken, summed from the persisted per-epoch durations — the
                job (and its startedAt) is long gone by the time this card is
                read off disk. Train stage only; extract/export are not in it. */}
            {totalEpochMs(status.epochs) > 0 && (
              <>
                <span className="text-zinc-400 dark:text-zinc-600">·</span>
                <span className="tabular-nums">
                  {t('trainingStudio.train.timeTaken')}: <strong>{formatDurationMs(totalEpochMs(status.epochs))}</strong>
                </span>
              </>
            )}
            {status.adapterBytes > 0 && (
              <>
                <span className="text-zinc-400 dark:text-zinc-600">·</span>
                <span className="tabular-nums">{formatBytes(status.adapterBytes)}</span>
              </>
            )}
            {status.lmSize && (
              <>
                <span className="text-zinc-400 dark:text-zinc-600">·</span>
                <span>{status.lmSize}</span>
              </>
            )}
          </div>

          {/* Done state: only the epoch series survives to disk, so no step
              layer here — TrainingChart degrades to the epoch + MA5 curves. */}
          {status.epochs.length >= 2 && (
            <TrainingChart
              epochs={status.epochs}
              milestones={status.milestones}
              target={status.targetLoss}
              maxEpochs={status.epochsRun}
            />
          )}

          {status.milestones.length > 0 && (
            <div className="flex flex-col gap-1">
              <span className="text-[10px] uppercase tracking-wide text-zinc-500">{t('trainingStudio.train.milestones')}</span>
              <div className="flex items-center gap-2 flex-wrap">
                {status.milestones.map(m => (
                  <span
                    key={m.path}
                    title={m.path}
                    className="flex items-center gap-1 text-[10px] font-semibold px-1.5 py-0.5 rounded-full border text-sky-500 bg-sky-500/10 border-sky-500/20 tabular-nums"
                  >
                    <Flag size={10} /> {formatDecimal(m.loss, 1)} · #{m.epoch}
                  </span>
                ))}
              </div>
            </div>
          )}

          <p className="text-xs text-emerald-600 dark:text-emerald-400">{t('trainingStudio.train.visibleNow')}</p>
        </div>
      )}

      </section>

      <section data-training-stage="dit" className="flex flex-col gap-3">
      {/* ── DiT card ─────────────────────────────────────────────────────── */}
      <div className="flex flex-col gap-3">

        {/* Gates, first failing one wins (§5.2). Gates 2 and 4 above already
            cover the common cases for the LM card; these keep the DiT card
            honest on its own capability block and its own variant read. */}
        {!capabilities.trainDit?.available ? (
          <div className="flex items-start gap-2 px-3 py-2 rounded-lg border border-red-500/25 bg-red-500/10 text-xs text-red-500 dark:text-red-400">
            <XCircle size={13} className="mt-0.5 flex-shrink-0" />
            {t('trainingStudio.train.dit.noBinary')}
          </div>
        ) : !ditStatus ? (
          <div className="flex items-center gap-2 px-3 py-2 text-xs text-zinc-500">
            <Loader2 size={13} className="animate-spin flex-shrink-0" />
            {ditStatusLoading ? '…' : t('trainingStudio.train.dit.statusUnavailable')}
          </div>
        ) : ditStatus.variantKey === '' ? (
          <div className="flex flex-col items-start gap-3">
            <div className="flex items-start gap-2 px-3 py-2 rounded-lg border border-amber-500/25 bg-amber-500/10 text-xs text-amber-600 dark:text-amber-400">
              <AlertTriangle size={13} className="mt-0.5 flex-shrink-0" />
              {t('trainingStudio.train.dit.needsPreprocess')}
            </div>
            <button
              onClick={() => setPhase('preprocess')}
              className="px-3 py-1.5 rounded-lg text-xs font-semibold bg-amber-500/15 border border-amber-500/25 text-amber-600 dark:text-amber-400 hover:bg-amber-500/25 transition-colors"
            >
              {t('trainingStudio.train.goToPreprocess')}
            </button>
          </div>
        ) : jobActive && jobKind !== 'train-dit' ? (
          <div className="flex items-start gap-2 px-3 py-2 rounded-lg border border-amber-500/25 bg-amber-500/10 text-xs text-amber-600 dark:text-amber-400">
            <PauseCircle size={13} className="mt-0.5 flex-shrink-0" />
            {t('trainingStudio.train.dit.otherJobRunning')}
          </div>
        ) : null}

        {ditJobActive && ditEnginePaused && (
          <div className="flex items-start gap-2 px-3 py-2 rounded-lg border border-amber-500/25 bg-amber-500/10 text-xs text-amber-600 dark:text-amber-400">
            <PauseCircle size={13} className="mt-0.5 flex-shrink-0" />
            {t('trainingStudio.preprocess.enginePaused')}
          </div>
        )}

        {/* Pre-flight provenance, the DiT twin of the LM card's codes strip:
            sampleCount says how many cached songs will actually train, and
            channelStats decides whether the default-ON Channel balance switch
            does anything at all (a missing channel_stats.json disables it
            silently, plan §3.1). Neither had a reader before. */}
        {ditStatus && ditStatus.variantKey !== '' && (
          <div className="flex flex-col gap-1">
            <div className="flex flex-wrap items-center gap-2 text-[11px] text-zinc-500">
              <span className="tabular-nums font-semibold text-zinc-700 dark:text-zinc-300">
                {ditStatus.sampleCount}
              </span>
              <span>{t('trainingStudio.train.dit.cachedSongs')}</span>
              <span className="text-zinc-400 dark:text-zinc-600">·</span>
              <span>{t('trainingStudio.train.dit.minVram')}</span>
            </div>
            {!ditStatus.channelStats && (
              <div className="flex items-start gap-2 text-[11px] text-amber-600 dark:text-amber-400">
                <AlertTriangle size={12} className="mt-0.5 flex-shrink-0" />
                {t('trainingStudio.train.dit.channelStatsMissing')}
              </div>
            )}
          </div>
        )}

        <TrainDitForm
          renderLayout={(controls, action) => <Yue2StageCard
            icon={<Waves size={15} className="text-amber-500" />} title={t('trainingStudio.train.dit.title')}
            done={!!ditStatus?.adapterExists} action={action}>
            <p className="text-xs text-zinc-500 mb-3">{t('trainingStudio.train.dit.subtitle')}</p>
            {controls}
          </Yue2StageCard>}
          value={ditForm}
          onChange={patchDitForm}
          hasLmCodes={ditStatus?.hasLmCodes}
          ditModel={ditStatus?.ditModel ?? ''}
          sampleCount={ditStatus?.sampleCount ?? 0}
          disabled={
            jobActive || ditStarting || !capabilities.trainDit?.available || !ditStatus ||
            ditStatus.variantKey === ''
          }
          starting={ditStarting}
          onStart={() => void handleStartDit()}
        />
        {selectedDatasetId && <AceDitPreviewSettings datasetId={selectedDatasetId} value={ditPreview} onChange={setDitPreview}
          stepsPerEpoch={ditStepsPerEpoch(ditStatus?.sampleCount ?? 0, ditForm.batch, ditForm.gradAccum)}
          disabled={jobActive || ditStarting} />}
      </div>

      {/* ── Job area (DiT) ───────────────────────────────────────────────── */}
      {jobKind === 'train-dit' && (
        <div className="flex flex-col gap-3">
          <JobProgress />

          <div className={`${CARD} flex flex-col gap-2`}>
            <TrainingRunStats />
            {(trainDitEpochs.length >= 2 || trainStepSeries.length >= 2) && (
              <TrainingChart
                epochs={trainDitEpochs}
                steps={trainStepSeries}
                milestones={trainMilestones}
                target={ditForm.targetLoss}
                maxEpochs={trainMaxEpochs || ditForm.epochs}
              />
            )}
          </div>

          {trainDitLast && (
            <div className={`${CARD} grid grid-cols-2 sm:grid-cols-4 gap-3`}>
              <div className="flex flex-col">
                <span className="text-[10px] uppercase tracking-wide text-zinc-500">{t('trainingStudio.train.dit.epochLoss')}</span>
                <span className="text-sm font-bold tabular-nums text-zinc-900 dark:text-white">{formatLoss(trainDitLast.loss)}</span>
              </div>
              <div className="flex flex-col">
                <span className="text-[10px] uppercase tracking-wide text-zinc-500">{t('trainingStudio.train.dit.ma5')}</span>
                <span className="text-sm font-bold tabular-nums text-zinc-900 dark:text-white">
                  {trainDitLast.ma5 > 0 ? formatLoss(trainDitLast.ma5) : '—'}
                </span>
              </div>
              <div className="flex flex-col">
                <span className="text-[10px] uppercase tracking-wide text-zinc-500">{t('trainingStudio.train.learningRateShort')}</span>
                <span className="text-sm font-bold tabular-nums text-zinc-900 dark:text-white">{trainDitLast.lr.toExponential(2)}</span>
              </div>
              <div className="flex flex-col">
                <span className="text-[10px] uppercase tracking-wide text-zinc-500">{t('trainingStudio.train.dit.gradNorm')}</span>
                <span className="text-sm font-bold tabular-nums text-zinc-900 dark:text-white">{trainDitLast.gradNorm.toFixed(3)}</span>
              </div>
              <div className="flex flex-col">
                <span className="text-[10px] uppercase tracking-wide text-zinc-500">{t('trainingStudio.train.dit.cropFrames')}</span>
                <span className="text-sm font-bold tabular-nums text-zinc-900 dark:text-white">
                  {trainDitLast.crop > 0 ? trainDitLast.crop : '—'}
                </span>
              </div>
              <div className="flex flex-col">
                <span className="text-[10px] uppercase tracking-wide text-zinc-500">{t('trainingStudio.train.dit.trainedLayers')}</span>
                <span className="text-sm font-bold tabular-nums text-zinc-900 dark:text-white">
                  {trainDitLast.layers > 0 ? trainDitLast.layers : '—'}
                </span>
              </div>
              {/* No ETA tile — TrainingRunStats above the chart owns it. */}
            </div>
          )}
        </div>
      )}

      {selectedDatasetId && <AceDitPreviewPanel datasetId={selectedDatasetId} adapterName={ditTypedName || undefined} run={ditRun} onSelectRun={run => setDitPick({ key: ditPickKey, run })} worker={trainingWorker} jobActive={ditJobActive} />}

      {/* ── DiT done state ───────────────────────────────────────────────── */}
      {ditShown?.adapterExists && (
        <div className={`${CARD} flex flex-col gap-3 border-emerald-500/30`}>
          <div className="flex items-center gap-2 flex-wrap">
            <Check size={15} className="text-emerald-500 flex-shrink-0" />
            <h3 className="text-sm font-bold text-zinc-900 dark:text-white">{t('trainingStudio.train.dit.done')}</h3>
            {ditShown.stoppedOnTarget && (
              <span className="flex items-center gap-1 text-[10px] font-semibold px-1.5 py-0.5 rounded-full border text-emerald-500 bg-emerald-500/10 border-emerald-500/20">
                <Target size={10} /> {t('trainingStudio.train.dit.stoppedOnTarget')}
              </span>
            )}
            {ditShown.partialDepth && (
              <span
                className="flex items-center gap-1 text-[10px] font-semibold px-1.5 py-0.5 rounded-full border text-amber-600 dark:text-amber-400 bg-amber-500/10 border-amber-500/20"
                title={t('trainingStudio.train.dit.partialDepth')}
              >
                <Layers size={10} /> {t('trainingStudio.train.dit.partialDepth')}
              </span>
            )}
          </div>

          <div className="flex items-center gap-2">
            <code className="flex-1 min-w-0 truncate font-mono text-[11px] text-zinc-600 dark:text-zinc-400" title={ditShown.adapterDir}>
              {ditShown.adapterDir}
            </code>
            <button
              onClick={copyDitAdapterDir}
              className="p-1.5 rounded-lg text-zinc-500 hover:text-amber-500 hover:bg-amber-500/10 transition-colors flex-shrink-0"
              title={ditShown.adapterDir}
            >
              {ditCopied ? <Check size={13} className="text-emerald-500" /> : <Copy size={13} />}
            </button>
          </div>

          <div className="flex items-center gap-3 flex-wrap text-[11px] text-zinc-600 dark:text-zinc-400">
            {ditShown.finalLoss >= 0 && (
              <span className="tabular-nums">
                {t('trainingStudio.train.dit.finalLoss')}: <strong>{formatLoss(ditShown.finalLoss)}</strong>
              </span>
            )}
            {ditShown.bestLoss >= 0 && (
              <>
                <span className="text-zinc-400 dark:text-zinc-600">·</span>
                <span className="tabular-nums">
                  {t('trainingStudio.train.dit.bestLoss')}: <strong>{formatLoss(ditShown.bestLoss)}</strong>
                </span>
              </>
            )}
            {ditShown.epochsRun > 0 && (
              <>
                <span className="text-zinc-400 dark:text-zinc-600">·</span>
                <span className="tabular-nums">
                  {t('trainingStudio.train.dit.epochsRun')}: <strong>{ditShown.epochsRun}</strong>
                </span>
              </>
            )}
            {totalEpochMs(ditShown.epochs) > 0 && (
              <>
                <span className="text-zinc-400 dark:text-zinc-600">·</span>
                <span className="tabular-nums">
                  {t('trainingStudio.train.timeTaken')}: <strong>{formatDurationMs(totalEpochMs(ditShown.epochs))}</strong>
                </span>
              </>
            )}
            {ditShown.crop > 0 && (
              <>
                <span className="text-zinc-400 dark:text-zinc-600">·</span>
                <span className="tabular-nums">
                  {t('trainingStudio.train.dit.cropFrames')}: <strong>{ditShown.crop}</strong>
                </span>
              </>
            )}
            {ditShown.layers > 0 && (
              <>
                <span className="text-zinc-400 dark:text-zinc-600">·</span>
                <span className="tabular-nums">
                  {t('trainingStudio.train.dit.trainedLayers')}: <strong>{ditShown.layers}</strong>
                </span>
              </>
            )}
            {ditShown.adapterBytes > 0 && (
              <>
                <span className="text-zinc-400 dark:text-zinc-600">·</span>
                <span className="tabular-nums">{formatBytes(ditShown.adapterBytes)}</span>
              </>
            )}
          </div>

          {ditShown.epochs.length >= 2 && (
            <TrainingChart
              epochs={ditShown.epochs}
              milestones={ditShown.milestones}
              target={ditShown.targetLoss}
              maxEpochs={ditShown.epochsRun}
            />
          )}

          {ditShown.milestones.length > 0 && (
            <div className="flex flex-col gap-1">
              <span className="text-[10px] uppercase tracking-wide text-zinc-500">{t('trainingStudio.train.dit.milestones')}</span>
              <div className="flex items-center gap-2 flex-wrap">
                {ditShown.milestones.map(m => (
                  <span
                    key={m.path}
                    title={m.path}
                    className="flex items-center gap-1 text-[10px] font-semibold px-1.5 py-0.5 rounded-full border text-sky-500 bg-sky-500/10 border-sky-500/20 tabular-nums"
                  >
                    <Flag size={10} /> {formatDecimal(m.loss, 1)} · #{m.epoch}
                  </span>
                ))}
              </div>
            </div>
          )}

          {otherBackend ? (
            <p className="text-xs text-amber-600 dark:text-amber-400">
              {t('trainingStudio.train.dit.otherBackend', { backend: otherBackend })}
            </p>
          ) : (
            <p className="text-xs text-emerald-600 dark:text-emerald-400">{t('trainingStudio.train.dit.visibleNow')}</p>
          )}
        </div>
      )}
      </section>
    </div>
  );
};

export const acePlugin: TrainingPlugin = {
  ...TRAINING_TARGETS.ace,
  chips: aceChips,
  readiness: aceReadiness,
  renderTrain: () => <AceTrainingPage />,
};
