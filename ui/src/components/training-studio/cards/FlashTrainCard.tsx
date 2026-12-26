// FlashTrainCard.tsx — the Flash LM train page, laid out like YuE2's joint
// card: presets, device, every recipe flag under Advanced with the recipe that
// passed as the defaults, checkpoint previews at every saved rung, Start, Stop
// and Resume, the live loss chart and the run's ladder. Pure: the form state is
// here, the commands and the status come from useFlashController.
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { Loader2, Play } from 'lucide-react';
import { useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import {
  FLASH_JOINT_PARALLEL_PREVIEW_MIN_VRAM_MB, FLASH_JOINT_TRAIN_MIN_VRAM_MB, flashJointTrainingFits, type FlashDitMode,
  FLASH_ADAPTER_TYPES, FLASH_HOT_APPROVED, FLASH_RECIPE_DEFAULTS, FLASH_LEGACY_ABC_SETTINGS, FLASH_PREVIEW_DEFAULTS, FLASH_PRESET_HEARD, FLASH_PRESET_IDS, FLASH_PRESET_PASSES, flashLatentEncoderFor, flashPassesForSteps, flashPreparationNeeded, type FlashPreviewOptions, type FlashRecipe, type FlashStepStats,
} from '../../../../../server/src/contracts/flashTraining';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { Toggle } from '@/components/shared/controls/Toggle';
import { Yue2SplitChart } from '@/components/training-studio/charts/Yue2SplitChart';
import { TrainingEtaLine } from '@/components/training-studio/charts/TrainingEtaLine';
import {
  FLASH_FIELDS, flashActivePreset, flashAdapterBytes, flashChanged, flashDefaults, flashFormKey, flashHotRecipe, flashPlanScoreDefault, flashParallelNeedGb,
  flashPresetEdits, flashPresetLoad, flashPresetSnapshot, flashStoredEdits, flashRecipeError, flashRecipeOf, flashTrainRequest, type FlashEdits, type FlashNumericKey,
} from '@/components/training-studio/lib/flashRecipe';
import { trainingRunEta } from '@/components/training-studio/lib/trainingRunEta';
import { ChangedSettingsRow, useNamedPresets, UserPresetRow } from '@/components/training-studio/lib/trainingUserPresets';
import { PreviewField, TrainingPresetChoice, TrainingPreviewSettings, TrainingRunPicker } from '@/components/training-studio/panels/TrainingPreviewPanel';
import { FlashCheckpointLadder } from '@/components/training-studio/runs/FlashCheckpointLadder';
import { FlashTargetSummary } from '@/components/training-studio/runs/FlashTargetSummary';
import type { FlashTrainingView } from '@/components/training-studio/hooks/useFlashController';
import { usePersistedState } from '@/hooks/usePersistedState';
import { runQueries, trainingWritePlan } from '@/queries/training-runs/queries';
import { trainingQueries } from '@/queries/training-data/queries';
import { useActiveTrainingJob } from '@/queries/training-runs/hooks';
import { useTrainingStore } from '@/stores/trainingStore';
import { setBackendParamFor } from '@/stores/globalParamsStore';
import { errorMessage } from '@/utils/format/errorMessage';
import { formatMB } from '@/utils/training/yue2AdapterSize';
import { TrainingRunPanel } from './Yue2StageCard';
import { dispatchFlashBatch, jobStreamUrl, type TrainingStreamEvent } from '@/services/trainingApi';
import { subscribeEventSource } from '@/services/sharedEventSource';
import type { Yue2Point } from '@/components/training-studio/lib/yue2ChartData';

const INPUT = 'w-full px-3 py-2 rounded-xl bg-zinc-100 dark:bg-zinc-800 border border-zinc-300 dark:border-white/10 text-sm text-zinc-800 dark:text-zinc-200 outline-none focus:border-amber-500/50 focus:ring-1 focus:ring-amber-500/20 disabled:opacity-50';
const BUTTON = 'px-4 py-2 rounded-lg text-xs font-semibold bg-amber-500 text-black hover:bg-amber-400 disabled:opacity-40 flex items-center gap-2';
const FIELD = Object.fromEntries(FLASH_FIELDS.map(f => [f.key, f])) as Record<FlashNumericKey, typeof FLASH_FIELDS[number]>;
/** Shown first; the rest sit under Advanced. */
const ADVANCED: FlashNumericKey[] = ['weightDecay', 'warmup', 'window', 'seed', 'holdout', 'historyDropout', 'abcDropout', 'scoreEvery'];
/** What a saved preset must not carry over: nothing is per machine in this form. */
const NO_EXCLUDED: ReadonlySet<string> = new Set();

type PreviewEdits = Partial<FlashPreviewOptions>;

export function FlashTrainCard({ view }: { view: FlashTrainingView }) {
  const { t } = useTranslation();
  const { status, datasetId, busy, training } = view;
  // Until the first edit, read the previous form with the defaults it was saved against.
  const [formEdits, setFormEdits] = usePersistedState<FlashEdits | null>(flashFormKey(datasetId), null);
  const [previewEdits, setPreviewEdits] = usePersistedState<PreviewEdits>(`hs-flash-preview-edits:${datasetId}`, {});
  const [gpuUuid, setGpuUuid] = usePersistedState<string>(`hs-flash-gpu:${datasetId}`, '');
  const [lmPick, setLmPick] = useState('');
  const [resumeRun, setResumeRun] = useState('');
  /** Edits to the picked run's resume, apart from the new-run form's. */
  const [resumeEdits, setResumeEdits] = useState<FlashEdits>({});
  const [trainDit, setTrainDit] = useState(true);
  const [ditModePick, setDitModePick] = useState<FlashDitMode>();
  const [ditRun, setDitRun] = useState('');
  const job = useActiveTrainingJob();
  const worker = useTrainingStore(s => s.trainingWorker);
  // A batch draft (Train multiple…) turns this card into the recipe editor for every ticked dataset.
  const batchDraft = useTrainingStore(s => s.yue2BatchDraft);
  const setBatchDraft = useTrainingStore(s => s.setYue2BatchDraft);
  const startFlashBatch = useTrainingStore(s => s.startFlashBatch);
  const batch = !!batchDraft?.length;
  // Run on: a batch started here can train on a training worker instead (pushed there, its
  // runs copied back by the mirror). Single runs stay on this PC: the card reads this PC's status.
  const client = useQueryClient();
  const workersQuery = useQuery({ ...trainingQueries.workers(), enabled: batch && !worker });
  const workers = workersQuery.data ?? [];
  const [runOn, setRunOn] = useState('');
  const [dispatching, setDispatching] = useState(false);
  const [flashCharts, setFlashCharts] = useState<{ plan: Yue2Point[]; planScore: Yue2Point[]; planTotal?: number; lm: (Yue2Point & { adapterNorm?: number })[]; dit: (Yue2Point & { adapterNorm?: number })[]; vram?: number; trainer?: 'lm' | 'dit' }>({ plan: [], planScore: [], lm: [], dit: [] });
  useEffect(() => {
    setFlashCharts({ plan: [], planScore: [], lm: [], dit: [] });
    if (!job || job.kind !== 'flash-train' || job.datasetId !== datasetId || !['queued', 'running'].includes(job.status)) return;
    return subscribeEventSource(jobStreamUrl(job.id, { worker }), { message: data => {
      try {
        const ev = JSON.parse(data) as TrainingStreamEvent & FlashStepStats;
        // Both independent trainers report "training"; the metric identifies the model.
        if (ev.type === 'progress' && ev.phase !== 'training' && ev.phase !== 'music-training') {
          setFlashCharts(old => old.trainer ? { ...old, trainer: undefined } : old);
          return;
        }
        if (ev.type !== 'metric') return;
        if (ev.metric === 'vram') { setFlashCharts(old => ({ ...old, vram: ev.usedMb })); return; }
        if (ev.metric !== 'step' || typeof ev.step !== 'number' || !['flash-lm', 'flash-score', 'flash-dit', 'flash-plan', 'flash-plan-score'].includes(ev.mode ?? '')) return;
        const key = ev.mode === 'flash-plan' ? 'plan' : ev.mode === 'flash-plan-score' ? 'planScore' : ev.mode === 'flash-dit' ? 'dit' : 'lm';
        const point: Yue2Point & { adapterNorm?: number } = { step: ev.step, ep: ev.step, loss: ev.mode === 'flash-dit' ? ev.narMse : ev.loss,
          arCe: ev.arCe, ma5: ev.ma5, lr: ev.lr, stepMs: ev.stepMs, gradNorm: ev.grad_norm, adapterNorm: ev.adapter_norm };
        setFlashCharts(old => ({ ...old, trainer: key === 'plan' || key === 'planScore' ? undefined : key, ...(key === 'plan' || key === 'planScore' ? { planTotal: ev.totalSteps } : {}), [key]: [...old[key].filter(p => p.step !== point.step), point].sort((a, b) => a.step - b.step).slice(-2000) }));
      } catch { /* Ignore malformed stream frames. */ }
    } });
  }, [job?.id, job?.kind, job?.datasetId, job?.status, datasetId, worker]);
  const trainStepSeries = useTrainingStore(s => s.trainStepSeries);
  const trainMilestones = useTrainingStore(s => s.trainMilestones);
  const trainEvalSeries = useTrainingStore(s => s.trainEvalSeries);
  const jobLog = useTrainingStore(s => s.jobLog);
  const gpuQuery = useQuery(runQueries.gpus());
  const gpus = gpuQuery.data?.gpus ?? [];
  const presets = useNamedPresets<FlashEdits>({
    storageKey: 'hs-flash-training-presets', fileKind: 'flash-training-preset', excluded: NO_EXCLUDED,
    snapshot: () => flashPresetSnapshot(recipe, edits),
  });
  if (!status) return null;

  const run = status.runs.find(r => r.run === status.activeRun);
  const live = training && job?.kind === 'flash-train' && job.datasetId === datasetId;
  const liveRun = live ? run : undefined;
  const active = batch ? undefined : liveRun;
  const saved = batch ? undefined : status.runs.find(run => run.run === resumeRun);
  const resuming = !!saved;
  const jointResume = saved?.dit?.mode === 'together';
  const stored = active ?? saved;
  const newEdits = (previous: FlashEdits | null) => flashStoredEdits(datasetId, status, previous);
  const edits = resuming ? resumeEdits : newEdits(formEdits);
  const setEdits = (next: (previous: FlashEdits) => FlashEdits) => resuming ? setResumeEdits(next) : setFormEdits(previous => next(newEdits(previous)));
  const recipe: FlashRecipe = active?.recipe ?? (resuming
    ? { ...saved.recipe, abcDropout: saved.recipe.abcDropout ?? FLASH_LEGACY_ABC_SETTINGS.abcDropout,
      scoreEvery: saved.recipe.scoreEvery ?? FLASH_LEGACY_ABC_SETTINGS.scoreEvery, ...resumeEdits }
    : flashRecipeOf(status, edits));
  const planDefault = flashPlanScoreDefault(!!stored);
  const defaults: FlashRecipe = { ...flashDefaults(status, recipe.adapterType), planScore: { enabled: planDefault } };
  const preview: FlashPreviewOptions = active?.preview ?? { ...status.previewDefaults, ...previewEdits, ...(resuming ? {
    adapterScale: saved.preview.adapterScale, seed: saved.preview.seed,
    songId: saved.preview.songId, lyricsSource: saved.preview.lyricsSource, baseline: saved.preview.baseline,
  } : {}) };
  const tokens = status.prepared?.tokens ?? 0;
  const locked = busy;
  const recipeLocked = busy || resuming;
  const alongsideSelected = stored ? !!stored.dit : trainDit;
  const remote = batch && !!runOn;
  const vramMb = remote ? null : gpuUuid
    ? gpus.find(gpu => gpu.uuid.toLowerCase() === gpuUuid.toLowerCase())?.memoryMB ?? null
    : status.parallel.vramMb;
  const jointFits = flashJointTrainingFits(vramMb);
  const ditMode = stored ? stored.dit?.mode ?? 'independent' : ditModePick ?? (jointFits ? 'together' : 'independent');
  const independent = alongsideSelected && ditMode === 'independent';
  const joint = alongsideSelected && ditMode === 'together';
  // A joint run's DiT trains on by itself once the score test has stopped the LM.
  const independentLive = !!liveRun?.dit && (liveRun.dit.mode !== 'together' || liveRun.target?.musicStop !== undefined);
  const jointUnavailable = joint && !remote && !jointFits;
  const parallelMinMb = joint ? FLASH_JOINT_PARALLEL_PREVIEW_MIN_VRAM_MB : status.parallel.minVramMb;
  const parallelNeedGb = joint ? parallelMinMb / 1024 : flashParallelNeedGb;
  const stopOn = recipe.stopOn ?? FLASH_RECIPE_DEFAULTS.stopOn;
  // Runs from before the score test do not have the field, and train on.
  const scoreStop = stopOn === 'target' && (recipe.scoreStop ?? !stored);
  const ditStopDefault = stored ? stored.recipe.ditScoreStop ?? false : true;
  const ditScoreStop = scoreStop && alongsideSelected && (recipe.ditScoreStop ?? ditStopDefault);
  /** A DiT that already went its own way after the stop has nothing left to choose. */
  const ditStopSettled = saved?.target?.musicStop !== undefined && saved.target.dit?.withLm === undefined;
  // Target mode pauses at every save to read a joint DiT's loss or to test the score, so previews pause with it.
  const meterPause = stopOn === 'target' && (joint || scoreStop);
  const mode = !preview.enabled ? 'off' : !independent && !meterPause && preview.parallel && vramMb !== null && vramMb >= parallelMinMb ? 'parallel' : 'pause';
  const passAfterPrepare = !stored && !tokens ? edits.passPreset : undefined;
  const problem = flashRecipeError(recipe, preview);
  const resumeReady = !!status.prepared?.songs && !status.prepared.stale
    && (!saved?.dit || saved.dit.encoderId === status.prepared.latentEncoderId);
  const resumable = !resuming || (saved.resumable && saved.state !== 'running');
  const lmModels = status.lmModels ?? [];
  const lm = stored ? stored.lm ?? '' : lmPick || lmModels[0]?.filename || '';
  const lmInstalled = lmModels.some(model => model.filename === lm);
  const lmMissing = !!lm && !lmInstalled;
  const canUseLm = lmInstalled || (!lm && (resuming || remote));
  const planEnabled = recipe.planScore?.enabled ?? planDefault;
  // Without SheetSage2, Plan & score trains on the scores there are.
  const writesScores = planEnabled && !(status.tracksWithScores && status.missingSheetModels?.length);
  const preparation = !batch && !stored ? flashPreparationNeeded(status.prepared, trainDit, writesScores, recipe.rerank === true) : undefined;
  const encoderId = flashLatentEncoderFor(status.latentEncoders);
  const encoderInstalled = status.latentEncoders.some(e => e.id === encoderId && e.installed);
  const preparationBlock = !batch && !stored && status.usableTracks === 0
    ? t('trainingStudio.flash.noUsableTracks', 'Add at least one track with audio and a caption.')
    : preparation && planEnabled && !status.tracksWithScores && status.missingSheetModels?.length
      ? t('trainingStudio.flash.sheetSageRequired', 'Install SheetSage2 from Models to write the ABC scores for Plan & score.')
      : preparation === 'full' && trainDit && !encoderInstalled
        ? t('trainingStudio.flash.latentEncoderRequired', 'Install a Flash latent encoder from Models to prepare DiT latents.')
        : preparation === 'full' ? view.prepareBlockedReason : undefined;
  const ditModelBlock = !remote && alongsideSelected && !status.ditModelInstalled;
  const canStart = canUseLm && (remote ? !dispatching : !busy && !view.trainBlockedReason)
    && !problem && resumable && !jointUnavailable && !preparationBlock && !ditModelBlock && (!resuming || resumeReady);
  const setEdit = <K extends keyof FlashRecipe>(key: K, value: FlashRecipe[K]) => setEdits(previous => {
    const next = { ...previous, [key]: value };
    if (key === 'steps') delete next.passPreset;
    return next;
  });
  const resetEdit = (key: keyof FlashRecipe) => setEdits(previous => { const next = { ...previous }; delete next[key]; return next; });
  const setPreview = (patch: PreviewEdits) => setPreviewEdits(previous => ({ ...previous, ...patch }));
  const resetPreview = (key: keyof FlashPreviewOptions) => () => setPreviewEdits(previous => { const next = { ...previous }; delete next[key]; return next; });
  const previewEdited = (key: keyof FlashPreviewOptions) => !locked && !(resuming && ['adapterScale', 'seed', 'songId', 'lyricsSource', 'baseline'].includes(key)) && previewEdits[key] !== undefined && previewEdits[key] !== status.previewDefaults[key];
  const scoreEvery = status.prepared?.hasAbc ? recipe.scoreEvery ?? 0 : 0;
  // HOT-Approved trains both models together, or independently on a GPU without room for both or a worker's of unknown size.
  const activePreset = passAfterPrepare ?? flashActivePreset(recipe, tokens, scoreEvery,
    flashHotRecipe(recipe) && planEnabled && alongsideSelected && (joint ? !jointUnavailable : !jointFits));
  const pickPreset = (id: typeof FLASH_PRESET_IDS[number]) => {
    setEdits(previous => flashPresetEdits(id, previous, tokens, recipe.window, scoreEvery));
    if (id === 'hot-approved') { setTrainDit(true); setDitModePick(undefined); }
  };
  const recipeKey = (settings: FlashEdits) => JSON.stringify(Object.entries(flashRecipeOf(status, settings)).sort());
  const adapterType = recipe.adapterType ?? FLASH_RECIPE_DEFAULTS.adapterType;
  const adapterBytes = flashAdapterBytes(recipe);
  const mainFields: FlashNumericKey[] = ['steps', 'saveEvery', 'learningRate',
    ...(adapterType === 'lokr' ? ['lokrDim', 'lokrFactor'] as const : ['rank'] as const), 'alpha'];
  const passes = flashPassesForSteps(tokens, recipe.window, recipe.steps, scoreEvery);
  const changed = flashChanged(recipe, defaults);
  const ditOptions = { trainDit, ...(trainDit ? { ditMode } : {}) };
  const request = flashTrainRequest({ recipe, preview, gpuUuid: gpuUuid || undefined, resumeRun: saved?.run });
  if (!resuming) {
    request.recipe = { ...request.recipe, planScore: { enabled: planEnabled } };
    if (!status.prepared && edits.holdout === undefined) delete request.recipe.holdout;
    if (passAfterPrepare) {
      request.passPreset = passAfterPrepare;
      delete request.recipe.steps;
      if (edits.saveEvery === undefined) delete request.recipe.saveEvery;
    }
  }
  const startBatch = () => {
    // With DiT on, the machine that prepares picks its own default encoder (flashBatchBody); a worker
    // may have only Roman V2. Without DiT, latents are optional: this PC adds them if it can.
    const encoder = !trainDit && !remote && encoderInstalled ? { latentEncoderId: encoderId } : {};
    const body = { ...request, ...(lm ? { lm } : {}), ...ditOptions, prepare: { modelWrittenPlans: true, ...encoder } };
    if (remote) {
      setDispatching(true);
      void dispatchFlashBatch(runOn, { datasetIds: batchDraft!, recipe: body })
        .then(() => { void trainingWritePlan(client, runOn); setBatchDraft(null); })
        .catch(err => useTrainingStore.setState({ error: errorMessage(err) }))
        .finally(() => setDispatching(false));
      return;
    }
    void startFlashBatch(batchDraft!, body)
      .catch(err => useTrainingStore.setState({ error: errorMessage(err) }));
  };
  const start = batch ? startBatch : () => view.onTrain({
    ...request,
    ...(!resuming ? { lm, ...ditOptions } : {}),
  });

  const numberField = (key: FlashNumericKey) => {
    const f = FIELD[key];
    const stepLocked = recipeLocked && !(resuming && ((key === 'steps' && !jointResume) || key === 'saveEvery') && !busy);
    const value = recipe[key] ?? FLASH_RECIPE_DEFAULTS[key];
    const deferred = passAfterPrepare && (key === 'steps' || (key === 'saveEvery' && edits.saveEvery === undefined));
    return <PreviewField key={key} label={t(`trainingStudio.flash.field.${key}`, f.label)} info={key === 'alpha' && adapterType === 'lokr'
      ? t('trainingStudio.flash.lokrAlphaInfo', 'Alpha divided by dim sets the scale on factorized LoKr sites. Sites that use a full second factor train at scale 1.')
      : t(`trainingStudio.flash.field.${key}Info`, f.info)}
      meta={key === 'steps' && passes !== null ? t('trainingStudio.flash.passes', '≈ {{n}} passes', { n: passes.toFixed(1) }) : undefined}
      onReset={!stepLocked && edits[key] !== undefined && edits[key] !== defaults[key] ? () => resetEdit(key) : undefined}>
      <input className={INPUT} type="number" min={f.min} max={f.max} step={f.step} disabled={stepLocked}
        placeholder={deferred ? t('trainingStudio.flash.afterPrepare', 'Set after Prepare') : undefined}
        value={!deferred && Number.isFinite(value) ? value : ''} onChange={event => setEdit(key, event.target.valueAsNumber as never)} />
    </PreviewField>;
  };

  /** The DiT's own step count and save interval: blank follows the LM. A resume may change them at a save. */
  const ditLocked = (recipeLocked && !(resuming && !busy)) || dispatching;
  const ditNumber = (key: 'ditSteps' | 'ditSaveEvery') => {
    const value = recipe[key];
    return <input className={INPUT} type="number" min={1} max={recipe.steps} step={1} disabled={ditLocked}
      placeholder={String(key === 'ditSteps' ? recipe.steps : recipe.saveEvery)} value={value ?? ''}
      onChange={event => event.target.value === '' ? resetEdit(key) : setEdit(key, event.target.valueAsNumber)} />;
  };

  const msPerStep = trainStepSeries.slice(-20).map(p => p.stepMs).filter((ms): ms is number => typeof ms === 'number' && ms > 0);
  const last = trainStepSeries.at(-1);
  const eta = liveRun && !liveRun.dit && last && msPerStep.length
    ? trainingRunEta({ step: last.step, totalSteps: liveRun.steps, msPerStep: msPerStep.reduce((a, b) => a + b, 0) / msPerStep.length, everySteps: 0, previews: [] }) : null;
  const shownRun = status.activeRun ?? (resumeRun || null);
  const ditRuns = status.runs.filter(r => !!r.dit);
  const phase = job?.phase ?? job?.status;
  let phaseLabel = phase;
  let progress = liveRun ? `${last?.step ?? liveRun.step}/${liveRun.steps}` : '';
  const preparingRun = live && !liveRun;
  if (job && (phase === 'transcribing' || phase === 'encoding' || phase === 'transcribing-encoding')) {
    phaseLabel = phase === 'transcribing' ? t('trainingStudio.flash.writingScores', 'Writing ABC scores')
      : phase === 'encoding' ? t('trainingStudio.flash.preparingCorpus', 'Preparing the dataset')
        : t('trainingStudio.flash.preparingCorpusAndScores', 'Preparing the dataset and writing ABC scores');
    progress = job.total ? `${job.done}/${job.total}` : '';
  } else if (independentLive && job) {
    progress = job.total > 0 && phase !== 'preview' ? `${job.done}/${job.total}` : '';
    if (phase === 'preview') phaseLabel = t('lyric.preview', 'Preview');
    if (phase === 'training' && flashCharts.trainer) {
      phaseLabel = flashCharts.trainer === 'dit' ? t('trainingStudio.assets.dit', 'DiT') : t('trainingStudio.assets.lm', 'LM');
    }
  }
  if (job && phase === 'reranking') {
    phaseLabel = t('trainingStudio.job.phaseReranking', 'Re-ranking music tokens');
    progress = job.total ? `${job.done}/${job.total}` : '';
  } else if (job && phase === 'score-test') {
    phaseLabel = t('trainingStudio.flash.scoreTesting', 'Testing the last save against its score');
    progress = '';
  } else if (job && phase === 'plan-score') {
    phaseLabel = t('trainingStudio.flash.planTraining', 'Training Plan & score');
    progress = job.total > 0 ? `${job.done}/${job.total}` : '';
  } else if (job && phase?.startsWith('plan-measuring')) {
    const [, prompt, total] = phase.split(':');
    phaseLabel = prompt && total
      ? t('trainingStudio.flash.planMeasuringPrompt', 'Measuring Plan & score likeness at step {{step}} (prompt {{prompt}} of {{total}})', { step: job.done, prompt, total })
      : t('trainingStudio.flash.planMeasuring', 'Measuring Plan & score likeness at step {{step}}', { step: job.done });
    progress = '';
  } else if (phase === 'loading-models') {
    phaseLabel = t('trainingStudio.flash.loadingTrainer', 'Loading the trainer'); progress = '';
  } else if (phase === 'engine-stop') {
    phaseLabel = t('trainingStudio.flash.freeingVram', 'Freeing VRAM'); progress = '';
  } else if (phase === 'engine-restart') {
    phaseLabel = t('trainingStudio.flash.restartingEngine', 'Restarting the engine'); progress = '';
  } else if (job && phase === 'music-training') {
    phaseLabel = t('trainingStudio.flash.musicPhase', 'Music');
    progress = job.total > 0 ? `${job.done}/${job.total}` : '';
  }
  const ditRunName = ditRuns.some(r => r.run === ditRun) ? ditRun : (ditRuns.find(r => r.run === shownRun)?.run ?? ditRuns[0]?.run ?? '');
  const shownDit = ditRuns.find(r => r.run === ditRunName)?.dit;

  return <div className="flex flex-col gap-4">
    <TrainingRunPanel title={t('trainingStudio.flash.selected', 'Flash adapter training is selected')}
      description={t('trainingStudio.flash.selectedInfo', 'Trains an adapter on the Flash language model from the prepared album, so it writes music in that album\'s style. Every saved rung is an adapter you can hear and pick; rungs are not ranked by loss.')}>
      <div className="mt-4 grid grid-cols-1 md:grid-cols-2 gap-4 items-start">
        <div className="flex flex-col gap-1">
          <TrainingRunPicker label={t('trainingStudio.yue2.method.resumePrevious', 'Resume a previous run')}
            info={t('trainingStudio.flash.resumeInfo', 'Continue from the newest saved state with the original recipe and songs. You can change the save interval. The step budget is locked once DiT training has started.')}
            value={batch ? '' : resumeRun} disabled={busy || batch} onChange={run => { setResumeRun(run); setResumeEdits({}); }}
            options={[{ value: '', label: t('trainingStudio.yue2.method.resumeStartNew', 'Start a new run') },
              ...status.runs.map(r => ({ value: r.run, label: `${r.run} · ${r.step}/${r.steps} · ${r.state}`, disabled: !r.resumable }))]} />
          {resuming && !resumable && !busy && <p role="alert" className="text-xs text-amber-600">{t('trainingStudio.flash.resumeInvalid', 'This run has no saved state to continue from.')}</p>}
          {!live && saved?.target?.musicStop !== undefined && saved.target.dit && (saved.target.dit.withLm !== undefined || saved.state !== 'finished') ? <p className="text-xs text-zinc-500">{saved.target.dit.withLm !== undefined && ditScoreStop
            ? t('trainingStudio.flash.resumeBoth', 'The score test stopped Music and the DiT at step {{step}}. Resuming trains both on from there without the test. To finish only the DiT, turn off Stop the DiT with Music.', { step: saved.target.musicStop })
            : t('trainingStudio.flash.resumeDitAlone', 'The score test stopped Music at step {{step}}. Resuming finishes the DiT by itself, then plays every saved step again with it.', { step: saved.target.musicStop })}</p>
          : saved?.target?.musicStop !== undefined && saved.state === 'finished' && <p className="text-xs text-zinc-500">{t('trainingStudio.flash.resumeScoreStop', 'The score test stopped this run at step {{step}}. Resuming trains Music on to its budget of {{steps}} steps without the test.', { step: saved.target.musicStop, steps: saved.steps })}</p>}
        </div>
        <div className="flex flex-col gap-1">
          <ParamLabel label={t('trainingStudio.flash.baseLm', 'Training LM')}
            info={t('trainingStudio.flash.baseLmInfo', 'Choose an installed Flash LM and precision. The run keeps this file for training and previews.')} />
          <StyledSelect accent="amber" className="w-full" value={lm} onChange={setLmPick} disabled={recipeLocked || dispatching || !lmModels.length}
            options={[
              ...(!lm ? [{ value: '', label: resuming ? t('trainingStudio.flash.originalLm', 'Original training LM')
                : remote ? t('trainingStudio.flash.workerDefaultLm', 'Worker default')
                : t('trainingStudio.flash.noTrainingLm', 'No training LM installed') }] : []),
              ...lmModels.map(model => ({ value: model.filename, label: model.name })),
              ...(lmMissing ? [{ value: lm, label: t('trainingStudio.flash.lmMissing', '{{lm}} (not installed)', { lm }) }] : []),
            ]} />
          {lmMissing && <p role="alert" className="text-xs text-amber-600 dark:text-amber-400">
            {t('trainingStudio.flash.lmMissingInfo', 'Install {{lm}} to use it for training.', { lm })}
          </p>}
        </div>
        <label className="flex flex-col gap-1">
          <ParamLabel label={t('trainingStudio.yue2.method.trainingGpu', 'Training GPU')} className="text-[10px] font-medium text-zinc-500 uppercase tracking-wider"
            info={t('trainingStudio.flash.gpuInfo', 'The NVIDIA card for this run. Settings uses the GPU selected on the Settings page. Previews run beside training only when this card has enough memory.')} />
          <StyledSelect accent="amber" className="w-full" disabled={locked} value={gpus.find(g => g.uuid.toLowerCase() === gpuUuid.toLowerCase())?.uuid ?? gpuUuid}
            onChange={setGpuUuid}
            options={[{ value: '', label: t('trainingStudio.yue2.method.trainingGpuSettings', 'Settings GPU') },
              ...gpus.map(g => ({ value: g.uuid, label: `GPU ${g.index}: ${g.name} (${Math.round(g.memoryMB / 1024)} GB)` })),
              ...(gpuUuid && !gpus.some(g => g.uuid.toLowerCase() === gpuUuid.toLowerCase())
                ? [{ value: gpuUuid, label: t('trainingStudio.yue2.method.trainingGpuUnavailable', 'Unavailable GPU: {{uuid}}', { uuid: gpuUuid }) }] : [])]} />
        </label>
      </div>

      <div className="mt-4">
        <ParamLabel label={t('trainingStudio.yue2.method.preset', 'Preset')} className="text-[10px] font-medium text-zinc-500 uppercase tracking-wider"
          info={t('trainingStudio.flash.presetInfo', 'HOT-Approved uses LoKr with dim 128, factor 4 and alpha 128 for Music. It sets history dropout to 0.5 and trains for up to 1,400 steps. Plan & score, Train DiT and both Target stops are on. The models train together if the GPU has room. Fast, Balanced and Thorough set a budget in passes over the prepared album.')} />
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 mt-2">
          {FLASH_PRESET_IDS.map(id => <TrainingPresetChoice key={id} disabled={recipeLocked} selected={activePreset === id}
            onClick={() => pickPreset(id)}>
            <span className="text-base font-bold">{id === 'hot-approved' ? t('trainingStudio.flash.preset.hot-approved', 'HOT-Approved')
              : t(`trainingStudio.flash.preset.${id}`, id[0].toUpperCase() + id.slice(1))}</span>
            <span className="text-xs text-zinc-500">{id === 'hot-approved'
              ? t('trainingStudio.flash.presetSteps', 'up to {{n}} steps', { n: FLASH_HOT_APPROVED.steps })
              : t('trainingStudio.flash.presetPasses', '{{n}} passes', { n: FLASH_PRESET_PASSES[id] })}</span>
            {!FLASH_PRESET_HEARD[id] && <span className="text-[10px] text-amber-600 dark:text-amber-400">{t('trainingStudio.flash.unheard', 'not heard yet')}</span>}
          </TrainingPresetChoice>)}
        </div>
        <UserPresetRow state={presets} busy={recipeLocked}
          info={t('trainingStudio.flash.userPresetInfo', 'Save and share recipe settings: the budget, adapter, stop rule and whatever else you changed. Train DiT and the training mode are not part of a preset.')}
          isActive={p => recipeKey(flashPresetLoad(status, p.settings)) === recipeKey(edits)}
          onLoad={p => setEdits(() => flashPresetLoad(status, p.settings))} />
        <ChangedSettingsRow disabled={recipeLocked}
          changed={changed.map(([key, value]) => [key, value])}
          onReset={key => resetEdit(key as keyof FlashRecipe)} onResetAll={() => setEdits(() => ({}))} />
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mt-3">
        <PreviewField label={t('trainingStudio.flash.adapterType', 'Adapter type')}
          info={t('trainingStudio.flash.adapterTypeInfo', 'LoRA trains a standard low-rank pair. LoKr trains a Kronecker-factored delta. DoRA adds a learned magnitude per output row to the LoRA pair and takes longer per update. The type applies to both trainers.')}
          onReset={!recipeLocked && adapterType !== defaults.adapterType ? () => resetEdit('adapterType') : undefined}>
          <StyledSelect accent="amber" className="w-full" disabled={recipeLocked} value={adapterType}
            onChange={value => setEdit('adapterType', FLASH_ADAPTER_TYPES.find(type => type === value) ?? FLASH_HOT_APPROVED.adapterType)}
            options={[{ value: 'lora', label: 'LoRA' }, { value: 'lokr', label: 'LoKr' }, { value: 'dora', label: 'DoRA' }]} />
        </PreviewField>
        {mainFields.map(numberField)}
        {adapterBytes !== null && <p className="col-span-full text-xs text-zinc-500" aria-live="polite">
          {t('trainingStudio.flash.adapterSizeEstimate', 'Estimated LM adapter size: {{size}}', { size: formatMB(adapterBytes) })}
        </p>}
      </div>
      <details className="mt-4 rounded-lg border border-zinc-300/70 dark:border-white/10 bg-white/50 dark:bg-black/10 p-3">
        <summary className="cursor-pointer text-xs font-semibold text-zinc-700 dark:text-zinc-300">{t('trainingStudio.yue2.method.advanced', 'Advanced')}</summary>
        <div className="mt-3 grid grid-cols-2 md:grid-cols-3 gap-3">
          {ADVANCED.map(numberField)}
          <PreviewField label={t('trainingStudio.flash.field.depth', 'Loop depth')}
            info={t('trainingStudio.flash.field.depthInfo', 'How many times the language model runs its looped core layers. The songs were rendered at 2, so 2 is the default; train with the depth you generate with.')}
            onReset={!recipeLocked && edits.depth !== undefined && edits.depth !== defaults.depth ? () => resetEdit('depth') : undefined}>
            <StyledSelect accent="amber" className="w-full" disabled={recipeLocked} value={String(recipe.depth)}
              onChange={value => setEdit('depth', Number(value) as 1 | 2 | 3)}
              options={['1', '2', '3'].map(v => ({ value: v, label: v }))} />
          </PreviewField>
          <PreviewField label={t('trainingStudio.flash.field.targets', 'Targets')}
            info={t('trainingStudio.flash.field.targetsInfo', "Hard trains on the one token picked for each frame: the recipe that passed. Soft trains on the top eight guesses and their weights; it lost the listening test, and needs the top-eight files from Prepare.")}
            onReset={!recipeLocked && edits.targets !== undefined && edits.targets !== defaults.targets ? () => resetEdit('targets') : undefined}>
            <StyledSelect accent="amber" className="w-full" disabled={recipeLocked} value={recipe.targets}
              onChange={value => setEdit('targets', value === 'soft' ? 'soft' : 'hard')}
              options={[{ value: 'hard', label: t('trainingStudio.flash.targetsHard', 'Hard (the recipe that passed)') },
                { value: 'soft', label: status.prepared?.hasTopK ? t('trainingStudio.flash.targetsSoft', 'Soft (top eight)') : t('trainingStudio.flash.targetsSoftOff', 'Soft (needs Prepare with top-eight files)'), disabled: !status.prepared?.hasTopK }]} />
          </PreviewField>
        </div>
        <div className="mt-3">
          <Toggle accent="amber" disabled={recipeLocked || dispatching} checked={recipe.rerank === true} defaultValue={!stored}
            onChange={on => on ? resetEdit('rerank') : setEdit('rerank', false)}
            label={t('trainingStudio.flash.rerank', 'Re-rank music tokens')}
            aria-label={t('trainingStudio.flash.rerank', 'Re-rank music tokens')}
            info={t('trainingStudio.flash.rerankInfo', 'After Prepare guesses the music tokens, the base Flash LM picks the best-fitting guess for every frame. Music and the DiT both train on the result. Adds about six minutes per album to Prepare. Changing this prepares the dataset again.')} />
        </div>
      </details>

      <div className="mt-4 space-y-1">
        <Toggle accent="amber" disabled={recipeLocked || dispatching}
          checked={planEnabled} defaultValue={planDefault}
          onChange={enabled => enabled === planDefault ? resetEdit('planScore') : setEdit('planScore', { enabled })}
          label={t('trainingStudio.flash.planScore', 'Plan & score')}
          aria-label={t('trainingStudio.flash.planScore', 'Plan & score')}
          info={t('trainingStudio.flash.planScoreInfo', 'Train a separate plan and ABC score adapter before Music. Start writes any scores it needs first.')}/>
        <Toggle accent="amber" disabled={recipeLocked || dispatching} checked={alongsideSelected} defaultValue={true} onChange={setTrainDit}
          label={t('trainingStudio.flash.trainDit', 'Train DiT')} />
        <PreviewField label={t('trainingStudio.flash.stopOn', 'Stop rule')}
          info={t('trainingStudio.flash.stopOnInfo', 'Fixed budget trains every part for the steps you set. Target stops the parts that have a reliable meter when the meter says more training no longer helps; the step budget stays the ceiling.')}
          onReset={!recipeLocked && edits.stopOn !== undefined && edits.stopOn !== defaults.stopOn ? () => resetEdit('stopOn') : undefined}>
          <StyledSelect accent="amber" className="w-full" disabled={recipeLocked || dispatching} value={stopOn}
            onChange={value => setEdit('stopOn', value === 'target' ? 'target' : 'budget')}
            options={[
              { value: 'budget', label: t('trainingStudio.flash.stopBudget', 'Fixed budget') },
              { value: 'target', label: t('trainingStudio.flash.stopTarget', 'Target: stop each part at its peak') },
            ]} />
          {stopOn === 'target' && <ul className="mt-2 space-y-1 text-[11px] text-zinc-600 dark:text-zinc-400" aria-live="polite">
            <li><strong>{t('trainingStudio.flash.planScore', 'Plan & score')}</strong>{': '}{planEnabled
              ? t('trainingStudio.flash.targetPlan', 'stops when its likeness to the album, measured against other albums at every save, stops improving, or when it starts copying a song.')
              : t('trainingStudio.flash.targetOff', 'off for this run.')}</li>
            <li><strong>{t('trainingStudio.flash.musicPhase', 'Music')}</strong>{': '}{scoreStop
              ? t('trainingStudio.flash.targetMusicScore', 'stops after two saves in a row that no longer follow the score written for them. The step budget stays the ceiling.')
              : t('trainingStudio.flash.targetMusic', 'trains to the full step budget. No meter has yet agreed with the ear on when music has peaked.')}</li>
            <li><strong>{t('trainingStudio.assets.dit', 'DiT')}</strong>{': '}{ditScoreStop
              ? t('trainingStudio.flash.targetDitWithMusic', 'stops with Music when the score test stops it, or before that once its training loss has levelled off (at least 1,000 steps in).')
              : alongsideSelected ? t('trainingStudio.flash.targetDit', 'stops once its training loss has levelled off (at least 1,000 steps in), while the LM goes on. The ear test heard no loss of quality against 2,000 steps.')
              : t('trainingStudio.flash.targetOff', 'off for this run.')}</li>
            {scoreStop ? <li>{t('trainingStudio.flash.targetScorePause', 'Every save pauses training for a few minutes while two songs are played, written down and compared with their scores.')}</li>
              : joint && <li>{t('trainingStudio.flash.targetJointPause', 'Training together pauses at every save to read the DiT loss, so previews pause training too.')}</li>}
          </ul>}
        </PreviewField>
        {stopOn === 'target' && <Toggle accent="amber" disabled={recipeLocked || dispatching} checked={scoreStop} defaultValue={true}
          onChange={on => on ? resetEdit('scoreStop') : setEdit('scoreStop', false)}
          label={t('trainingStudio.flash.scoreStop', 'Stop Music when it loses the score')}
          info={t('trainingStudio.flash.scoreStopInfo', 'Trained too long, the music stops playing the score written for it. This tests every save on two songs and stops the language model after two misses in a row. Every saved step stays, and you can resume the run later. Needs SheetSage2 from Models; without it, or if a test cannot tell, training goes on to the budget.')} />}
        {scoreStop && alongsideSelected && <Toggle accent="amber" disabled={busy || dispatching || ditStopSettled} checked={ditScoreStop} defaultValue={ditStopDefault}
          onChange={on => setEdit('ditScoreStop', on)}
          label={t('trainingStudio.flash.ditScoreStop', 'Stop the DiT with Music')}
          info={t('trainingStudio.flash.ditScoreStopInfo', 'When the score test stops Music, the DiT stops at the same step. Off: the DiT trains on by itself to its own stop, and every saved step is played again with it. This acts only on that stop. If Music trains to its budget, the DiT keeps its own rule. To finish the DiT later, resume the run with this off.')} />}
        {alongsideSelected && <PreviewField
          label={t('trainingStudio.flash.ditMode', 'Training mode')}
          info={t('trainingStudio.flash.ditModeInfo', 'Together keeps both models loaded. Independently alternates trainers at each save.')}>
          <StyledSelect accent="amber" className="w-full" disabled={recipeLocked || dispatching} value={ditMode}
            onChange={value => setDitModePick(value === 'together' ? 'together' : 'independent')}
            options={[
              { value: 'together', label: t('trainingStudio.flash.ditTogether', 'Train both models together') },
              { value: 'independent', label: t('trainingStudio.flash.ditIndependent', 'Train both models independently') },
            ]} />
          {jointUnavailable && <p className="mt-1 text-xs text-amber-600" role="status">
            {t('trainingStudio.flash.jointNeedsVram', 'Training together needs a GPU with at least {{gb}} GB of VRAM.', { gb: FLASH_JOINT_TRAIN_MIN_VRAM_MB / 1024 })}
          </p>}
        </PreviewField>}
        {alongsideSelected && <div className="grid grid-cols-2 gap-3">
          <PreviewField label={t('trainingStudio.flash.ditSteps', 'DiT steps')}
            info={t('trainingStudio.flash.ditStepsInfo', 'Where the DiT stops. Blank trains it as long as the LM. The DiT usually stops improving after 500 to 1000 steps, so stopping it there while the LM goes on saves time. Together mode saves both at this step; a resume may change it at a save.')}
            onReset={!ditLocked && edits.ditSteps !== undefined ? () => resetEdit('ditSteps') : undefined}>
            {ditNumber('ditSteps')}
          </PreviewField>
          {independent && <PreviewField label={t('trainingStudio.flash.ditSaveEvery', 'DiT save every')}
            info={t('trainingStudio.flash.ditSaveEveryInfo', 'Save the DiT adapter every this many steps. Blank uses the LM save interval. Together mode always saves both at the LM interval.')}
            onReset={!ditLocked && edits.ditSaveEvery !== undefined ? () => resetEdit('ditSaveEvery') : undefined}>
            {ditNumber('ditSaveEvery')}
          </PreviewField>}
        </div>}
        {alongsideSelected && <p className="text-xs text-zinc-500">{t('trainingStudio.flash.ditTimeEstimate', 'DiT adds about {{minutes}} minutes at 4 seconds per step, plus model loading and previews.', { minutes: Math.ceil((recipe.ditSteps ?? recipe.steps) * 4 / 60) })}</p>}
      </div>

      <TrainingPreviewSettings title={t('trainingStudio.yue2.method.previewTitle', 'Checkpoint previews (optional)')}
        enabled={preview.enabled} disabled={locked} onEnabledChange={enabled => setPreview({ enabled })}
        enableDefault={FLASH_PREVIEW_DEFAULTS.enabled}
        enableLabel={t('trainingStudio.flash.enablePreviews', 'Render a full-song preview at every saved rung')}
        enableInfo={t('trainingStudio.flash.enablePreviewsInfo', 'Each saved rung gets one full-song take from a dataset track\'s caption and lyrics at a fixed seed, rendered on the Flash LM you generate with. The takes appear in the ladder below as they land.')}
        afterToggle={<p className="mt-2 text-[11px] text-zinc-500" aria-live="polite">{remote && preview.enabled && preview.parallel && !independent
          ? t('trainingStudio.flash.workerParallel', 'Previews render beside training if the worker GPU has enough memory.')
          : mode === 'parallel'
          ? t('trainingStudio.flash.modeParallel', 'Previews render beside training: this card has room for both ({{gb}} GB or more).', { gb: parallelNeedGb })
          : mode === 'pause'
            ? t('trainingStudio.flash.modePause', 'Previews pause training at each rung: it saves, stops, the rung renders, and training resumes exactly where it left off. {{why}}', {
              why: preview.parallel && !independent && !remote && !meterPause ? t('trainingStudio.flash.modeNoRoom', 'This card has {{have}} of the {{need}} GB needed to render beside training.', {
                have: vramMb === null ? '?' : Math.round(vramMb / 1024), need: parallelNeedGb }) : '' })
            : t('trainingStudio.flash.modeOff', 'No previews: rungs are saved and can be rendered from the ladder afterwards.')}</p>}>
        {resuming && <p className="text-[11px] text-zinc-500 col-span-full">{t('trainingStudio.flash.resumePinned', 'A resumed run keeps the preview seed, strength, track and base take it started with, so its rungs stay comparable. Only whether previews run, and whether they run beside training, can change.')}</p>}
        <PreviewField label={t('trainingStudio.flash.previewStrength', 'Adapter strength')}
          info={t('trainingStudio.flash.previewStrengthInfo', 'How strongly the adapter is applied in previews, 0 to 2. 1 is the strength the recipe was heard at.')}
          meta={t('trainingStudio.flash.previewStrengthMeta', 'default 1')} onReset={previewEdited('adapterScale') ? resetPreview('adapterScale') : undefined}>
          <input className={INPUT} type="number" min={0} max={2} step={0.05} disabled={locked || resuming} value={Number.isFinite(preview.adapterScale) ? preview.adapterScale : ''}
            onChange={event => setPreview({ adapterScale: event.target.valueAsNumber })} />
        </PreviewField>
        <PreviewField label={t('trainingStudio.flash.previewSeed', 'Preview seed')}
          info={t('trainingStudio.flash.previewSeedInfo', 'The seed of the first take at every rung, so rungs compare like with like rather than each landing on a different song.')}
          meta={t('trainingStudio.flash.previewSeedMeta', 'default {{seed}}', { seed: FLASH_PREVIEW_DEFAULTS.seed })} onReset={previewEdited('seed') ? resetPreview('seed') : undefined}>
          <input className={INPUT} type="number" min={0} step={1} disabled={locked || resuming} value={Number.isFinite(preview.seed) ? preview.seed : ''}
            onChange={event => setPreview({ seed: event.target.valueAsNumber })} />
        </PreviewField>
        <PreviewField wide label={t('trainingStudio.flash.previewSong', 'Preview track')}
          info={t('trainingStudio.flash.previewSongInfo', "The dataset track whose caption and lyrics every preview uses. Automatic takes the first sung track's caption and, by default, lyrics from Lyric Studio, so the previews sing a song the run never trained on.")}
          onReset={previewEdited('songId') ? resetPreview('songId') : undefined}>
          <StyledSelect accent="amber" className="w-full" disabled={locked || resuming} value={preview.songId ?? ''} onChange={value => setPreview({ songId: value || undefined })}
            options={[{ value: '', label: t('trainingStudio.flash.previewSongAuto', "Automatic: the first sung track's caption") },
              ...status.previewSongs.map(s => ({ value: s.id, label: s.title }))]} />
        </PreviewField>
        {!preview.songId && <PreviewField wide label={t('trainingStudio.flash.previewLyrics', 'Preview lyrics')}
          info={t('trainingStudio.flash.previewLyricsInfo', "Lyric Studio generation: the newest lyrics generated for this dataset's artist, so every rung sings words it never trained on; falls back to the dataset's lyrics. Dataset lyrics: the first sung track's own.")}
          onReset={previewEdited('lyricsSource') ? resetPreview('lyricsSource') : undefined}>
          <StyledSelect accent="amber" className="w-full" disabled={locked || resuming} value={preview.lyricsSource ?? 'generated'}
            onChange={value => setPreview({ lyricsSource: value === 'dataset' ? 'dataset' : undefined })}
            options={[
              { value: 'generated', label: t('trainingStudio.flash.previewLyricsGenerated', 'Lyric Studio generation (falls back to dataset lyrics)') },
              { value: 'dataset', label: t('trainingStudio.flash.previewLyricsDataset', 'Dataset lyrics') },
            ]} />
        </PreviewField>}
        <Toggle accent="amber" disabled={locked || resuming} checked={preview.baseline} defaultValue={FLASH_PREVIEW_DEFAULTS.baseline} onChange={baseline => setPreview({ baseline })}
          label={t('trainingStudio.flash.previewBaseline', 'Render the base model first')}
          info={t('trainingStudio.flash.previewBaselineInfo', 'One take with no adapter at the same seed, so every rung has something to be compared with. Every score so far was relative to the base.')} />
        <Toggle accent="amber" disabled={locked || independent} checked={independent ? false : preview.parallel} defaultValue={FLASH_PREVIEW_DEFAULTS.parallel} onChange={parallel => setPreview({ parallel })}
          label={t('trainingStudio.flash.previewParallel', 'Render beside training when the card has room')}
          info={t('trainingStudio.flash.previewParallelInfo', 'Off pauses training for each preview even on a big card. Both modes give the same rungs; pausing is slower but uses less memory.')} />
      </TrainingPreviewSettings>

      <p className="text-[11px] text-zinc-500 mt-3">{!active && resuming
        ? t('trainingStudio.flash.resumeSummary', 'Resume {{run}} from step {{step}} with its saved recipe.', { run: saved.run, step: saved.step })
        : passAfterPrepare ? t('trainingStudio.flash.stepsAfterPrepare', 'The step budget will be set after Prepare.')
        : adapterType === 'lokr' ? t('trainingStudio.flash.lokrSummary', 'Flash LM LoKr · dim {{lokrDim}} · factor {{lokrFactor}} · alpha {{alpha}} · {{steps}} steps · {{targets}} targets', { ...recipe })
        : t('trainingStudio.flash.recipeSummary', 'Flash LM {{type}} · rank {{rank}} · alpha {{alpha}} · {{steps}} steps · {{targets}} targets', { ...recipe, type: adapterType === 'dora' ? 'DoRA' : 'LoRA' })}</p>
      <p className="text-[11px] text-zinc-500 mt-1">{t('trainingStudio.flash.adapterFolder', 'Adapters are saved in your global adapters folder under flash-lm-adapters/, one folder per run, and appear in the Flash LM adapter picker.')}</p>
      {!busy && preparation && !preparationBlock && <p role="status" className="mt-2 text-xs text-zinc-600 dark:text-zinc-400">
        {preparation === 'scores' ? t('trainingStudio.flash.prepareScoresFirst', 'Start writes ABC scores first, then trains.')
          : writesScores && (!status.prepared?.hasAbc || status.prepared.stale || status.prepared.scoresPending)
            ? t('trainingStudio.flash.prepareWithScoresFirst', 'Start prepares the dataset and writes any missing ABC scores before training.')
            : t('trainingStudio.flash.prepareDatasetFirst', 'Start prepares the dataset first, then trains.')}
      </p>}
      {!busy && preparationBlock && <p role="alert" className="mt-2 text-xs text-amber-600 dark:text-amber-400">{preparationBlock}</p>}
      {!busy && ditModelBlock && <p role="alert" className="mt-2 text-xs text-amber-600 dark:text-amber-400">{t('trainingStudio.flash.ditPackRequired', 'Install the Flash DiT Training Pack from Models.')}</p>}
      {resuming && !resumeReady && <p role="alert" className="mt-2 text-xs text-amber-600 dark:text-amber-400">{t('trainingStudio.flash.resumeCorpusRequired', 'Restore the original prepared dataset before resuming.')}</p>}
      {view.trainBlockedReason && <p className="mt-2 text-xs text-amber-600 dark:text-amber-400">{view.trainBlockedReason}</p>}
      {problem && <p className="mt-2 text-xs text-red-500">{problem === 'DoRA needs alpha above 0'
        ? t('trainingStudio.flash.doraAlphaError', 'DoRA needs alpha above 0')
        : t('trainingStudio.flash.invalid', 'Check this setting: {{what}}', { what: problem })}</p>}
      {batch && !worker && workers.length > 0 && <div className="mt-4 flex items-center gap-3 flex-wrap">
        <ParamLabel label={t('trainingStudio.workers.runOn', 'Run on')} className="text-[11px] font-semibold text-zinc-700 dark:text-zinc-300"
          info={t('trainingStudio.workers.runOnInfoFlash', "A training worker trains the batch on its own GPU. Each dataset is sent to the worker (only files it does not already have), checked against the worker's Flash training files, and joins the worker's batch: prepare, then training. Each rung and take is copied back here as it lands, so the run shows in this dataset's runs, as running while the worker trains it. Resume states stay on the worker: a stopped run continues there. The worker must be on this PC's version.")} />
        <StyledSelect accent="amber" value={runOn} disabled={dispatching} onChange={value => setRunOn(String(value))} className="w-48"
          options={[{ value: '', label: t('trainingStudio.workers.thisPc', 'This PC') }, ...workers.map(w => ({ value: w.name, label: w.online ? w.name : `${w.name} (offline)`, disabled: !w.online }))]} />
      </div>}
      <div className="mt-4 flex items-center gap-3 flex-wrap">
        <button type="button" className={BUTTON} disabled={!canStart} onClick={start}>
          {training ? <Loader2 size={14} className="animate-spin" /> : <Play size={14} />}
          {batch ? t('trainingStudio.flash.startBatch', 'Start batch') : resuming ? t('trainingStudio.flash.resume', 'Resume run') : t('trainingStudio.flash.start', 'Start training')}
        </button>
        {batch && <span className="flex items-center gap-3 text-xs text-amber-600 dark:text-amber-400">
          {t('trainingStudio.flash.batchSelected', 'Recipe applies to {{count}} datasets, in order. Each is prepared first when it needs it.', { count: batchDraft!.length })}
          <button type="button" onClick={() => setBatchDraft(null)}>{t('common.cancel', 'Cancel')}</button>
        </span>}
        {training && <button type="button" className="text-xs text-red-600 dark:text-red-400 hover:underline" onClick={view.onCancel}
          title={preparingRun ? t('trainingStudio.flash.stopPrepareInfo', 'Stops preparation and keeps any ABC scores already written.')
            : t('trainingStudio.flash.stopInfo', 'Finishes the step in flight, saves a resume state and stops. The run can be resumed.')}>
          {preparingRun ? t('trainingStudio.flash.stopPrepare', 'Stop preparation') : t('trainingStudio.flash.stop', 'Stop and save')}</button>}
        {live && job && <span className="text-[11px] text-zinc-600 dark:text-zinc-400">{phaseLabel}{progress ? ` · ${progress}` : ''}</span>}
      </div>
      {view.error && <p role="alert" className="mt-2 text-xs text-red-500">{view.error}</p>}
      {live && <div className="mt-3" aria-live="polite">
        {(flashCharts.plan.length > 0 || flashCharts.planScore.length > 0) ? <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
          {flashCharts.plan.length > 0 && <div><h4 className="text-xs font-semibold">{t('trainingStudio.flash.planLoss', 'Plan loss')}</h4>
            <Yue2SplitChart mode="flash" points={flashCharts.plan} totalSteps={flashCharts.planTotal} /></div>}
          {flashCharts.planScore.length > 0 && <div><h4 className="text-xs font-semibold">{t('trainingStudio.flash.scoreLoss', 'Score loss')}</h4>
            <Yue2SplitChart mode="flash" points={flashCharts.planScore} totalSteps={flashCharts.planTotal} /></div>}
        </div> : phase === 'plan-score' && <p className="text-xs text-zinc-500">{t('trainingStudio.flash.planWaitingLoss', 'Waiting for Plan & score loss.')}</p>}
        <FlashTargetSummary target={liveRun?.target} running />
      </div>}
      {liveRun && (flashCharts.lm.length > 0 || flashCharts.dit.length > 0) && <div className="mt-3" aria-live="polite">
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
          <div><h4 className="text-xs font-semibold">LM</h4><Yue2SplitChart mode="flash" points={flashCharts.lm} milestones={trainMilestones}
            evals={trainEvalSeries.map(e => ({ ep: e.step, loss: e.loss }))} totalSteps={liveRun.steps} vramMb={flashCharts.vram} /></div>
          {liveRun.dit && <div><h4 className="text-xs font-semibold">DiT</h4><Yue2SplitChart mode="flash" points={flashCharts.dit} totalSteps={liveRun.steps} vramMb={flashCharts.vram} /></div>}
        </div>
        <div className="mt-1 flex flex-wrap gap-x-3 gap-y-1 text-[10px] tabular-nums text-zinc-500">{eta && <TrainingEtaLine eta={eta} />}</div>
      </div>}
      {live && jobLog.length > 0 && <details className="mt-2">
        <summary className="cursor-pointer text-[11px] text-zinc-600 dark:text-zinc-400">{t('trainingStudio.yue2.method.showLogs', 'Show training log (last 100 lines)')}</summary>
        <pre className="mt-2 max-h-40 overflow-auto rounded-lg bg-zinc-950 p-2 text-[10px] leading-4 text-zinc-300 whitespace-pre-wrap">{jobLog.slice(-100).map(line => line.message).join('\n')}</pre>
      </details>}
      {shownRun && <FlashCheckpointLadder datasetId={datasetId} run={shownRun} reloadKey={`${trainMilestones.length}:${job?.status ?? ''}`} />}
      {shownDit && <div className="mt-3 space-y-2">
        <p className="text-xs font-semibold">{t('trainingStudio.flash.ditCheckpoints', 'DiT checkpoints')} · {shownDit.state}</p>
        <StyledSelect accent="amber" value={ditRunName} onChange={setDitRun} options={ditRuns.map(r => ({ value: r.run, label: r.run }))} />
        {shownDit.checkpoints.map(c => <div key={c.step} className="flex flex-wrap gap-2 items-center text-xs">
          <span>{t('trainingStudio.flash.ditStep', 'Step {{step}}', { step: c.step })}</span>
          {c.previewUrl && <audio controls preload="none" src={c.previewUrl} />}
          <button type="button" className="text-amber-600 underline" disabled={busy} onClick={() => setBackendParamFor('flash', 'flashDitAdapter', c.ref)}>
            {t('trainingStudio.flash.useDit', 'Use DiT adapter')}
          </button>
        </div>)}
      </div>}
    </TrainingRunPanel>
  </div>;
}
