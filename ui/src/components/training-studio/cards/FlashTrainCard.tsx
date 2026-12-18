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
  FLASH_ADAPTER_TYPES, FLASH_HOT_APPROVED, FLASH_RECIPE_DEFAULTS, FLASH_LEGACY_ABC_SETTINGS, FLASH_PREVIEW_DEFAULTS, FLASH_PRESET_HEARD, FLASH_PRESET_IDS, FLASH_PRESET_PASSES, flashLatentEncoderFor, flashPassesForSteps, type FlashPreviewOptions, type FlashRecipe, type FlashStepStats,
} from '../../../../../server/src/contracts/flashTraining';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { Toggle } from '@/components/shared/controls/Toggle';
import { Yue2SplitChart } from '@/components/training-studio/charts/Yue2SplitChart';
import { TrainingEtaLine } from '@/components/training-studio/charts/TrainingEtaLine';
import {
  FLASH_FIELDS, flashActivePreset, flashAdapterBytes, flashChanged, flashDefaults, flashParallelNeedGb, flashPresetEdits, flashPreviewMode, flashRecipeError,
  flashRecipeOf, flashTrainRequest, type FlashEdits, type FlashNumericKey,
} from '@/components/training-studio/lib/flashRecipe';
import { trainingRunEta } from '@/components/training-studio/lib/trainingRunEta';
import { ChangedSettingsRow, useNamedPresets, UserPresetRow } from '@/components/training-studio/lib/trainingUserPresets';
import { PreviewField, TrainingPresetChoice, TrainingPreviewSettings, TrainingRunPicker } from '@/components/training-studio/panels/TrainingPreviewPanel';
import { FlashCheckpointLadder } from '@/components/training-studio/runs/FlashCheckpointLadder';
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
const ADVANCED: FlashNumericKey[] = ['weightDecay', 'warmup', 'window', 'seed', 'holdout', 'abcDropout', 'scoreEvery'];
/** What a saved preset must not carry over: nothing is per machine in this form. */
const NO_EXCLUDED: ReadonlySet<string> = new Set();

type PreviewEdits = Partial<FlashPreviewOptions>;

export function FlashTrainCard({ view }: { view: FlashTrainingView }) {
  const { t } = useTranslation();
  const { status, datasetId, busy, training } = view;
  const [edits, setEdits] = usePersistedState<FlashEdits>(`hs-flash-edits:${datasetId}`, {});
  const [previewEdits, setPreviewEdits] = usePersistedState<PreviewEdits>(`hs-flash-preview-edits:${datasetId}`, {});
  const [gpuUuid, setGpuUuid] = usePersistedState<string>(`hs-flash-gpu:${datasetId}`, '');
  const [resumeRun, setResumeRun] = useState('');
  const [trainDit, setTrainDit] = useState(true);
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
  const [flashCharts, setFlashCharts] = useState<{ lm: (Yue2Point & { adapterNorm?: number })[]; dit: (Yue2Point & { adapterNorm?: number })[]; vram?: number }>({ lm: [], dit: [] });
  useEffect(() => {
    setFlashCharts({ lm: [], dit: [] });
    if (!job || job.kind !== 'flash-train' || job.datasetId !== datasetId || !['queued', 'running'].includes(job.status)) return;
    return subscribeEventSource(jobStreamUrl(job.id, { worker }), { message: data => {
      try {
        const ev = JSON.parse(data) as TrainingStreamEvent & FlashStepStats;
        if (ev.type !== 'metric') return;
        if (ev.metric === 'vram') { setFlashCharts(old => ({ ...old, vram: ev.usedMb })); return; }
        if (ev.metric !== 'step' || typeof ev.step !== 'number' || !['flash-lm', 'flash-score', 'flash-dit'].includes(ev.mode ?? '')) return;
        const key = ev.mode === 'flash-dit' ? 'dit' : 'lm';
        const point: Yue2Point & { adapterNorm?: number } = { step: ev.step, ep: ev.step, loss: ev.mode === 'flash-dit' ? ev.narMse : ev.loss,
          arCe: ev.arCe, ma5: ev.ma5, lr: ev.lr, stepMs: ev.stepMs, gradNorm: ev.grad_norm, adapterNorm: ev.adapter_norm };
        setFlashCharts(old => ({ ...old, [key]: [...old[key].filter(p => p.step !== point.step), point].sort((a, b) => a.step - b.step).slice(-2000) }));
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
    snapshot: () => ({ ...edits }),
  });
  if (!status) return null;

  const saved = batch ? undefined : status.runs.find(run => run.run === resumeRun);
  const resuming = !!saved;
  const defaults = flashDefaults(status, resuming ? saved.recipe.window : edits.window,
    resuming ? saved.recipe.scoreEvery ?? FLASH_LEGACY_ABC_SETTINGS.scoreEvery : edits.scoreEvery);
  // A resumed run keeps its saved recipe: only the step budget and the save interval can move.
  const recipe: FlashRecipe = resuming
    ? { ...saved.recipe, abcDropout: saved.recipe.abcDropout ?? FLASH_LEGACY_ABC_SETTINGS.abcDropout,
      scoreEvery: saved.recipe.scoreEvery ?? FLASH_LEGACY_ABC_SETTINGS.scoreEvery, steps: edits.steps ?? saved.recipe.steps, saveEvery: edits.saveEvery ?? saved.recipe.saveEvery }
    : flashRecipeOf(status, edits);
  const preview: FlashPreviewOptions = { ...status.previewDefaults, ...previewEdits, ...(resuming ? {
    adapterScale: saved.preview.adapterScale, seed: saved.preview.seed,
    songId: saved.preview.songId, baseline: saved.preview.baseline,
  } : {}) };
  const tokens = status.prepared?.tokens ?? 0;
  const locked = busy;
  const recipeLocked = busy || resuming;
  const alongsideSelected = resuming ? !!saved.dit : trainDit;
  const mode = alongsideSelected && preview.enabled ? 'pause' : flashPreviewMode(status, preview);
  const problem = flashRecipeError(recipe, preview);
  // A batch prepares each dataset on the server before it trains, so this one need not be ready yet.
  const ready = batch || (!!status.prepared && status.prepared.songs > 0 && !status.prepared.stale);
  const resumable = !resuming || (saved.resumable && saved.state !== 'running');
  // On a worker, this dataset's job here does not matter, and the worker checks its own engine and files.
  const remote = batch && !!runOn;
  const canStart = (remote ? !dispatching : !busy && !view.trainBlockedReason) && ready && !problem && resumable && (resuming || batch || !trainDit || !!status.prepared?.latentEncoderId);
  const setEdit = <K extends keyof FlashRecipe>(key: K, value: FlashRecipe[K]) => setEdits(previous => ({ ...previous, [key]: value }));
  const resetEdit = (key: keyof FlashRecipe) => setEdits(previous => { const next = { ...previous }; delete next[key]; return next; });
  const setPreview = (patch: PreviewEdits) => setPreviewEdits(previous => ({ ...previous, ...patch }));
  const resetPreview = (key: keyof FlashPreviewOptions) => () => setPreviewEdits(previous => { const next = { ...previous }; delete next[key]; return next; });
  const previewEdited = (key: keyof FlashPreviewOptions) => !locked && !(resuming && ['adapterScale', 'seed', 'songId', 'baseline'].includes(key)) && previewEdits[key] !== undefined && previewEdits[key] !== status.previewDefaults[key];
  const scoreEvery = status.prepared?.hasAbc ? recipe.scoreEvery ?? 0 : 0;
  const activePreset = flashActivePreset(recipe, tokens, scoreEvery);
  const adapterType = recipe.adapterType ?? FLASH_RECIPE_DEFAULTS.adapterType;
  const adapterBytes = flashAdapterBytes(recipe);
  const mainFields: FlashNumericKey[] = ['steps', 'saveEvery', 'learningRate',
    ...(adapterType === 'lokr' ? ['lokrDim', 'lokrFactor'] as const : ['rank'] as const), 'alpha'];
  const passes = flashPassesForSteps(tokens, recipe.window, recipe.steps, scoreEvery);
  const changed = flashChanged(recipe, defaults);
  const startBatch = () => {
    const { resumeRun: _resume, ...request } = flashTrainRequest({ recipe, preview, gpuUuid: gpuUuid || undefined });
    // With DiT on, the machine that prepares picks its own default encoder (flashBatchBody); a worker
    // may have only Roman V2. Without DiT, latents are optional: this PC adds them if it can.
    const encoderId = flashLatentEncoderFor(status.latentEncoders);
    const encoder = !trainDit && !remote && status.latentEncoders.some(e => e.id === encoderId && e.installed) ? { latentEncoderId: encoderId } : {};
    const body = { ...request, trainDit, prepare: { modelWrittenPlans: true, ...encoder } };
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
  const start = batch ? startBatch : () => view.onTrain({ ...flashTrainRequest({ recipe, preview, gpuUuid: gpuUuid || undefined, resumeRun: resumeRun || undefined }), ...(!resuming && trainDit ? { trainDit: true } : {}) });

  const numberField = (key: FlashNumericKey) => {
    const f = FIELD[key];
    const stepLocked = recipeLocked && !(resuming && (key === 'steps' || key === 'saveEvery') && !busy);
    const value = recipe[key] ?? FLASH_RECIPE_DEFAULTS[key];
    return <PreviewField key={key} label={t(`trainingStudio.flash.field.${key}`, f.label)} info={key === 'alpha' && adapterType === 'lokr'
      ? t('trainingStudio.flash.lokrAlphaInfo', 'Alpha divided by dim sets the scale on factorized LoKr sites. Sites that use a full second factor train at scale 1.')
      : t(`trainingStudio.flash.field.${key}Info`, f.info)}
      meta={key === 'steps' && passes !== null ? t('trainingStudio.flash.passes', '≈ {{n}} passes', { n: passes.toFixed(1) }) : undefined}
      onReset={!stepLocked && edits[key] !== undefined && edits[key] !== defaults[key] ? () => resetEdit(key) : undefined}>
      <input className={INPUT} type="number" min={f.min} max={f.max} step={f.step} disabled={stepLocked}
        value={Number.isFinite(value) ? value : ''} onChange={event => setEdit(key, event.target.valueAsNumber as never)} />
    </PreviewField>;
  };

  const run = status.runs.find(r => r.run === status.activeRun);
  const live = busy && job?.kind === 'flash-train' && job.datasetId === datasetId;
  const msPerStep = trainStepSeries.slice(-20).map(p => p.stepMs).filter((ms): ms is number => typeof ms === 'number' && ms > 0);
  const last = trainStepSeries.at(-1);
  const eta = live && !alongsideSelected && last && msPerStep.length
    ? trainingRunEta({ step: last.step, totalSteps: recipe.steps, msPerStep: msPerStep.reduce((a, b) => a + b, 0) / msPerStep.length, everySteps: 0, previews: [] }) : null;
  const shownRun = status.activeRun ?? (resumeRun || null);
  const ditRuns = status.runs.filter(r => !!r.dit);
  const ditRunName = ditRuns.some(r => r.run === ditRun) ? ditRun : (ditRuns.find(r => r.run === shownRun)?.run ?? ditRuns[0]?.run ?? '');
  const shownDit = ditRuns.find(r => r.run === ditRunName)?.dit;

  return <div className="flex flex-col gap-4">
    <TrainingRunPanel title={t('trainingStudio.flash.selected', 'Flash adapter training is selected')}
      description={t('trainingStudio.flash.selectedInfo', 'Trains an adapter on the Flash language model from the prepared album, so it writes music in that album\'s style. Every saved rung is an adapter you can hear and pick; rungs are not ranked by loss.')}>
      <div className="mt-4 grid grid-cols-1 md:grid-cols-2 gap-4 items-start">
        <div className="flex flex-col gap-1">
          <TrainingRunPicker label={t('trainingStudio.yue2.method.resumePrevious', 'Resume a previous run')}
            info={t('trainingStudio.flash.resumeInfo', 'Continue a stopped run from its newest saved state, with its recipe and the same songs. Only the step budget and the save interval can change.')}
            value={batch ? '' : resumeRun} disabled={busy || batch} onChange={setResumeRun}
            options={[{ value: '', label: t('trainingStudio.yue2.method.resumeStartNew', 'Start a new run') },
              ...status.runs.map(r => ({ value: r.run, label: `${r.run} · ${r.step}/${r.steps} · ${r.state}`, disabled: !r.resumable }))]} />
          {resuming && !resumable && !busy && <p role="alert" className="text-xs text-amber-600">{t('trainingStudio.flash.resumeInvalid', 'This run has no saved state to continue from.')}</p>}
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
          info={t('trainingStudio.flash.presetInfo', 'HOT-Approved selects LoRA and sets a fixed step budget, save interval, rank and alpha. Fast, Balanced and Thorough set the budget in passes over the prepared album.')} />
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 mt-2">
          {FLASH_PRESET_IDS.map(id => <TrainingPresetChoice key={id} disabled={recipeLocked || (id !== 'hot-approved' && tokens <= 0)} selected={activePreset === id}
            onClick={() => setEdits(previous => ({ ...previous, ...flashPresetEdits(id, tokens, recipe.window, scoreEvery) }))}>
            <span className="text-base font-bold">{id === 'hot-approved' ? t('trainingStudio.flash.preset.hot-approved', 'HOT-Approved')
              : t(`trainingStudio.flash.preset.${id}`, id[0].toUpperCase() + id.slice(1))}</span>
            <span className="text-xs text-zinc-500">{id === 'hot-approved'
              ? t('trainingStudio.flash.presetSteps', '{{n}} steps', { n: FLASH_HOT_APPROVED.steps })
              : t('trainingStudio.flash.presetPasses', '{{n}} passes', { n: FLASH_PRESET_PASSES[id] })}</span>
            {!FLASH_PRESET_HEARD[id] && <span className="text-[10px] text-amber-600 dark:text-amber-400">{t('trainingStudio.flash.unheard', 'not heard yet')}</span>}
          </TrainingPresetChoice>)}
        </div>
        <UserPresetRow state={presets} busy={recipeLocked}
          info={t('trainingStudio.flash.userPresetInfo', 'Save and share recipe settings. A preset holds the values you changed from the defaults.')}
          isActive={p => JSON.stringify(p.settings) === JSON.stringify(edits)}
          onLoad={p => setEdits({ ...p.settings })} />
        <ChangedSettingsRow disabled={recipeLocked}
          changed={changed.map(([key, value]) => [key, value])}
          onReset={key => resetEdit(key as keyof FlashRecipe)} onResetAll={() => setEdits({})} />
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mt-3">
        <PreviewField label={t('trainingStudio.flash.adapterType', 'Adapter type')}
          info={t('trainingStudio.flash.adapterTypeInfo', 'LoRA trains a standard low-rank pair. LoKr trains a Kronecker-factored delta. DoRA adds a learned magnitude per output row to the LoRA pair and takes longer per update. The type applies to both trainers.')}
          onReset={!recipeLocked && adapterType !== defaults.adapterType ? () => resetEdit('adapterType') : undefined}>
          <StyledSelect accent="amber" className="w-full" disabled={recipeLocked} value={adapterType}
            onChange={value => setEdit('adapterType', FLASH_ADAPTER_TYPES.find(type => type === value) ?? FLASH_RECIPE_DEFAULTS.adapterType)}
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
            info={t('trainingStudio.flash.field.targetsInfo', "Hard trains on the token the audio model picked at each frame: the recipe that passed. Soft trains on the model's top eight guesses and their weights; it lost the listening test, and needs the top-eight files from Prepare.")}
            onReset={!recipeLocked && edits.targets !== undefined && edits.targets !== defaults.targets ? () => resetEdit('targets') : undefined}>
            <StyledSelect accent="amber" className="w-full" disabled={recipeLocked} value={recipe.targets}
              onChange={value => setEdit('targets', value === 'soft' ? 'soft' : 'hard')}
              options={[{ value: 'hard', label: t('trainingStudio.flash.targetsHard', 'Hard (the recipe that passed)') },
                { value: 'soft', label: status.prepared?.hasTopK ? t('trainingStudio.flash.targetsSoft', 'Soft (top eight)') : t('trainingStudio.flash.targetsSoftOff', 'Soft (needs Prepare with top-eight files)'), disabled: !status.prepared?.hasTopK }]} />
          </PreviewField>
        </div>
      </details>

      <div className="mt-4 space-y-1">
        <Toggle accent="amber" disabled={busy || resuming} checked={resuming ? !!saved.dit : trainDit} defaultValue={true} onChange={setTrainDit}
          label={t('trainingStudio.flash.trainDitAlongside', 'Train DiT alongside LM')} />
        {(resuming ? !!saved.dit : trainDit) && <p className="text-xs text-zinc-500">{t('trainingStudio.flash.ditTimeEstimate', 'DiT adds about {{minutes}} minutes at 4 seconds per step, plus model loading and previews.', { minutes: Math.ceil(recipe.steps * 4 / 60) })}</p>}
        {trainDit && !resuming && !batch && !status.prepared?.latentEncoderId && <p className="text-xs text-amber-600">{t('trainingStudio.flash.ditNeedsLatents', 'Prepare DiT latents for every song first.')}</p>}
      </div>

      <TrainingPreviewSettings title={t('trainingStudio.yue2.method.previewTitle', 'Checkpoint previews (optional)')}
        enabled={preview.enabled} disabled={locked} onEnabledChange={enabled => setPreview({ enabled })}
        enableDefault={FLASH_PREVIEW_DEFAULTS.enabled}
        enableLabel={t('trainingStudio.flash.enablePreviews', 'Render a full-song preview at every saved rung')}
        enableInfo={t('trainingStudio.flash.enablePreviewsInfo', 'Each saved rung gets one full-song take from a dataset track\'s caption and lyrics at a fixed seed, rendered on the Flash LM you generate with. The takes appear in the ladder below as they land.')}
        afterToggle={<p className="mt-2 text-[11px] text-zinc-500" aria-live="polite">{mode === 'parallel'
          ? t('trainingStudio.flash.modeParallel', 'Previews render beside training: this card has room for both ({{gb}} GB or more).', { gb: flashParallelNeedGb })
          : mode === 'pause'
            ? t('trainingStudio.flash.modePause', 'Previews pause training at each rung: it saves, stops, the rung renders, and training resumes exactly where it left off. {{why}}', {
              why: preview.parallel && !alongsideSelected ? t('trainingStudio.flash.modeNoRoom', 'This card has {{have}} of the {{need}} GB needed to render beside training.', {
                have: status.parallel.vramMb === null ? '?' : Math.round(status.parallel.vramMb / 1024), need: flashParallelNeedGb }) : '' })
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
          info={t('trainingStudio.flash.previewSongInfo', "The dataset track whose caption and lyrics every preview uses. Automatic picks the first sung track.")}
          onReset={previewEdited('songId') ? resetPreview('songId') : undefined}>
          <StyledSelect accent="amber" className="w-full" disabled={locked || resuming} value={preview.songId ?? ''} onChange={value => setPreview({ songId: value || undefined })}
            options={[{ value: '', label: t('trainingStudio.flash.previewSongAuto', 'Automatic: the first sung track') },
              ...status.previewSongs.map(s => ({ value: s.id, label: s.title }))]} />
        </PreviewField>
        <Toggle accent="amber" disabled={locked || resuming} checked={preview.baseline} defaultValue={FLASH_PREVIEW_DEFAULTS.baseline} onChange={baseline => setPreview({ baseline })}
          label={t('trainingStudio.flash.previewBaseline', 'Render the base model first')}
          info={t('trainingStudio.flash.previewBaselineInfo', 'One take with no adapter at the same seed, so every rung has something to be compared with. Every score so far was relative to the base.')} />
        <Toggle accent="amber" disabled={locked || alongsideSelected} checked={alongsideSelected ? false : preview.parallel} defaultValue={FLASH_PREVIEW_DEFAULTS.parallel} onChange={parallel => setPreview({ parallel })}
          label={t('trainingStudio.flash.previewParallel', 'Render beside training when the card has room')}
          info={t('trainingStudio.flash.previewParallelInfo', 'Off pauses training for each preview even on a big card. Both modes give the same rungs; pausing is slower but uses less memory.')} />
      </TrainingPreviewSettings>

      <p className="text-[11px] text-zinc-500 mt-3">{resuming
        ? t('trainingStudio.flash.resumeSummary', 'Resume {{run}} from step {{step}} with its saved recipe.', { run: saved.run, step: saved.step })
        : t('trainingStudio.flash.recipeSummary', 'Flash LM LoRA · rank {{rank}} · alpha {{alpha}} · {{steps}} steps · {{targets}} targets', { ...recipe })}</p>
      <p className="text-[11px] text-zinc-500 mt-1">{t('trainingStudio.flash.adapterFolder', 'Adapters are saved in your global adapters folder under flash-lm-adapters/, one folder per run, and appear in the Flash LM adapter picker.')}</p>
      {!ready && !view.trainBlockedReason && <p className="mt-2 text-xs text-amber-600 dark:text-amber-400">{t('trainingStudio.flash.prepareRequired', 'Prepare the dataset first, and again after it changes.')}</p>}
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
          title={t('trainingStudio.flash.stopInfo', 'Finishes the step in flight, saves a resume state and stops. The run can be resumed.')}>{t('trainingStudio.flash.stop', 'Stop and save')}</button>}
        {live && job && <span className="text-[11px] text-zinc-600 dark:text-zinc-400">{job.phase ?? job.status}{last ? ` · ${last.step}/${recipe.steps}` : ''}</span>}
        {!live && run && <span className="text-[11px] text-zinc-600 dark:text-zinc-400">{run.state} · {run.step}/{run.steps}</span>}
      </div>
      {view.error && <p role="alert" className="mt-2 text-xs text-red-500">{view.error}</p>}
      {live && (flashCharts.lm.length > 0 || flashCharts.dit.length > 0) && <div className="mt-3" aria-live="polite">
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
          <div><h4 className="text-xs font-semibold">LM</h4><Yue2SplitChart mode="flash" points={flashCharts.lm} milestones={trainMilestones}
            evals={trainEvalSeries.map(e => ({ ep: e.step, loss: e.loss }))} totalSteps={recipe.steps} vramMb={flashCharts.vram} /></div>
          {(resuming ? !!saved.dit : trainDit) && <div><h4 className="text-xs font-semibold">DiT</h4><Yue2SplitChart mode="flash" points={flashCharts.dit} totalSteps={recipe.steps} vramMb={flashCharts.vram} /></div>}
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
