// AceDitPreviews.tsx — ACE-Step DiT checkpoint previews: the settings block
// for the train form and the run's checkpoint ladder. Same presentation and
// rules as YuE2's (TrainingPreviewPanel, Yue2PreviewTrackPicker): take 1 of
// every point uses the run's seed, so points compare like for like; "Render
// more" picks a track and a seed or a random one.
import React, { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { Toggle } from '@/components/shared/controls/Toggle';
import {
  PREVIEW_INPUT, PreviewField, TrainingCheckpointLadder, TrainingLadderActions, TrainingPreviewLadderRows,
  TrainingPreviewRung, TrainingPreviewSettings, TrainingRunPicker, type PreviewTake,
} from '@/components/training-studio/panels/TrainingPreviewPanel';
import { Yue2PreviewTrackPicker } from './Yue2PreviewTrackPicker';
import {
  getDitPreviews, renderDitPreview, updateTrainDitPreviewEvery,
  type AceDitPreviewList, type AceDitPreviewOptions, type AceDitPreviewRecord,
} from '@/services/trainingApi';
import { errorMessage } from '@/utils/format/errorMessage';
import { formatLoss } from '@/utils/format/format';

export const ACE_DIT_PREVIEW_DEFAULTS: AceDitPreviewOptions = {
  enabled: true, everySteps: 200, takes: 1, seconds: 120, seed: 424242, parallel: true, baseline: true,
};

const num = (v: string, lo: number, hi: number, def: number) => {
  const n = Math.round(Number(v));
  return Number.isFinite(n) ? Math.min(hi, Math.max(lo, n)) : def;
};

/** The train form's "Checkpoint previews" block. */
export const AceDitPreviewSettings: React.FC<{
  datasetId: string; value: AceDitPreviewOptions; onChange: (next: AceDitPreviewOptions) => void; disabled?: boolean;
  /** 0 until the preprocess variant reports its songs. */
  stepsPerEpoch?: number;
}> = ({ datasetId, value: v, onChange, disabled, stepsPerEpoch = 0 }) => {
  const { t } = useTranslation();
  const d = ACE_DIT_PREVIEW_DEFAULTS;
  const set = (patch: Partial<AceDitPreviewOptions>) => onChange({ ...v, ...patch });
  const reset = <K extends keyof AceDitPreviewOptions>(k: K) => (!disabled && v[k] !== d[k] ? () => set({ [k]: d[k] } as Partial<AceDitPreviewOptions>) : undefined);
  return (
    <TrainingPreviewSettings
      title={t('trainingStudio.aceDit.preview.title', 'Checkpoint previews')}
      enabled={v.enabled} disabled={disabled} onEnabledChange={enabled => set({ enabled })}
      enableLabel={t('trainingStudio.aceDit.preview.enable', 'Render a preview every N steps')}
      enableInfo={t('trainingStudio.aceDit.preview.enableInfo', 'Renders the base model once, the weights at every Nth optimizer step, and the adapter the run saves. Training pauses for each preview and resumes exactly where it stopped, unless the card can render alongside it.')}
      enableDefault={d.enabled}
      afterToggle={v.enabled && <Toggle accent="amber" size="sm" className="mt-2" checked={v.parallel} disabled={disabled}
        onChange={parallel => set({ parallel })} defaultValue={d.parallel}
        label={t('trainingStudio.aceDit.preview.parallel', 'In parallel with training when the card allows')}
        info={t('trainingStudio.aceDit.preview.parallelInfo', 'Render each preview while training continues. Needs 48 GB of VRAM or more, so the engine and the trainer fit together; on a smaller card training pauses for each preview, renders, and resumes. Off: always pause.')} />}
    >
      <PreviewField label={t('trainingStudio.aceDit.preview.every', 'Preview every (steps)')} meta={`default ${d.everySteps}`} onReset={reset('everySteps')}
        info={t('trainingStudio.aceDit.preview.everyInfo', 'Optimizer steps between previews. Each pause costs the engine restart and the render, so short intervals slow the run down.')}>
        <input className={PREVIEW_INPUT} type="number" min={1} value={v.everySteps} disabled={disabled}
          onChange={e => set({ everySteps: num(e.target.value, 1, 1_000_000, d.everySteps) })} />
        {stepsPerEpoch > 0 && <span className="text-[11px] text-zinc-500">{t('trainingStudio.aceDit.preview.everyEpochs', 'every {{n}} epochs', { n: Math.round((v.everySteps / stepsPerEpoch) * 10) / 10 })}</span>}
      </PreviewField>
      <PreviewField label={t('trainingStudio.aceDit.preview.seconds', 'Preview length (seconds)')} meta={`default ${d.seconds}`} onReset={reset('seconds')}
        info={t('trainingStudio.aceDit.preview.secondsInfo', 'How long each take is, 10 to 600 seconds.')}>
        <input className={PREVIEW_INPUT} type="number" min={10} max={600} value={v.seconds} disabled={disabled}
          onChange={e => set({ seconds: num(e.target.value, 10, 600, d.seconds) })} />
      </PreviewField>
      <PreviewField label={t('trainingStudio.aceDit.preview.seed', 'Preview seed')} meta={`default ${d.seed}`} onReset={reset('seed')}
        info={t('trainingStudio.aceDit.preview.seedInfo', 'The seed of take 1 at every checkpoint, so checkpoints compare like for like.')}>
        <input className={PREVIEW_INPUT} type="number" min={0} value={v.seed} disabled={disabled}
          onChange={e => set({ seed: num(e.target.value, 0, 0xffffffff, d.seed) })} />
      </PreviewField>
      <PreviewField label={t('trainingStudio.aceDit.preview.takes', 'Takes per checkpoint')} meta={`default ${d.takes}`} onReset={reset('takes')}
        info={t('trainingStudio.aceDit.preview.takesInfo', 'How many takes each checkpoint renders, 1 to 4. Take 1 uses the preview seed; every extra take uses a fresh random seed and adds its render time to every checkpoint.')}>
        <input className={PREVIEW_INPUT} type="number" min={1} max={4} value={v.takes} disabled={disabled}
          onChange={e => set({ takes: num(e.target.value, 1, 4, d.takes) })} />
      </PreviewField>
      <Yue2PreviewTrackPicker datasetId={datasetId} className="md:col-span-2" value={v.previewSampleId ?? ''} disabled={disabled}
        defaultLabel={t('trainingStudio.aceDit.preview.trackAuto', 'Automatic (first sung track)')}
        onChange={previewSampleId => set({ previewSampleId: previewSampleId || undefined })} />
      {!v.previewSampleId && <label className="flex flex-col gap-1 md:col-span-2">
        <ParamLabel label={t('trainingStudio.aceDit.preview.lyricsSource', 'Preview lyrics')}
          className="text-[10px] font-medium text-zinc-500 uppercase tracking-wider"
          info={t('trainingStudio.aceDit.preview.lyricsSourceInfo', 'Lyric Studio generation: the newest lyrics generated for this dataset\'s artist, so each checkpoint sings a song it never trained on; falls back to the dataset\'s lyrics. Dataset lyrics: the first sung track\'s own. The caption always comes from the dataset.')}
          onReset={!disabled && v.lyricsSource !== undefined ? () => set({ lyricsSource: undefined }) : undefined} />
        <StyledSelect accent="amber" className="w-full" value={v.lyricsSource ?? 'generated'} disabled={disabled}
          onChange={value => set({ lyricsSource: value === 'dataset' ? 'dataset' : undefined })}
          options={[
            { value: 'generated', label: t('trainingStudio.aceDit.preview.lyricsGenerated', 'Lyric Studio generation (falls back to dataset lyrics)') },
            { value: 'dataset', label: t('trainingStudio.aceDit.preview.lyricsDataset', 'Dataset lyrics') },
          ]} />
      </label>}
      <Toggle accent="amber" size="sm" checked={v.baseline} disabled={disabled} onChange={baseline => set({ baseline })} defaultValue={d.baseline}
        label={t('trainingStudio.aceDit.preview.baseline', 'Include baseline')}
        info={t('trainingStudio.aceDit.preview.baselineInfo', 'Also renders the untrained base model once, before training, so you can hear what the adapter changed.')} />
      <label className="md:col-span-2 flex flex-col gap-1">
        <ParamLabel label={t('trainingStudio.aceDit.preview.caption', 'Caption override (optional)')}
          className="text-[10px] font-medium text-zinc-500 uppercase tracking-wider"
          info={t('trainingStudio.aceDit.preview.captionInfo', 'Replaces the preview track\'s caption. The trigger word is added if it is missing.')}
          onReset={!disabled && v.caption ? () => set({ caption: undefined }) : undefined} />
        <textarea className={`${PREVIEW_INPUT} min-h-16 resize-y`} value={v.caption ?? ''} disabled={disabled}
          onChange={e => set({ caption: e.target.value || undefined })} />
      </label>
      <label className="md:col-span-2 flex flex-col gap-1">
        <ParamLabel label={t('trainingStudio.aceDit.preview.lyrics', 'Lyrics override (optional)')}
          className="text-[10px] font-medium text-zinc-500 uppercase tracking-wider"
          info={t('trainingStudio.aceDit.preview.lyricsInfo', 'Replaces the preview lyrics for every take.')}
          onReset={!disabled && v.lyrics ? () => set({ lyrics: undefined }) : undefined} />
        <textarea className={`${PREVIEW_INPUT} min-h-20 resize-y`} value={v.lyrics ?? ''} disabled={disabled}
          onChange={e => set({ lyrics: e.target.value || undefined })} />
      </label>
    </TrainingPreviewSettings>
  );
};

/** A run's checkpoint ladder: base, each previewed step, each milestone, the
 *  shipped adapter. `adapterName` is set only when the user typed one; `run` is
 *  the one picked here. With neither, the server shows the newest run trained
 *  from the dataset. While a DiT job trains, its run shows. */
export const AceDitPreviewPanel: React.FC<{
  datasetId: string; adapterName?: string; run?: string; onSelectRun: (run: string) => void; worker?: string | null; jobActive: boolean;
}> = ({ datasetId, adapterName, run, onSelectRun, worker, jobActive }) => {
  const { t } = useTranslation();
  const [err, setErr] = useState('');
  const [track, setTrack] = useState('');
  const [seedText, setSeedText] = useState('');
  const [random, setRandom] = useState(false);
  const [every, setEvery] = useState('');
  const client = useQueryClient();
  const asked = jobActive ? undefined : adapterName || undefined;
  const picked = jobActive ? undefined : run || undefined;
  // jobActive is in the key so the list is read again when the run ends.
  const key = ['ace-dit-previews', worker ?? null, datasetId, asked ?? null, jobActive, picked ?? null];
  const q = useQuery({
    queryKey: key,
    queryFn: ({ signal }) => getDitPreviews(datasetId, { adapterName: asked, run: picked }, { worker, signal }),
    enabled: !!datasetId,
    // Switching runs keeps the old ladder up until the new one arrives.
    placeholderData: (prev, prevQuery) => (prevQuery?.queryKey[1] === (worker ?? null) && prevQuery?.queryKey[2] === datasetId ? prev : undefined),
    refetchInterval: query => (jobActive || query.state.data?.previews.some(p => p.status === 'rendering') ? 5000 : false),
  });
  const data = q.data;
  const render = useMutation({
    mutationFn: ({ key: _rung, ...point }: { key: string; step: number; milestone?: string; final?: boolean }) => {
      // A run trained without previews has no prompt until its first take.
      const seed = Number(seedText || data?.prompt?.seed || ACE_DIT_PREVIEW_DEFAULTS.seed);
      return renderDitPreview(datasetId, { run: data!.run!, ...point, previewSampleId: track || undefined,
        ...(random ? { randomSeed: true } : { seed }) }, { worker });
    },
    onMutate: () => setErr(''),
    // The render's answer doesn't know the typed name, so the run list stays.
    onSuccess: (next: AceDitPreviewList) => client.setQueryData<AceDitPreviewList>(key, old => ({ ...next, runs: old?.runs ?? next.runs })),
    onError: e => setErr(errorMessage(e)),
  });
  const applyEvery = useMutation({
    mutationFn: () => updateTrainDitPreviewEvery(datasetId, data!.live!.jobId, Number(every), { worker }),
    onSuccess: () => { setEvery(''); void q.refetch(); },
    onError: e => setErr(errorMessage(e)),
  });
  const runs = data?.runs ?? [];
  if (!data?.run || (!data.previews.length && !data.checkpoints.length && !data.milestones?.length && !data.saved && !data.live && runs.length < 2)) return null;

  const takes = (rows: AceDitPreviewRecord[]): PreviewTake[] => rows.map((p, i) => ({
    id: p.id, src: p.audioUrl, downloadSrc: p.audioUrl ?? undefined,
    downloadName: `${p.milestone ?? `${p.kind}${p.kind === 'step' ? p.step : ''}`}_take${i + 1}_seed${p.seed}.wav`,
    label: `${t('trainingStudio.aceDit.preview.take', 'Take {{n}}', { n: i + 1 })} · ${p.seedKind === 'fixed'
      ? t('trainingStudio.refine.fixedSeedTake', 'fixed seed') : t('trainingStudio.refine.randomSeedTake', 'random seed')}`,
    sublabel: `${p.alternateTrack ? `${p.alternateTrack} · ` : ''}${p.seconds} s · seed ${p.seed}`,
    text: p.status === 'rendering' ? t('trainingStudio.refine.rendering', 'Rendering…')
      : p.status === 'failed' ? `${t('trainingStudio.aceDit.preview.failed', 'Failed')}: ${p.error ?? ''}` : p.status,
  }));
  const steps = [...new Set([...data.previews.filter(p => p.kind === 'step').map(p => p.step), ...data.checkpoints])].sort((a, b) => a - b);
  const finals = data.previews.filter(p => p.kind === 'final');
  // A milestone the run has since pruned keeps its takes but can't render more.
  const onDisk = data.milestones ?? [];
  const milestones = [...new Set([...onDisk.map(m => m.id), ...data.previews.flatMap(p => (p.milestone ? [p.milestone] : []))])]
    .sort((a, b) => Number(b.slice(5)) - Number(a.slice(5)));
  const points: Array<{ key: string; step: number; milestone?: string; final?: boolean; gone?: boolean; title: string; rows: AceDitPreviewRecord[] }> = [
    ...(data.previews.some(p => p.kind === 'base') ? [{ key: 'base', step: 0, title: t('trainingStudio.aceDit.preview.base', 'Base model'), rows: data.previews.filter(p => p.kind === 'base') }] : []),
    ...steps.map(s => ({ key: `s${s}`, step: s, title: data.stepEpochs?.[s]
      ? t('trainingStudio.aceDit.preview.epochStep', 'Epoch {{e}} · Step {{s}}', { e: data.stepEpochs[s], s })
      : t('trainingStudio.aceDit.preview.step', 'Step {{s}}', { s }), rows: data.previews.filter(p => p.kind === 'step' && p.step === s) })),
    ...milestones.map(id => {
      const epoch = onDisk.find(m => m.id === id)?.epoch;
      const loss = id.slice(5);
      return { key: id, step: 0, milestone: id, gone: !onDisk.some(m => m.id === id), rows: data.previews.filter(p => p.milestone === id),
        title: epoch ? t('trainingStudio.aceDit.preview.milestoneEpoch', 'Milestone loss {{loss}} · Epoch {{e}}', { loss, e: epoch + (data.priorEpochs ?? 0) })
          : t('trainingStudio.aceDit.preview.milestone', 'Milestone loss {{loss}}', { loss }) };
    }),
    ...(finals.length || (!jobActive && data.saved !== false) ? [{ key: 'final', step: finals[0]?.step ?? 0, final: true, rows: finals,
      title: finals[0]?.savedEpoch ? t('trainingStudio.aceDit.preview.finalEpoch', 'Saved adapter (epoch {{e}})', { e: finals[0].savedEpoch + (data.priorEpochs ?? 0) })
        : t('trainingStudio.aceDit.preview.final', 'Saved adapter') }] : []),
  ];
  const busy = render.isPending;
  const seedOk = random || seedText === '' || (/^[0-9]+$/.test(seedText) && Number(seedText) <= 0xffffffff);
  return (
    <TrainingCheckpointLadder>
      <div className="flex flex-wrap items-end gap-3">
        <span className="text-xs font-semibold text-zinc-800 dark:text-zinc-100">{t('trainingStudio.aceDit.preview.ladder', 'Checkpoint previews')}</span>
        <span className="flex-1" />
        {data.live && <>
          <label className="flex flex-col gap-1">
            <ParamLabel label={t('trainingStudio.yue2.method.livePreviewEvery', 'Preview every')} className="text-[10px] font-medium text-zinc-500 uppercase tracking-wider"
              info={t('trainingStudio.aceDit.preview.liveEveryInfo', 'Change how many steps this run trains between previews, without stopping it. Counted from the last preview; if that is already behind the current step, the next preview comes after the step in progress.')} />
            <input className={`${PREVIEW_INPUT} w-24`} type="number" min={1} value={every} placeholder={String(data.live.previewEvery)} onChange={e => setEvery(e.target.value)} />
          </label>
          <button type="button" disabled={!every || applyEvery.isPending} onClick={() => applyEvery.mutate()}
            className="px-3 py-1 rounded-lg text-xs font-semibold bg-amber-500/80 text-black hover:bg-amber-400 disabled:opacity-40">
            {t('trainingStudio.yue2.method.liveApply', 'Apply to this run')}
          </button>
        </>}
      </div>
      {!jobActive && runs.length > 1 && <div className="mt-2 flex max-w-md flex-col gap-1">
        <TrainingRunPicker label={t('trainingStudio.aceDit.preview.run', 'Run')}
          info={t('trainingStudio.aceDit.preview.runInfo', 'Every training run of this dataset, newest first: adapter name, date and last loss. The pick switches the checkpoint ladder and the finished run\'s details and loss graph below.')}
          value={data.run} onChange={onSelectRun} disabled={busy}
          options={runs.map(r => ({ value: r.run, label: [r.name, r.stamp.replace(/^(\d{4}-\d\d-\d\d)_(\d\d)-(\d\d).*$/, '$1 $2:$3'),
            r.finalLoss >= 0 ? t('trainingStudio.aceDit.preview.runLoss', 'loss {{loss}}', { loss: formatLoss(r.finalLoss) }) : '',
            /-calibrated$/i.test(r.stamp) ? t('trainingStudio.aceDit.preview.runCalibrated', 'calibrated') : ''].filter(Boolean).join(' · ') }))} />
      </div>}
      {data.prompt && <p className="mt-2 text-[11px] text-zinc-500">{t('trainingStudio.aceDit.preview.promptFrom', 'Prompt from {{track}}; lyrics from {{lyrics}}.', {
        track: data.prompt.track ?? t('trainingStudio.aceDit.preview.override', 'the override'),
        lyrics: data.prompt.lyricsFrom === 'lyric-studio' ? 'Lyric Studio' : data.prompt.lyricsFrom })}</p>}
      {!jobActive && <div className="mt-2 flex flex-wrap items-end gap-2">
        <Yue2PreviewTrackPicker datasetId={datasetId} value={track} className="w-56 max-w-full" disabled={busy}
          defaultLabel={t('trainingStudio.refine.runPreviewTrack', 'Run preview prompt')} onChange={setTrack} />
        <label className="flex w-32 flex-col gap-1">
          <ParamLabel label={t('trainingStudio.refine.renderSeed', 'Seed')}
            info={t('trainingStudio.refine.renderSeedInfo', 'A fixed seed renders one take. Reuse it to compare tracks or checkpoints.')} />
          <input type="text" inputMode="numeric" value={seedText} placeholder={String(data.prompt?.seed ?? '')} aria-invalid={!seedOk}
            disabled={random || busy} className={`${PREVIEW_INPUT} w-full`} onChange={e => setSeedText(e.target.value)} />
        </label>
        <Toggle size="sm" accent="amber" checked={random} disabled={busy} className="pb-2" onChange={setRandom}
          label={t('trainingStudio.refine.randomSeed', 'Random seed')} info={t('trainingStudio.refine.randomSeedInfo', 'Draw a fresh seed for each take.')} />
      </div>}
      {err && <p className="mt-2 text-[11px] text-red-600 dark:text-red-400">{err}</p>}
      <TrainingPreviewLadderRows>
        {points.map(p => <TrainingPreviewRung key={p.key} title={p.title} takes={takes(p.rows)}
          actions={!jobActive && !p.gone ? <TrainingLadderActions hasTakes={p.rows.length > 0}
            rendering={busy && render.variables?.key === p.key}
            renderDisabled={busy || !seedOk || q.isPlaceholderData}
            onRender={() => render.mutate({ key: p.key, step: p.step, ...(p.milestone ? { milestone: p.milestone } : {}), ...(p.final ? { final: true } : {}) })}
            inUse={false} useDisabled useLabel="" /> : undefined} />)}
      </TrainingPreviewLadderRows>
    </TrainingCheckpointLadder>
  );
};
