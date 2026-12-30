// RefinePanel.tsx — YuE2 "Refine" phase: push a finished adapter's planner up
// the KL rungs and listen.
//
// The safe presets stop the planner at KL 1.2 because some albums decay late
// in the song past ~1.7 while others are clean to 1.8. Nothing programmatic
// tells those apart (five judges tried, 2026-09-24), so refinement is a
// listening ladder: resume the finished run with the planner live (the
// decoder rides along; it never decays), save a checkpoint every 0.1 KL up to
// a ceiling, render a preview per rung, pick the last good one.
import { yue2SamplerSnapshot } from '@/stores/globalParamsStore';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Loader2, Play, Sparkles, Trash2 } from 'lucide-react';
import React, { useEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { pollWhile } from '@/queries/contract';
import { YUE2_JOINT_LADDER_PREVIEW } from '../../../../../server/src/contracts/trainingRecipes';
import { trainingQueries } from '@/queries/training-data/queries';
import { useJobSelection, useRunJob } from '@/queries/training-runs/hooks';
import { runQueries, trainingWritePlan } from '@/queries/training-runs/queries';
import {
  cancelJob,
  deleteYue2AitkRun,
  setYue2ReviewComplete,
  startYue2JointTrain,
  yue2RungScoresExportUrl,
  type Yue2AitkRunRecord,
  type Yue2JointTrainRequest
} from '@/services/trainingApi';
import { decideReviewUse, pickFromLadder, type ReviewPick } from '@/services/trainingReviewApi';
import { useTrainingStore } from '@/stores/trainingStore';
import { Toggle } from '@/components/settings/SettingsPrimitives';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { Yue2LadderReview, type Yue2LadderReviewHandle } from '@/components/training-studio/runs/Yue2LadderReview';
import { Yue2SplitChart } from '@/components/training-studio/charts/Yue2SplitChart';
import { errorMessage } from '@/utils/format/errorMessage';
import { formatShortTime } from '@/utils/format/dateUtils';
import { formatDecimal } from '@/utils/format/format';
import { byNumber } from '@/utils/sort';

const input = 'px-2 py-1.5 rounded-lg text-xs bg-white/70 dark:bg-black/20 border border-zinc-300/70 dark:border-white/10 text-zinc-800 dark:text-zinc-100';


export const RefinePanel: React.FC = () => {
  const { t } = useTranslation();
  const detail = useTrainingStore(s => s.detail);
  const datasetId = useTrainingStore(s => s.selectedDatasetId);
  const datasetName = useTrainingStore(s => s.datasets.find(d => d.id === s.selectedDatasetId)?.name);
  const client = useQueryClient();
  const runsQuery = useQuery({ ...runQueries.jointRuns(datasetId ?? ''), enabled: !!datasetId });
  const runs = runsQuery.data?.runs ?? [];
  const [source, setSource] = useState('');
  const [ceiling, setCeiling] = useState(2.0);
  const [rung, setRung] = useState(0.1);
  const [seconds, setSeconds] = useState(300);
  const [takes, setTakes] = useState(2);
  const [autoPreview, setAutoPreview] = useState(true);
  const [parallel, setParallel] = useState(true);
  // Draft previews: decoder at 12 ODE steps, velocity cache OFF (Rob's
  // tests 2026-09-23: a raised cache ratio blunts artist likeness). The
  // planner stage, which is what a preview judges, is untouched.
  const [draft, setDraft] = useState(true);
  const draftOpts = draft ? { odeSteps: 12, narCacheRatio: 0 } : {};
  const [lrScale, setLrScale] = useState(0.1);
  const [narLrScale, setNarLrScale] = useState(0.2);
  // Further training for the decoder from the picked rung (planner frozen):
  // to a reconstruction target, a step budget, or the knee, whichever first.
  const [narFurther, setNarFurther] = useState(true);
  const [narTarget, setNarTarget] = useState<number | ''>(0.25);
  const [narBudget, setNarBudget] = useState(250);
  const [narKeepDelta, setNarKeepDelta] = useState(0.003);
  // The plateau stop: a line fitted through the last 10 checkpoints gaining
  // under 0.5%. Off: budget or recon target only.
  const [narKnee, setNarKnee] = useState(true);
  // Persisted in the store (not local state) so the running decoder follow-up
  // keeps being tracked, and the running ladder keeps being shown, across a
  // navigation away from this tab and back.
  const narJob = useTrainingStore(s => s.refineNarJob);
  const setNarJob = useTrainingStore(s => s.setRefineNarJob);
  const trainingWorker = useTrainingStore(s => s.trainingWorker);
  const [job, setJob] = useJobSelection(narJob ? null : trainingWorker, datasetId);
  // The review page hands over a ladder by calling setRefineLadderRun; this IS
  // the tab's selection, so it survives navigating away and back.
  const ladderRun = useTrainingStore(s => s.refineLadderRun);
  const setLadderRun = useTrainingStore(s => s.setRefineLadderRun);
  const previewsQuery = useQuery({ ...runQueries.previews(datasetId ?? '', ladderRun ?? ''), enabled: !!datasetId && !!ladderRun,
    refetchInterval: pollWhile(() => job?.status === 'queued' || job?.status === 'running', 5000) });
  const previews = previewsQuery.data?.previews ?? [];
  const [commandError, setError] = useState('');
  const error = commandError || runsQuery.error?.message || previewsQuery.error?.message || '';
  const [picked, setPicked] = useState('');

  // The last live run this panel auto-switched the ladder to — so a server-
  // started follow-up (planner refinement after a primary run, or a decoder
  // follow-up) steals the selection once, even while some other run is
  // currently picked, without fighting the user's own picks afterwards.
  const lastAutoSelectedLive = useRef('');
  useEffect(() => {
      const r = runsQuery.data;
      if (!r) return;
      if (r.activeJob?.kind === 'yue2-joint-train') setJob(r.activeJob);
      const live = r.runs.find(x => x.live);
      if (live && live.jobId !== lastAutoSelectedLive.current) {
        lastAutoSelectedLive.current = live.jobId;
        setLadderRun(live.jobId);
      } else if (!ladderRun || !r.runs.some(x => x.jobId === ladderRun)) {
        // Keep the ladder selection live: default it to the running ladder,
        // or else the newest one with KL checkpoints, whenever it's empty or
        // names a run that's gone (deleted, or never set on this dataset
        // before).
        const newestKl = [...r.runs].filter(x => x.checkpoints.some(c => c.kl !== undefined)).sort(byNumber(x => x.createdAt, 'desc'))[0];
        const next = live?.jobId ?? newestKl?.jobId;
        if (next) setLadderRun(next);
        if (live && next === live.jobId) lastAutoSelectedLive.current = live.jobId;
      }
  }, [runsQuery.data, datasetId, trainingWorker, ladderRun]);
  const observedNar = useRunJob(null, narJob?.jobId);
  useEffect(() => { if (observedNar.data) setJob(observedNar.data); }, [observedNar.data]);

  const finished = useMemo(() => runs.filter(r => !r.live && !r.resumeError && r.checkpoints.some(c => !!c.optimizerPath)), [runs]);
  const lastOf = (r: Yue2AitkRunRecord) => r.checkpoints.filter(c => !!c.optimizerPath).sort(byNumber(x => x.step, 'desc'))[0];
  const ladder = useMemo(() => {
    const r = runs.find(x => x.jobId === ladderRun);
    return r ? [...r.checkpoints].filter(c => c.arPath && c.narPath).sort(byNumber(x => x.step)) : [];
  }, [runs, ladderRun]);
  const active = !!job && (job.status === 'running' || job.status === 'queued');

  const startMut = useMutation({
    mutationFn: async () => {
      const run = finished.find(r => r.jobId === source);
      const last = run ? lastOf(run) : undefined;
      if (!datasetId || !run || !last) throw new Error('Pick a finished run to refine first.');
      const opts = run.options as Record<string, unknown>;
      const request = { trainingMethod: 'aitk', refinePlanner: true, resumeRunId: run.jobId, resumeStep: last.step,
        steps: last.step + 1000, stopMode: 'kl', targetKl: ceiling, klCheckpointEvery: rung, refineLrScale: lrScale,
        stopEngine: false, spikeFactor: 5, spikeStop: 3, spikeStopWindow: 20,
        lyricTiming: (opts.alignment as { enabled?: boolean } | undefined)?.enabled === true, autoPrepare: false, checkpoint: '', output: '',
        // Rung previews: the engine pauses after each rung checkpoint and the
        // server renders `takes` previews there before resuming.
        preview: { enabled: autoPreview, everySteps: 0, arScale: (opts.preview as Yue2JointTrainRequest['preview'])?.arScale ?? YUE2_JOINT_LADDER_PREVIEW.arScale, takes, seconds, seed: 424242, previewMaxFrames: seconds * 25, baseline: false, control: false, parallel, sharedSheet: true, sampler: yue2SamplerSnapshot(), ...draftOpts } } as unknown as Yue2JointTrainRequest;
      const result = await startYue2JointTrain(datasetId, request, { worker: trainingWorker });
      return { jobId: result.jobId, job: await client.query(trainingQueries.job(trainingWorker, result.jobId)) };
    },
    onSuccess: r => { setJob(r.job); setLadderRun(r.jobId); void trainingWritePlan(client, trainingWorker); },
    onError: err => setError(errorMessage(err)),
  });
  const busy = startMut.isPending;
  const start = () => {
    const run = finished.find(r => r.jobId === source);
    if (!datasetId || !run || !lastOf(run)) return;
    setError('');
    startMut.mutate();
  };
  const removeMut = useMutation({
    mutationFn: async (v: { datasetId: string; jobId: string }) => {
      await deleteYue2AitkRun(v.datasetId, v.jobId);
      return v.jobId;
    },
    onSuccess: jobId => {
      if (source === jobId) setSource('');
      if (ladderRun === jobId) setLadderRun('');
      void trainingWritePlan(client, null);
    },
    onError: err => setError(errorMessage(err)),
  });
  const remove = (jobId: string) => {
    const run = runs.find(r => r.jobId === jobId);
    if (!datasetId || !run) return;
    if (!window.confirm(t('trainingStudio.refine.deleteConfirm', 'Delete this run and its {{n}} checkpoint(s) from disk? Scores you entered are kept.', { n: run.checkpoints.length }))) return;
    setError('');
    removeMut.mutate({ datasetId, jobId });
  };
  // Short enough to survive the picker's middle-ellipsis (about 40 chars).
  const runLabel = (r: Yue2AitkRunRecord) => {
    const last = lastOf(r); const d = new Date(r.createdAt);
    const when = `${d.toLocaleDateString(undefined, { day: '2-digit', month: '2-digit' })} ${formatShortTime(d)}`;
    return `${when} · s${last?.step ?? '?'}${last?.kl !== undefined ? ` KL${formatDecimal(last.kl, 2)}` : ''} · ${r.checkpoints.length}ck · ${r.live ? 'running' : r.status}${r.origin ? ` · ${r.origin.worker}` : ''}`;
  };
  // "Use this rung": with Further training for NAR on, the decoder trains on
  // from the rung first and the ladder finishes when it stops; otherwise the
  // ladder component links the rung and opens its cleanup modal itself.
  const ladderRef = useRef<Yue2LadderReviewHandle>(null);
  const [cleanupNote, setCleanupNote] = useState('');
  const decideMut = useMutation({
    mutationFn: (v: { pick: ReviewPick; narFurther: boolean; nar: { budget: number; lrScale: number; keepDelta: number; target: number | null; knee: boolean } }) =>
      decideReviewUse(v.pick, v.narFurther, v.nar),
    onSuccess: () => { void trainingWritePlan(client, null); },
    onError: err => setError(errorMessage(err)),
  });
  const onUse = async (_dir: string, step: number): Promise<boolean> => {
    if (!datasetId || !ladderRun) return true;
    setError(''); setCleanupNote('');
    let pick: ReviewPick;
    try {
      const ladder = await client.query({ ...runQueries.ladder(datasetId, ladderRun), staleTime: 0 });
      pick = pickFromLadder(ladder, step);
      if (pick.checkpointDir !== _dir) throw new Error('The selected checkpoint changed. Reload the ladder.');
    } catch (err) { setError(errorMessage(err)); return true; }
    const decision = await decideMut.mutateAsync({ pick, narFurther,
      nar: { budget: narBudget, lrScale: narLrScale, keepDelta: narKeepDelta, target: narTarget === '' ? null : narTarget, knee: narKnee } }).catch(() => null);
    if (!decision) return true;
    if (decision.outcome === 'skip') return false;
    if (decision.outcome === 'reject') {
      // Remote-origin NAR further training isn't supported yet (Reviewer/
      // Lead, round 3 #4) — reject outright rather than silently finishing/
      // linking/deleting instead, which would produce a different result
      // than what the user asked for with no clear sign anything was
      // skipped. Returning true tells the caller nothing further should run.
      setError(t('trainingStudio.refine.narRemoteUnsupported',
        'NAR further training on a ladder trained on {{worker}} is not supported yet. Turn off Further training for NAR to finish this rung directly, or pick a different rung.',
        { worker: decision.worker }));
      return true;
    }
    // Node admitted the captured decoder continuation after rechecking the rung.
    if (!decision.jobId) { setError('The review server did not start decoder training.'); return true; }
    setNarJob({ jobId: decision.jobId, step });
    setJob(await client.query(trainingQueries.job(null, decision.jobId)));
    setCleanupNote(t('trainingStudio.refine.narStarted', 'Decoder training on from step {{step}}; the adapter is linked when it stops.', { step }));
    return true;
  };
  // When the decoder follow-up ends, its last checkpoint is the adapter. A
  // Stop pressed during it means "no further": the same finish, on the last
  // complete checkpoint on disk.
  useEffect(() => {
    if (!narJob || !job || job.id !== narJob.jobId || (job.status !== 'done' && job.status !== 'cancelled') || !datasetId) return;
    const pending = narJob; setNarJob(null);
    void (async () => {
      try {
        const r = await client.query({ ...runQueries.jointRuns(datasetId), staleTime: 0 });
        const run = r.runs.find(x => x.jobId === pending.jobId);
        const last = run?.checkpoints.filter(c => c.arPath && c.narPath).sort(byNumber(x => x.step, 'desc'))[0];
        if (!run || !last) { setError(t('trainingStudio.refine.narNoCheckpoint', 'The decoder run left no complete checkpoint.')); return; }
        setLadderRun(run.jobId);
        await ladderRef.current?.finishPick(run.jobId, last.dir, last.step);
      } catch (err) { setError(errorMessage(err)); }
    })();
  }, [job?.id, job?.status]);

  // "Reviewing complete": the winner is found, the other rungs need no scores.
  // The Review phase then lists the ladder as scored, ready for Finish scored.
  const reviewedMut = useMutation({
    mutationFn: async (v: { datasetId: string; ladderRun: string; complete: boolean }) => {
      await setYue2ReviewComplete(v.datasetId, v.ladderRun, v.complete);
      return v.ladderRun;
    },
    onSuccess: () => { void trainingWritePlan(client, null); },
    onError: err => setError(errorMessage(err)),
  });
  const toggleReviewed = () => {
    if (!datasetId || !ladderRun) return;
    reviewedMut.mutate({ datasetId, ladderRun, complete: !runs.find(r => r.jobId === ladderRun)?.reviewComplete });
  };
  // Not silent and no onError: a failed Stop is the global toast's to report.
  const stopMut = useMutation({
    mutationFn: async (v: { jobId: string; worker: string | null }) => {
      await cancelJob(v.jobId, { worker: v.worker });
      return client.query(trainingQueries.job(v.worker, v.jobId));
    },
    onSuccess: (measured, vars) => { setJob(measured); void trainingWritePlan(client, vars.worker); },
  });
  const stop = () => { if (job) void stopMut.mutateAsync({ jobId: job.id, worker: trainingWorker }).catch(() => null); };

  if (!datasetId) return <p className="text-sm text-zinc-500">{t('trainingStudio.refine.noDataset', 'Pick a dataset first.')}</p>;
  // Once a run has stopped and none of its rungs is picked yet, say plainly
  // that the ladder isn't done until "Use this rung" is pressed.
  const ladderRunRec = runs.find(r => r.jobId === ladderRun);
  const ladderIsDecoderOnly = (ladderRunRec?.options as Record<string, unknown> | undefined)?.freezePlannerNow === true;
  const ladderIsRefinement = (ladderRunRec?.options as Record<string, unknown> | undefined)?.refinePlanner === true;
  // A primary run finishing is not itself a thing to "pick a rung" for — that
  // notice is only for a planner refinement or a decoder-only follow-up.
  const finishedUnpickedNotice = ladderRunRec && !ladderRunRec.live && ladderRunRec.status === 'done' && !ladder.some(c => c.dir === picked) && (ladderIsRefinement || ladderIsDecoderOnly)
    ? (ladderIsDecoderOnly
      ? t('trainingStudio.refine.noticeDecoderDone', 'Decoder training finished. Press Use this rung on its last checkpoint to link the adapter and clean up.')
      : t('trainingStudio.refine.noticePlannerDone', 'Refinement finished. Listen to the rungs, then press Use this rung on the one you choose. With Further training for NAR on, the decoder then trains on from that rung and the adapter is linked when it stops; off, the rung is linked as it is and you can clean up.'))
    : '';
  return (
    <div className="flex flex-col gap-4">
      <div className="rounded-xl border border-zinc-300/70 dark:border-white/10 bg-white/50 dark:bg-black/10 p-4">
        <div className="flex items-center gap-2 text-sm font-semibold text-zinc-800 dark:text-zinc-100"><Sparkles size={16} className="text-amber-500" />{t('trainingStudio.refine.title', 'Refine the planner')}{detail?.name ? ` · ${detail.name}` : ''}</div>
        <p className="mt-1 text-[12px] text-zinc-600 dark:text-zinc-400">{t('trainingStudio.refine.intro', 'The safe presets stop the planner at a conservative KL. Some artists take more. This continues a finished run with the planner live and the decoder along for the ride, saves a checkpoint at every KL rung up to the ceiling, and renders a preview per rung so you can hear where it starts to fall apart late in the song. Pick the last good rung.')}</p>
        <div className="mt-4 flex flex-col gap-4">
          <div className="flex flex-col gap-1">
            <ParamLabel label={t('trainingStudio.refine.source', 'Finished run')} info={t('trainingStudio.refine.sourceInfo', 'The run to continue from. Its last checkpoint is the starting point: the planner is unfrozen there and both halves train on. Refinements of refinements are fine; the run list shows what each one reached.')} />
            <div className="flex items-center gap-2">
              <div className="flex-1 min-w-0">
                <StyledSelect accent="amber" className="w-full" value={source} onChange={v => setSource(String(v))} disabled={active || busy} searchable={false}
                  placeholder={t('trainingStudio.refine.pick', 'Pick a run')}
                  options={finished.map(r => ({ value: r.jobId, label: runLabel(r), hint: `${r.checkpoints.length} checkpoints · ${r.status}` }))} />
              </div>
              <button type="button" onClick={() => remove(source)} disabled={!source || active || busy || (removeMut.isPending && removeMut.variables?.jobId === source)} title={t('trainingStudio.refine.deleteRun', 'Delete run')}
                className="p-2 rounded-lg border border-zinc-300/70 dark:border-white/10 text-zinc-500 hover:text-red-500 hover:border-red-500/40 disabled:opacity-40"><Trash2 size={14} /></button>
            </div>
          </div>

          <div className="rounded-lg border border-zinc-300/60 dark:border-white/5 p-3">
            <div className="text-[10px] font-semibold text-zinc-500 uppercase tracking-wider">{t('trainingStudio.refine.secPlanner', 'Planner ladder')}</div>
            <div className="mt-2 grid grid-cols-1 sm:grid-cols-3 gap-3">
              <label className="flex flex-col gap-1">
                <ParamLabel label={t('trainingStudio.refine.ceiling', 'KL ceiling')} meta={t('trainingStudio.refine.ceilingMeta', '0.5–4 · default 2.0')} info={t('trainingStudio.refine.ceilingInfo', 'The planner stops when its KL to the base model reaches this. Late-song decay has shown from about 1.7 on some albums and not at all by 1.8 on others, so the ceiling is a search range, not a target: pick the last good rung by ear.')} onReset={!active && !busy && ceiling !== 2.0 ? () => setCeiling(2.0) : undefined} />
                <input className={input} type="number" step="0.1" min={0.5} max={4} value={ceiling} disabled={active || busy} onChange={e => setCeiling(Number(e.target.value) || 2)} />
              </label>
              <label className="flex flex-col gap-1">
                <ParamLabel label={t('trainingStudio.refine.rung', 'Rung size (KL)')} meta={t('trainingStudio.refine.rungMeta', '0.05–1 · default 0.1')} info={t('trainingStudio.refine.rungInfo', 'A checkpoint is saved, and previews rendered, each time the KL reading crosses the next multiple of this. Smaller rungs give a finer ladder and more previews to listen to.')} onReset={!active && !busy && rung !== 0.1 ? () => setRung(0.1) : undefined} />
                <input className={input} type="number" step="0.05" min={0.05} max={1} value={rung} disabled={active || busy} onChange={e => setRung(Number(e.target.value) || 0.1)} />
              </label>
              <label className="flex flex-col gap-1">
                <ParamLabel label={t('trainingStudio.refine.lrScale', 'Learning rate (× run)')} meta={t('trainingStudio.refine.lrMeta', '0.05–1 · default 0.1')} info={t('trainingStudio.refine.lrInfo', 'Fraction of the source run\'s rate. A converged adapter restarted at full rate diverged in three steps, so refinement walks: the rate ramps up over the first 30 steps and halves itself whenever the KL jumps more than one rung between checkpoints. Lower if rungs are still being skipped.')} onReset={!active && !busy && lrScale !== 0.1 ? () => setLrScale(0.1) : undefined} />
                <input className={input} type="number" step="0.05" min={0.05} max={1} value={lrScale} disabled={active || busy} onChange={e => setLrScale(Math.max(0.05, Math.min(1, Number(e.target.value) || 0.1)))} />
              </label>
            </div>
          </div>

          <div className="rounded-lg border border-zinc-300/60 dark:border-white/5 p-3">
            <div className="text-[10px] font-semibold text-zinc-500 uppercase tracking-wider">{t('trainingStudio.refine.secDecoder', 'Decoder, after you pick a rung')}</div>
            <div className="mt-2 flex flex-wrap items-end gap-x-6 gap-y-3">
              <div className={`flex items-center gap-2 self-center ${active || busy ? 'opacity-50 pointer-events-none' : ''}`}>
                <Toggle id="refine-nar-further" checked={narFurther} onChange={setNarFurther} />
                <ParamLabel underline={false} className="text-xs normal-case tracking-normal font-normal text-zinc-700 dark:text-zinc-300" label={t('trainingStudio.refine.narFurther', 'Further training for NAR')} info={t('trainingStudio.refine.narFurtherInfo', 'When you press "Use this rung", the decoder trains on from that rung with the planner frozen, until the reconstruction target, the step budget, or the point where the reconstruction meter stops improving, whichever comes first. That final checkpoint becomes the adapter. Off: the rung is used as it is.')} onReset={!active && !busy && !narFurther ? () => setNarFurther(true) : undefined} />
              </div>
              <label className="flex flex-col gap-1 w-32">
                <ParamLabel label={t('trainingStudio.refine.narTarget', 'Recon target')} meta={t('trainingStudio.refine.narTargetMeta', 'default 0.25 · blank = knee')} info={t('trainingStudio.refine.narTargetInfo', 'Stop the decoder once its reconstruction error (how closely it reproduces the album\'s own latents on fixed probes; lower is better, typically 0.29–0.35 and falling) reaches this value. Some albums plateau above it; the knee rule and the step budget then stop the run instead.')} onReset={!active && !busy && narFurther && narTarget !== 0.25 ? () => setNarTarget(0.25) : undefined} />
                <input className={input} type="number" step="0.005" min={0} max={10} value={narTarget} placeholder={t('trainingStudio.refine.narKnee', 'knee')} disabled={active || busy || !narFurther}
                  onChange={e => setNarTarget(e.target.value === '' ? '' : Math.max(0, Number(e.target.value) || 0))} />
              </label>
              <label className="flex flex-col gap-1 w-32">
                <ParamLabel label={t('trainingStudio.refine.narBudget', 'NAR max steps')} meta={t('trainingStudio.refine.narBudgetMeta', 'default 250')} info={t('trainingStudio.refine.narBudgetInfo', 'The most decoder steps to train after the pick. At about 1.5 s a step, 250 is roughly 6 minutes.')} onReset={!active && !busy && narFurther && narBudget !== 250 ? () => setNarBudget(250) : undefined} />
                <input className={input} type="number" min={10} step={10} value={narBudget} disabled={active || busy || !narFurther} onChange={e => setNarBudget(Math.max(10, Math.round(Number(e.target.value) || 0)))} />
              </label>
              <label className="flex flex-col gap-1 w-32">
                <ParamLabel label={t('trainingStudio.refine.narLrScale', 'Decoder rate (× run)')} meta={t('trainingStudio.refine.narLrMeta', '0.05–1 · default 0.2')} info={t('trainingStudio.refine.narLrInfo', 'Fraction of the source run\'s rate for the decoder pass, on top of the same pacing the ladder used (its 30-step warm-up and any halving from skipped rungs). 0.1 is the ladder\'s own value; 0.2 is twice that. The plain run rate (1) threw a converged decoder out of its basin within six steps, so raise this in small steps and watch the reconstruction meter over the first checkpoints.')} onReset={!active && !busy && narFurther && narLrScale !== 0.2 ? () => setNarLrScale(0.2) : undefined} />
                <input className={input} type="number" step="0.05" min={0.05} max={1} value={narLrScale} disabled={active || busy || !narFurther} onChange={e => setNarLrScale(Math.max(0.05, Math.min(1, Number(e.target.value) || 0.1)))} />
              </label>
              <label className="flex flex-col gap-1 w-40">
                <ParamLabel label={t('trainingStudio.refine.narKeepDelta', 'Keep a checkpoint per recon drop')} meta={t('trainingStudio.refine.narKeepDeltaMeta', 'default 0.003')} info={t('trainingStudio.refine.narKeepDeltaInfo', 'During further decoder training a checkpoint is kept only when the reconstruction meter has dropped by at least this since the last kept one; the rest are deleted so the ladder shows real progress, not every 10 steps. The newest checkpoint is always kept.')} onReset={!active && !busy && narFurther && narKeepDelta !== 0.003 ? () => setNarKeepDelta(0.003) : undefined} />
                <input className={input} type="number" min={0} step={0.001} value={narKeepDelta} disabled={active || busy || !narFurther} onChange={e => setNarKeepDelta(Math.max(0, Number(e.target.value) || 0))} />
              </label>
              <div className={`flex items-center gap-2 self-center ${active || busy || !narFurther ? 'opacity-50 pointer-events-none' : ''}`}>
                <Toggle id="refine-nar-knee" checked={narKnee} onChange={setNarKnee} />
                <ParamLabel underline={false} className="text-xs normal-case tracking-normal font-normal text-zinc-700 dark:text-zinc-300" label={t('trainingStudio.refine.narKneeToggle', 'Stop at the plateau')} info={t('trainingStudio.refine.narKneeToggleInfo', 'Stop once a line fitted through the last 10 checkpoints (100 steps) gains under 0.5%: a real plateau, not one noisy reading. Off: train to the step budget or the recon target.')} onReset={!active && !busy && narFurther && !narKnee ? () => setNarKnee(true) : undefined} />
              </div>
            </div>
          </div>

          <div className="rounded-lg border border-zinc-300/60 dark:border-white/5 p-3">
            <div className="text-[10px] font-semibold text-zinc-500 uppercase tracking-wider">{t('trainingStudio.refine.secPreviews', 'Rung previews')}</div>
            <div className="mt-2 flex flex-wrap items-end gap-x-6 gap-y-3">
              <div className={`flex items-center gap-2 self-center ${active || busy ? 'opacity-50 pointer-events-none' : ''}`}>
                <Toggle id="refine-auto-preview" checked={autoPreview} onChange={setAutoPreview} />
                <ParamLabel underline={false} className="text-xs normal-case tracking-normal font-normal text-zinc-700 dark:text-zinc-300" label={t('trainingStudio.refine.autoPreview', 'Render previews at each rung')} info={t('trainingStudio.refine.autoPreviewInfo', 'Render the tracks for every rung as it lands, so the ladder is ready to listen to when the run ends. Off: render rungs by hand from the ladder.')} onReset={!active && !busy && !autoPreview ? () => setAutoPreview(true) : undefined} />
              </div>
              <div className={`flex items-center gap-2 self-center ${active || busy || !autoPreview ? 'opacity-50 pointer-events-none' : ''}`}>
                <Toggle id="refine-parallel" checked={parallel} onChange={setParallel} />
                <ParamLabel underline={false} className="text-xs normal-case tracking-normal font-normal text-zinc-700 dark:text-zinc-300" label={t('trainingStudio.refine.parallel', 'In parallel with training')} info={t('trainingStudio.refine.parallelInfo', 'Render while training continues instead of pausing it at each rung. Needs the VRAM for both (about 22 GB measured); renders run at about half speed and training a little slower. Untick on a smaller card.')} onReset={!active && !busy && autoPreview && !parallel ? () => setParallel(true) : undefined} />
              </div>
              <div className={`flex items-center gap-2 self-center ${active || busy ? 'opacity-50 pointer-events-none' : ''}`}>
                <Toggle id="refine-draft" checked={draft} onChange={setDraft} />
                <ParamLabel underline={false} className="text-xs normal-case tracking-normal font-normal text-zinc-700 dark:text-zinc-300" label={t('trainingStudio.refine.draft', 'Draft quality')} info={t('trainingStudio.refine.draftInfo', 'Previews only: the decoder runs 12 ODE steps instead of 32, with the velocity cache off (a raised cache ratio blunts artist likeness), about a third of the decoder time. Timbre is a little softer; structure, diction and late-song behaviour, which the planner sets, are unchanged. Off renders previews at production quality.')} onReset={!active && !busy && !draft ? () => setDraft(true) : undefined} />
              </div>
              <label className="flex flex-col gap-1 w-24">
                <ParamLabel label={t('trainingStudio.refine.takes', 'Tracks')} meta={t('trainingStudio.refine.takesMeta', '1–4 · default 2')} info={t('trainingStudio.refine.takesInfo', 'Tracks per rung, different seeds. Renders are not deterministic: one take can decay late while another from the same checkpoint is clean, so two is the minimum to trust a rung.')} onReset={!active && !busy && takes !== 2 ? () => setTakes(2) : undefined} />
                <input className={input} type="number" min={1} max={4} value={takes} disabled={active || busy} onChange={e => setTakes(Math.max(1, Math.min(4, Number(e.target.value) || 1)))} />
              </label>
              <label className="flex flex-col gap-1 w-28">
                <ParamLabel label={t('trainingStudio.refine.seconds', 'Length (s)')} meta={t('trainingStudio.refine.secondsMeta', '30–360 · default 300')} info={t('trainingStudio.refine.secondsInfo', 'Preview length. A take shorter than the planned song is cut mid-song at this limit and has no ending, which can read as corruption in its last seconds; the take then shows "preview_limit". Keep it long enough for a whole song (most albums fit in 300 s; 360 is the most).')} onReset={!active && !busy && seconds !== 300 ? () => setSeconds(300) : undefined} />
                <input className={input} type="number" min={30} max={360} step={30} value={seconds} disabled={active || busy} onChange={e => setSeconds(Math.max(30, Math.min(360, Number(e.target.value) || 300)))} />
              </label>
            </div>
          </div>
        </div>
        <div className="mt-3 flex items-center gap-3">
          <button type="button" onClick={start} disabled={!source || active || busy}
            className="px-4 py-2 rounded-lg text-xs font-semibold bg-amber-500 text-black hover:bg-amber-400 disabled:opacity-40 flex items-center gap-2">
            {busy || active ? <Loader2 size={14} className="animate-spin" /> : <Play size={14} />}
            {active ? t('trainingStudio.refine.running', 'Refining…') : t('trainingStudio.refine.start', 'Start refinement')}
          </button>
          {active && <button type="button" onClick={stop} className="text-xs text-red-600 dark:text-red-400 hover:underline">{t('trainingStudio.refine.stop', 'Stop')}</button>}
          {job && <span className="text-[11px] text-zinc-600 dark:text-zinc-400">{job.status} · {job.phase || 'waiting'}{job.total ? ` · step ${job.done} / ${job.total}` : ''}</span>}
        </div>
        {error && <div className="mt-2 text-xs text-red-600 dark:text-red-400">{error}</div>}
        {active && trainingWorker && !runs.some(r => r.jobId === job?.id) && <div className="mt-2 text-[11px] text-sky-700 dark:text-sky-300">
          {t('trainingStudio.yue2.method.awaitingMirror', 'Waiting for the first sync from {{worker}}', { worker: trainingWorker })}
        </div>}
        {job && <div className="mt-3"><Yue2SplitChart job={job} totalSteps={job.total || 0} options={runs.find(r => r.jobId === job.id)?.options} /></div>}
      </div>

      <div className="rounded-xl border border-zinc-300/70 dark:border-white/10 bg-white/50 dark:bg-black/10 p-4">
        <div className="flex flex-wrap items-end gap-3">
          <div className="flex flex-col gap-1 min-w-[280px] flex-1">
            <ParamLabel label={t('trainingStudio.refine.ladderRun', 'Ladder')} info={t('trainingStudio.refine.ladderInfo', 'A refinement run and its rungs. Rung cards carry the planner\'s KL and the decoder\'s reconstruction at that checkpoint, the rendered tracks, and your scores.')} />
            <div className="flex items-center gap-2">
              <div className="flex-1 min-w-0">
                <StyledSelect accent="amber" className="w-full" value={ladderRun} onChange={v => setLadderRun(String(v))} searchable={false}
                  placeholder={t('trainingStudio.refine.pickLadder', 'Pick a refinement run')}
                  options={runs.filter(r => r.checkpoints.some(c => c.kl !== undefined)).map(r => ({ value: r.jobId, label: runLabel(r), hint: `${r.checkpoints.filter(c => c.rung).length} rungs · ${r.checkpoints.length} checkpoints` }))} />
              </div>
              <button type="button" onClick={() => remove(ladderRun)} disabled={!ladderRun || !!runs.find(r => r.jobId === ladderRun)?.live || (removeMut.isPending && removeMut.variables?.jobId === ladderRun)}
                title={ladderRunRec?.origin
                  ? t('trainingStudio.refine.discardOnWorker', 'Discard on {{worker}} — no rung from this ladder, free its checkpoints and previews there too', { worker: ladderRunRec.origin.worker })
                  : t('trainingStudio.refine.deleteRun', 'Delete run')}
                className="p-2 rounded-lg border border-zinc-300/70 dark:border-white/10 text-zinc-500 hover:text-red-500 hover:border-red-500/40 disabled:opacity-40"><Trash2 size={14} /></button>
              {ladderRunRec?.origin && <span className="px-1.5 py-0.5 rounded text-[10px] font-semibold bg-violet-500/15 text-violet-700 dark:text-violet-300"
                title={t('trainingStudio.review.originInfo', 'Trained on this worker and mirrored here; previews and scoring run here.') as string}>{ladderRunRec.origin.worker}</span>}
              {ladderRunRec && <button type="button" disabled={reviewedMut.isPending} onClick={toggleReviewed}
                title={t('trainingStudio.refine.reviewCompleteInfo', 'You have found the winner and will not score the other rungs. The Review tab then counts this ladder as scored and offers it to Finish scored, which uses the best-scored rung.')}
                className={`px-3 py-2 rounded-lg text-xs font-semibold border ${ladderRunRec.reviewComplete ? 'border-emerald-500 text-emerald-700 dark:text-emerald-300 bg-emerald-500/10' : 'border-zinc-300/70 dark:border-white/10 text-zinc-600 dark:text-zinc-300 hover:bg-zinc-500/10'}`}>
                {ladderRunRec.reviewComplete ? t('trainingStudio.refine.reviewCompleteOn', 'Review complete ✓') : t('trainingStudio.refine.reviewComplete', 'Reviewing complete')}
              </button>}
            </div>
          </div>
        </div>
        <p className="mt-1 text-[11px] text-zinc-500">{t('trainingStudio.refine.ladderHint', 'A take marked preview_limit was cut at the length limit mid-song, so its abrupt end is the limit, not the planner. Renders are not deterministic: two tracks per rung is the minimum to trust a rung. Render adds more tracks to a rung with the count and length above.')}
          {' '}<a className="underline hover:text-zinc-700 dark:hover:text-zinc-300" href={yue2RungScoresExportUrl('csv')}>{t('trainingStudio.refine.exportCsv', 'Export all scores (CSV)')}</a>
          {' · '}<a className="underline hover:text-zinc-700 dark:hover:text-zinc-300" href={yue2RungScoresExportUrl('json')} target="_blank" rel="noreferrer">JSON</a></p>
        {finishedUnpickedNotice && <div className="mt-3 rounded-lg border border-amber-500/60 bg-amber-500/10 p-3 text-xs text-amber-800 dark:text-amber-200">
          {finishedUnpickedNotice}
        </div>}
        {cleanupNote && <div className="mt-2 text-[12px] text-emerald-700 dark:text-emerald-300">{cleanupNote}</div>}
        <Yue2LadderReview ref={ladderRef} datasetId={datasetId} datasetName={datasetName} run={ladderRunRec} previews={previews}
          renderOpts={{ seconds, takes, draft, arScale: (ladderRunRec?.options.preview as Yue2JointTrainRequest['preview'])?.arScale ?? YUE2_JOINT_LADDER_PREVIEW.arScale }} onUse={onUse} onPicked={setPicked} onError={setError} idPrefix="refine-rung"
          />
      </div>

    </div>
  );
};

export default RefinePanel;
