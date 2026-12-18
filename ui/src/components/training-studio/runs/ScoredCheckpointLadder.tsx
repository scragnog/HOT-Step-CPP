// ScoredCheckpointLadder.tsx — a run's checkpoint ladder as the same
// listening test YuE2's is (Yue2LadderReview): one rung per saved checkpoint
// with its takes, blind letters, likeness/corruption and notes, the album
// score, a floating scoreboard, "Render more", and "Use this …", which makes
// that step the adapter and opens the cleanup modal. Read from the run folder,
// so it survives a reload. MM3 and Flash both draw it; a ScoredLadderFamily
// names the queries, writes and wording that differ (Mm3CheckpointLadder.tsx,
// plugins/flash.tsx).
import { useMutation, useQuery, useQueryClient, type UseQueryOptions } from '@tanstack/react-query';
import type { TFunction } from 'i18next';
import { Trash2 } from 'lucide-react';
import React, { useRef, useState, type ReactNode } from 'react';
import { useTranslation } from 'react-i18next';
import { useReload } from '@/queries/training-runs/hooks';
import { confirmAction } from '@/stores/confirmStore';
import { confirmDeleteEntity } from '@/utils/confirmations';
import { trainingWritePlan } from '@/queries/training-runs/queries';
import type { ServerKey } from '@/queries/keys';
import { queryManager } from '@/queries/invalidation';
import type { Yue2CleanupChoice, Yue2CleanupPlan } from '@/services/trainingApi';
import { AlbumScoreBar, BlindRungsToggle, LadderCleanupModal, LadderScoreboard, type AlbumPatch, type CleanupItemRow, type RungPatch } from './LadderReview';
import { mib, useBlindRungs } from './ladderScoring';
import { scoredOverall } from './scoredLadderModel';
import { ScoredLadderRows, type ScoredAlbumScore, type ScoredLadder, type ScoredPreview, type ScoredRungScore } from './ScoredLadderRows';
import { checkpointRenderKey, useCheckpointRenderState } from './checkpointRenderState';
import { TrainingCheckpointLadder } from '@/components/training-studio/panels/TrainingPreviewPanel';
import { formatDateTime } from '@/utils/format/dateUtils';
import { errorMessage } from '@/utils/format/errorMessage';

type Dataset = { id: string; revision: string };
type Direction = 'under' | 'right' | 'over' | null;

/** What differs between the engines that draw this ladder: where the run's
 *  ladder is read from, the writes (score, select, cleanup, render, delete),
 *  what "use" does to the generation picker, and the words. */
export interface ScoredLadderFamily<L extends ScoredLadder = ScoredLadder> {
  /** Keys the shared "a render is running" mutation state. */
  renderFamily: Parameters<typeof checkpointRenderKey>[0];
  options: (datasetId: string, run: string) => UseQueryOptions<L, Error, L, ServerKey>;
  fetch: (datasetId: string, run: string) => Promise<L>;
  render: (datasetId: string, run: string, step: number, opts?: { seconds?: number; scaleMlp?: number }) => Promise<unknown>;
  setReviewComplete: (datasetId: string, run: string, complete: boolean) => Promise<{ reviewComplete: boolean }>;
  deleteRun: (datasetId: string, run: string) => Promise<unknown>;
  score: (body: { datasetId: string; runName: string; step: number; likeness?: number | null; corruption?: number | null;
    notes?: string; blind: boolean; blindLabel: string }) => Promise<{ score: ScoredRungScore }>;
  album: (body: { datasetId: string; runName: string; score?: number | null; instruments?: Direction; vocals?: Direction;
    notes?: string }) => Promise<{ score: ScoredAlbumScore }>;
  select: (dataset: Dataset, run: string, step: number) => Promise<{ ref: string; plan: Yue2CleanupPlan | null; presets?: number }>;
  cleanup: (dataset: Dataset, run: string, step: number, choice: Yue2CleanupChoice, blindLabel?: string) => Promise<{ freedBytes: number; done: string[] }>;
  /** What "use" does to the generation picker. */
  onUsed: (ref: string) => void;
  exportUrl?: (format: 'csv' | 'json') => string;
  useLabel: (t: TFunction) => string;
  hint: (t: TFunction) => string;
  deleteConfirm: (t: TFunction) => string;
  useNote: (t: TFunction, name: string, result: { presets?: number }) => string;
  cleanupRows: (t: TFunction, plan: Yue2CleanupPlan) => CleanupItemRow[];
  cleanupIntro: (t: TFunction) => string;
  scoreboardFormula: (t: TFunction) => string;
  captionLabel?: (t: TFunction) => (p: ScoredPreview) => string;
  /** Show each rung's training loss. Default on. */
  showRungLoss?: boolean;
  takeNote?: (t: TFunction) => (p: ScoredPreview) => string | undefined;
  /** Drawn under the rungs, e.g. the run's loss chart. */
  footer?: (ladder: L) => ReactNode;
}

export const ScoredCheckpointLadder: React.FC<{
  family: ScoredLadderFamily;
  datasetId: string;
  run: string;
  /** Changes when the live run reports a new preview, to re-read the folder. */
  reloadKey?: unknown;
  /** Render with the preview length and MLP scale the form shows now, as
   *  YuE2's Render does; absent = the run's own. */
  renderOpts?: { seconds?: number; scaleMlp?: number };
  /** The run picker, drawn under the heading as YuE2's is. */
  picker?: ReactNode;
}> = ({ family, datasetId, run, reloadKey, renderOpts, picker }) => {
  const { t } = useTranslation();
  const client = useQueryClient();
  const options = family.options(datasetId, run);
  const query = useQuery({ ...options, enabled: !!datasetId && !!run });
  useReload(options.queryKey, reloadKey);
  const [note, setNote] = useState('');
  const [error, setError] = useState('');
  const fail = (err: unknown) => setError(errorMessage(err));
  const refresh = () => void queryManager.invalidate(client, options.queryKey);
  const patchLadder = (fn: (l: ScoredLadder) => ScoredLadder) => client.setQueryData(options.queryKey, (old: ScoredLadder | undefined) => old && fn(old));
  const ladder = query.data;
  const blindRungs = useBlindRungs();
  // A checkpoint with no letter yet must not fall back to listing the rungs in
  // their real, revealing step order: no rungs and no scoring until it has one.
  const labelsPending = blindRungs && !!ladder && ladder.checkpoints.some(c => !ladder.blindLabels[c.step]);
  const blind = blindRungs && !!ladder && !labelsPending;
  const label = (step: number) => ladder?.blindLabels[step] ?? '';
  const rungName = (step: number) => blind
    ? t('trainingStudio.refine.blindRung', 'Rung {{label}}', { label: label(step) || '?' })
    : t('trainingStudio.refine.rungStep', 'Step {{step}}', { step });
  const idPrefix = `${family.renderFamily === 'minimax-m3' ? 'mm3' : family.renderFamily}-rung-${run}`;

  const renderKey = checkpointRenderKey(family.renderFamily, datasetId, run);
  const { rendering, renderError } = useCheckpointRenderState(renderKey);
  const [pickError, setPickError] = useState<{ step: number; message: string } | null>(null);
  const ladderKey = `${String(datasetId)}:${String(run)}`;
  const [ladderOf, setLadderOf] = useState(ladderKey);
  if (ladderOf !== ladderKey) {
    setLadderOf(ladderKey);
    setPickError(null);
  }
  const renderMut = useMutation({
    mutationKey: renderKey,
    mutationFn: (step: number) => family.render(datasetId, run, step, renderOpts),
    onMutate: () => {
      setError('');
    },
    onSuccess: refresh,
  });
  const reviewedMut = useMutation({
    mutationFn: (complete: boolean) => family.setReviewComplete(datasetId, run, complete),
    onSuccess: r => { patchLadder(l => ({ ...l, reviewComplete: r.reviewComplete })); void trainingWritePlan(client, null); },
    onError: fail,
  });
  const deleteMut = useMutation({
    mutationFn: () => family.deleteRun(datasetId, run),
    onSuccess: () => void trainingWritePlan(client, null),
    onError: fail,
  });
  const remove = () => {
    void confirmAction(
      confirmDeleteEntity({ entity: 'run', message: family.deleteConfirm(t) }),
    ).then((ok) => {
      if (!ok) return;
      setError('');
      deleteMut.mutate();
    });
  };

  // Rung scores: the click shows at once, and only the newest save for a
  // rung writes back, so an earlier reply cannot undo a later click (as YuE2).
  const scoreSeq = useRef<Record<number, number>>({});
  const [noteDraft, setNoteDraft] = useState<Record<number, string>>({});
  const [albumNote, setAlbumNote] = useState<string | undefined>(undefined);
  const notesKey = `${String(datasetId)}:${String(run)}`;
  const [notesOf, setNotesOf] = useState(notesKey);
  if (notesOf !== notesKey) {
    setNotesOf(notesKey);
    setNoteDraft({});
    setAlbumNote(undefined);
  }
  const patchScore = (step: number, patch: object) => patchLadder(l => {
    const rest = l.scores.filter(s => s.step !== step);
    const was = l.scores.find(s => s.step === step);
    return { ...l, scores: [...rest, { ...(was ?? { run, step, checkpointDir: '', loss: null, likeness: null, corruption: null, notes: '', blind: false, blindLabel: '', updatedAt: '' }), ...patch }] };
  });
  const scoreMut = useMutation({
    mutationFn: (v: { step: number; seq: number; patch: RungPatch }) =>
      family.score({ datasetId, runName: run, step: v.step, ...v.patch, blind, blindLabel: blind ? label(v.step) : '' }),
    onSuccess: (r, v) => { if (scoreSeq.current[v.step] === v.seq) patchScore(v.step, r.score); },
    onError: err => { fail(err); refresh(); },
  });
  const score = (step: number, patch: RungPatch) => {
    const seq = (scoreSeq.current[step] ?? 0) + 1;
    scoreSeq.current[step] = seq;
    patchScore(step, patch);
    scoreMut.mutate({ step, patch, seq });
  };
  const albumMut = useMutation({
    mutationFn: (patch: AlbumPatch) => family.album({ datasetId, runName: run, ...patch }),
    onSuccess: r => patchLadder(l => ({ ...l, album: r.score })),
    onError: fail,
  });

  // "Use this checkpoint", then the cleanup modal while the step is linked.
  // The ladder is re-read first so the dataset revision the command carries
  // is current and a checkpoint deleted since can't be picked.
  const [cleanup, setCleanup] = useState<{ dataset: { id: string; revision: string }; plan: Yue2CleanupPlan; blind: boolean; blindLabel: string } | null>(null);
  const [choice, setChoice] = useState<Yue2CleanupChoice>({ caches: true, otherCheckpoints: true, otherRuns: true, resume: true, otherPreviews: true });
  const selectMut = useMutation({
    mutationFn: async (step: number) => {
      const fresh = await family.fetch(datasetId, run);
      if (!fresh.checkpoints.some(c => c.step === step)) throw new Error('That checkpoint is no longer on disk. Reload the ladder.');
      return { dataset: fresh.dataset, ...(await family.select(fresh.dataset, run, step)) };
    },
    onMutate: () => { setError(''); setNote(''); setPickError(null); },
    onSuccess: (r, step) => {
      family.onUsed(r.ref);
      const name = blind ? rungName(step) : t('trainingStudio.refine.rungStep', 'Step {{step}}', { step });
      setNote(family.useNote(t, name, r));
      if (r.plan) setCleanup({ dataset: r.dataset, plan: r.plan, blind, blindLabel: blind ? label(step) : '' });
      refresh();
    },
    onError: (err, step) => setPickError({ step, message: errorMessage(err) }),
  });
  const cleanupMut = useMutation({
    mutationFn: (over: Yue2CleanupChoice) => family.cleanup(cleanup!.dataset, run, cleanup!.plan.step, over, cleanup!.blindLabel || undefined),
    onSuccess: r => {
      setNote(`${t('trainingStudio.refine.cleanupDone', 'Removed {{what}}; about {{size}} freed.', { what: r.done.join(', ') || 'nothing', size: mib(r.freedBytes) })}${cleanup?.blind ? ` ${t('trainingStudio.refine.blindReveal', 'Rung {{label}} was step {{step}}.', { label: cleanup.blindLabel, step: cleanup.plan.step })}` : ''}`);
      setCleanup(null);
      refresh();
    },
    onError: fail,
  });

  if (deleteMut.isSuccess) return null;
  if (!ladder) return query.error ? <div className="mt-2 text-xs text-rose-500">{query.error.message}</div> : null;
  if (!ladder.checkpoints.length && !ladder.previews.length) return null;
  const { overall, best } = scoredOverall(ladder);
  const scores = Object.fromEntries(ladder.scores.map(s => [s.step, s]));
  const scoreboardRows = ladder.checkpoints.map(c => {
    const o = overall.get(c.step) ?? null;
    return { step: c.step, likeness: scores[c.step]?.likeness ?? null, corruption: scores[c.step]?.corruption ?? null, overall: o === null ? null : { overall: o } };
  }).sort((a, b) => {
    if (blind) return label(a.step).localeCompare(label(b.step));
    if (a.overall && b.overall) return b.overall.overall - a.overall.overall || a.step - b.step;
    if (a.overall) return -1;
    if (b.overall) return 1;
    return a.step - b.step;
  });
  const items: CleanupItemRow[] = cleanup ? family.cleanupRows(t, cleanup.plan) : [];
  // Heading, picker, hint and dataset name in YuE2's order (Yue2AitkTrainCard
  // and Yue2LadderReview); reviewed, delete and the score export as Refine has them.
  return <TrainingCheckpointLadder>
    <div className="flex flex-wrap items-center gap-2">
      <p className="text-xs font-semibold text-zinc-700 dark:text-zinc-300 flex items-center gap-1.5">{t('trainingStudio.yue2.method.ladderTitle', 'Checkpoint ladder')} · {formatDateTime(ladder.createdAt)}{ladder.running ? ` · ${t('trainingStudio.yue2.method.ladderLive', 'training')}` : ''}
        {ladder.origin && <span className="px-1.5 py-0.5 rounded text-[10px] font-semibold bg-violet-500/15 text-violet-700 dark:text-violet-300"
          data-tooltip={t('trainingStudio.review.originInfo', 'Trained on this worker and mirrored here; previews and scoring run here.') as string}>{ladder.origin}</span>}</p>
      <span className="flex-1" />
      {ladder.checkpoints.length > 0 && <button type="button" disabled={reviewedMut.isPending} onClick={() => reviewedMut.mutate(!ladder.reviewComplete)}
        data-tooltip={t('trainingStudio.refine.reviewCompleteInfo', 'You have found the winner and will not score the other rungs. The Review tab then counts this ladder as scored and offers it to Finish scored, which uses the best-scored rung.')}
        className={`px-2.5 py-1 rounded-lg text-[11px] font-semibold border ${ladder.reviewComplete ? 'border-emerald-500 text-emerald-700 dark:text-emerald-300 bg-emerald-500/10' : 'border-zinc-300/70 dark:border-white/10 text-zinc-600 dark:text-zinc-300 hover:bg-zinc-500/10'}`}>
        {ladder.reviewComplete ? t('trainingStudio.refine.reviewCompleteOn', 'Review complete ✓') : t('trainingStudio.refine.reviewComplete', 'Reviewing complete')}
      </button>}
      {!ladder.running && <button type="button" onClick={remove} disabled={deleteMut.isPending}
        data-tooltip={t('trainingStudio.refine.deleteRun', 'Delete run')} aria-label={t('trainingStudio.refine.deleteRun', 'Delete run') as string}
        className="p-1.5 rounded-lg border border-zinc-300/70 dark:border-white/10 text-zinc-500 hover:text-red-500 hover:border-red-500/40 disabled:opacity-40"><Trash2 size={13} /></button>}
    </div>
    {picker}
    <p className="mt-1 text-[11px] text-zinc-500">{family.hint(t)}
      {family.exportUrl && <>{' '}<a className="underline hover:text-zinc-700 dark:hover:text-zinc-300" href={family.exportUrl('csv')}>{t('trainingStudio.refine.exportCsv', 'Export all scores (CSV)')}</a>
      {' · '}<a className="underline hover:text-zinc-700 dark:hover:text-zinc-300" href={family.exportUrl('json')} target="_blank" rel="noreferrer">JSON</a></>}</p>
    {ladder.datasetName && <h3 className="mt-2 text-sm font-semibold text-zinc-800 dark:text-zinc-100 break-words">{ladder.datasetName}</h3>}
    {cleanup && <LadderCleanupModal idPrefix={idPrefix} items={items} blind={cleanup.blind} choice={choice} onChoice={setChoice}
      cleaning={cleanupMut.isPending} onClose={() => setCleanup(null)} onCleanup={over => cleanupMut.mutate(over)}
      title={cleanup.blind
        ? t('trainingStudio.refine.blindCleanupTitle', 'Rung {{label}} is now the adapter. Clean up around it?', { label: cleanup.blindLabel })
        : t('trainingStudio.refine.cleanupTitle', 'Step {{step}} is now the adapter. Clean up around it?', { step: cleanup.plan.step })}
      intro={family.cleanupIntro(t)} />}
    {note && <div className="mt-2 text-[12px] text-emerald-700 dark:text-emerald-300">{note}</div>}
    {error && <div className="mt-2 text-[12px] text-rose-500">{error}</div>}
    {labelsPending ? <div className="mt-3 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-[12px] text-amber-800 dark:text-amber-200">
      {t('trainingStudio.refine.labelsPending', 'Blind labels for this run are not in yet — scoring opens once they are.')}
    </div> : <ScoredLadderRows ladder={ladder} useLabel={family.useLabel(t)} captionLabel={family.captionLabel?.(t)} takeNote={family.takeNote?.(t)} showLoss={family.showRungLoss !== false} rendering={rendering} renderError={renderError}
      picking={selectMut.isPending} pickError={pickError} onRender={step => {
        if (!client.isMutating({ mutationKey: renderKey, exact: true })) renderMut.mutate(step);
      }} onUse={step => selectMut.mutate(step)}
      review={{ blind, scores, notes: noteDraft, idPrefix, onScore: score, onNote: (step, v) => setNoteDraft(prev => ({ ...prev, [step]: v })) }}
      header={ladder.checkpoints.length > 0 && <>
        <BlindRungsToggle id={`blind-${idPrefix}`} checked={blindRungs} />
        <AlbumScoreBar album={ladder.album} pending={albumMut.isPending} onScore={patch => albumMut.mutate(patch)} note={albumNote} onNote={setAlbumNote} />
      </>} />}
    {best !== undefined && !labelsPending && <LadderScoreboard rows={scoreboardRows} bestStep={best} blind={blind} rungName={rungName} idPrefix={idPrefix}
      formula={family.scoreboardFormula(t)} />}
    {family.footer?.(ladder)}
  </TrainingCheckpointLadder>;
};

export default ScoredCheckpointLadder;
