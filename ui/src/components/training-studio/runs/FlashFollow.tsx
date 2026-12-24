// FlashFollow.tsx — the score check on a Flash run (server flashFollowCheck.ts): the panel that starts,
// watches and stops it, and the mark each checked step carries. It never picks a step. Marks are not drawn
// while the steps hide behind letters.
import { Check, Loader2, Square } from 'lucide-react';
import { useState } from 'react';
import { useTranslation } from 'react-i18next';
import type { TFunction } from 'i18next';
import type { FlashFollowMark, FlashFollowResult, FlashFollowSong, FlashLadderPreview, FlashLadderResponse } from '../../../../../server/src/contracts/flashTraining';
import { ModelManagerModal } from '@/components/model-manager/ModelManagerModal';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { useActiveTrainingJob, useReload } from '@/queries/training-runs/hooks';
import { runQueries } from '@/queries/training-runs/queries';
import { useTrainingStore } from '@/stores/trainingStore';

const BUTTON = 'px-3 py-1.5 rounded-lg text-xs font-semibold bg-amber-500/15 border border-amber-500/25 text-amber-600 dark:text-amber-400 hover:bg-amber-500/25 disabled:opacity-40 transition-colors flex items-center gap-1.5';
const MARK_STYLE: Record<FlashFollowMark, string> = {
  follows: 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300',
  partly: 'bg-amber-500/15 text-amber-700 dark:text-amber-300',
  loses: 'bg-rose-500/15 text-rose-700 dark:text-rose-300',
  unknown: 'bg-zinc-500/15 text-zinc-600 dark:text-zinc-300',
};

export function flashTakeNote(t: TFunction, { noVocalNotes, differentTestSong, endedOnItsOwn: ended, ditStep }: FlashLadderPreview) {
  return [
    noVocalNotes && t('trainingStudio.flash.noVocalNotes', 'The score has no vocal notes'),
    differentTestSong && t('trainingStudio.flash.differentTestSong', 'The mark comes from other songs'),
    ditStep && t('trainingStudio.flash.finishedDit', 'Heard with the finished DiT (step {{step}})', { step: ditStep }),
    ended === true ? t('trainingStudio.flash.endedOnItsOwn', 'This preview ended on its own')
      : ended === false && t('trainingStudio.flash.hitLimit', 'This preview hit the length limit'),
  ].filter(Boolean).join(' · ') || undefined;
}

/** Compare only pairs that Whisper could read on both sides. The note test has its own exclusions. */
function wordMark(t: TFunction, songs: FlashFollowSong[], base: FlashFollowSong[]) {
  const notes = {
    instrumental: t('trainingStudio.flash.wordsInstrumental', 'instrumental'),
    language: t('trainingStudio.flash.wordsLanguage', 'language unsupported by Whisper'),
    'no-model': t('trainingStudio.flash.wordsNoModel', 'no Whisper model installed'),
    'no-cli': t('trainingStudio.flash.wordsNoCli', 'Whisper CLI missing'),
    failed: t('trainingStudio.flash.wordsFailed', 'transcription failed'),
    unclear: t('trainingStudio.flash.wordsUnclear', "couldn't tell"),
  };
  let right = 0, baseRight = 0, total = 0;
  const skipped = new Set<string>();
  for (const [i, song] of songs.entries()) {
    const save = song.words, ref = base[i]?.words;
    if (!save || !ref || song.seed !== base[i].seed) continue;
    if (typeof save === 'string') skipped.add(notes[save]);
    else if (typeof ref === 'string') skipped.add(t('trainingStudio.flash.wordsBaseSkip', 'base model: {{reason}}', { reason: notes[ref] }));
    else if (save.total === ref.total) {
      right += save.right;
      baseRight += ref.right;
      total += save.total;
    }
  }
  if (!total && !skipped.size) return null;
  const result = total ? t('trainingStudio.flash.wordsResult', '{{save}}% (base {{base}}%)',
    { save: Math.round(100 * right / total), base: Math.round(100 * baseRight / total) }) : '';
  const reason = [...skipped].join(' · ');
  const value = result && reason ? t('trainingStudio.flash.wordsPartial', '{{result}} · other song: {{reason}}', { result, reason }) : result || reason;
  return <span className="text-[11px] text-zinc-600 dark:text-zinc-300 tabular-nums"
    title={t('trainingStudio.flash.wordsInfo', 'Whisper compares the words it hears with the lyrics. Only songs it could check for both models count. This never stops training.')}>
    {t('trainingStudio.flash.words', 'Words: {{value}}', { value })}
  </span>;
}

/** One step's mark, with its numbers on hover. Nothing for a step that was not checked. */
export function FlashFollowBadge({ follow, step }: { follow?: FlashFollowResult; step: number }) {
  const { t } = useTranslation();
  if (!follow) return null;
  const checked = follow.steps.find(s => s.step === step);
  if (!checked) return null;
  const marks: Record<FlashFollowMark, string> = {
    follows: t('trainingStudio.flash.followFollows', 'Follows the score'),
    partly: t('trainingStudio.flash.followPartly', 'Partly follows the score'),
    loses: t('trainingStudio.flash.followLoses', 'Loses the tune'),
    unknown: t('trainingStudio.flash.followUnknown', 'Score check could not tell'),
  };
  const share = (value: number | null) => value === null ? t('trainingStudio.flash.followNone', 'none') : value.toFixed(2);
  const song = (s: FlashFollowSong) => s.error
    ? t('trainingStudio.flash.followSongError', 'could not be transcribed ({{error}})', { error: s.error })
    : t('trainingStudio.flash.followSongNumbers', 'vocal {{vocal}} ({{late}} allowing a late line), instruments {{instruments}}',
      { vocal: share(s.vocal), late: share(s.late), instruments: share(s.instruments) })
      + (s.judges ? '' : ` · ${t('trainingStudio.flash.followSongUnjudged', 'not counted: the base model loses this song too')}`);
  const badge = <ParamLabel label={marks[checked.mark]}
    meta={t('trainingStudio.flash.followMeta', 'passes at vocal 0.85 (or 0.75 late), instruments 0.70')}
    info={<>{checked.songs.map((s, i) => <span key={s.seed} className="block">
      {t('trainingStudio.flash.followSong', 'Song {{n}}', { n: i + 1 })}{': '}{song(s)}
    </span>)}</>}>
    <span tabIndex={0} data-follow={checked.mark} className={`px-1.5 py-0.5 rounded text-[10px] font-semibold ${MARK_STYLE[checked.mark]}`}>{marks[checked.mark]}</span>
  </ParamLabel>;
  return <>{badge}{wordMark(t, checked.songs, follow.base)}</>;
}

/** What the check found over the whole run. */
export function FlashFollowSummary({ follow }: { follow: FlashFollowResult }) {
  const { t } = useTranslation();
  const lost = follow.base.filter(s => !s.judges).length;
  return <>
    {follow.steps.length > 0 && lost < follow.base.length && <p className="text-zinc-700 dark:text-zinc-200">{follow.lastFollowing !== undefined
      ? t('trainingStudio.flash.followLast', 'Step {{step}} is the last checked step that follows the score. Start listening there.', { step: follow.lastFollowing })
      : t('trainingStudio.flash.followNoStep', 'No checked step follows the score on both songs.')}</p>}
    {lost > 0 && <p className="text-amber-600 dark:text-amber-400">{lost === follow.base.length
      ? t('trainingStudio.flash.followBaseLostAll', 'The base model does not follow these scores either, so the check cannot judge this run.')
      : t('trainingStudio.flash.followBaseLostOne', 'The base model does not follow one of the two scores either, so only the other song counts.')}</p>}
  </>;
}

export function FlashFollowPanel({ ladder, blind }: { ladder: FlashLadderResponse; blind: boolean }) {
  const { t } = useTranslation();
  const worker = useTrainingStore(s => s.trainingWorker);
  const datasetOpen = useTrainingStore(s => s.selectedDatasetId === ladder.dataset.id);
  const start = useTrainingStore(s => s.startFlashFollow);
  const cancel = useTrainingStore(s => s.cancelJob);
  const storeError = useTrainingStore(s => s.error);
  const [asked, setAsked] = useState(false);
  const [models, setModels] = useState(false);
  const active = useActiveTrainingJob();
  const job = active?.datasetId === ladder.dataset.id ? active : null;
  const busy = job?.status === 'queued' || job?.status === 'running';
  const check = job?.kind === 'flash-follow' ? job : null;
  const key = runQueries.flashLadder(ladder.dataset.id, ladder.run).queryKey;
  useReload(key, check ? `${check.id}:${check.done}:${check.status}` : undefined);
  const { follow, followProblem } = ladder;
  const checking = busy && !!check && ladder.following;
  const judged = !follow || follow.base.some(s => s.judges);  // no step can be judged by songs the base model loses too
  const left = !judged ? 0 : ladder.checkpoints.filter(c => !follow?.steps.some(s => s.step === c.step)).length;
  if (!ladder.checkpoints.length || ladder.running) return null;
  const step = Number(check?.phase?.split(':')[1]);
  return <div className="mt-3 rounded-lg border border-zinc-300/70 dark:border-white/10 p-3 text-xs space-y-2" data-testid="flash-follow">
    <div className="flex flex-wrap items-center gap-3">
      <ParamLabel className="text-xs font-semibold" label={t('trainingStudio.flash.followTitle', 'Score check')}
        info={t('trainingStudio.flash.followInfo', 'Trained too long, the music stops playing the score written for it. This plays the same two songs on every saved step, writes down the notes it hears and compares them with the score. It does not judge likeness and does not pick a step: listen to the ones that follow the score and choose by ear.')} />
      {checking ? <>
        <span role="status" className="flex items-center gap-1.5 text-zinc-600 dark:text-zinc-300 tabular-nums"><Loader2 size={12} className="animate-spin" />
          {check.status === 'queued' || !check.total ? t('trainingStudio.flash.followQueued', 'Waiting for the GPU')
            : blind || !step ? t('trainingStudio.flash.followChecking', 'Checking {{n}} of {{total}}', { n: Math.min(check.done + 1, check.total), total: check.total })
              : t('trainingStudio.flash.followCheckingStep', 'Checking step {{step}} ({{n}} of {{total}})', { step, n: Math.min(check.done + 1, check.total), total: check.total })}</span>
        <button type="button" className={BUTTON} onClick={() => void cancel()}><Square size={11} />{t('trainingStudio.flash.followStop', 'Stop the check')}</button>
      </> : !followProblem && (left > 0 || !follow) && worker === null && <button type="button" className={BUTTON} disabled={busy || !datasetOpen}
        onClick={() => { setAsked(true); void start(ladder.run); }}><Check size={12} />{follow?.steps.length
          ? t('trainingStudio.flash.followRest', 'Check the other {{n}} steps', { n: left })
          : t('trainingStudio.flash.followStart', 'Check which steps follow the score')}</button>}
    </div>
    {followProblem === 'transcriber' && <p className="text-amber-600 dark:text-amber-400">
      {t('trainingStudio.flash.followNoTranscriber', 'The score check needs SheetSage2, which is not installed.')}{' '}
      <button type="button" className="underline font-semibold" onClick={() => setModels(true)}>{t('trainingStudio.flash.followInstall', 'Install it from Models')}</button>
    </p>}
    {followProblem === 'no-score' && <p className="text-zinc-500">{t('trainingStudio.flash.followNoScore', "This run's LM writes no scores, so there is nothing to check.")}</p>}
    {asked && !busy && (check?.error || storeError) && <p role="alert" className="text-rose-500">{check?.error || storeError}</p>}
    {follow && (blind ? <p className="text-zinc-500">{t('trainingStudio.flash.followBlind', 'The marks show once blind review is off.')}</p> : <FlashFollowSummary follow={follow} />)}
    {models && <ModelManagerModal onClose={() => setModels(false)} />}
  </div>;
}
