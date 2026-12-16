// Yue2ScorePreviewModal.tsx — look at (and listen to) the planner's lead sheet
// before any audio is rendered.
//
// The plan stage takes seconds; the render takes minutes. A runaway plan —
// intro > verse for two hundred bars, no singing — is obvious on the score,
// so this is where to catch it. Three ways out: Continue renders THIS score
// (the engine skips its own plan stage), Retry plans again with a fresh seed,
// Cancel renders nothing.
//
// Playback is abcjs's own SynthController, the same one the Training Studio
// sheet preview uses; the first Play click is the user gesture the browser
// needs before an AudioContext may make sound, and it also fetches abcjs's
// soundfont from its default CDN. Nothing is bundled.

import React, { useEffect, useRef, useState } from 'react';
import ReactDOM from 'react-dom';
import { useTranslation } from 'react-i18next';
import { createScoreController, reportScorePlaybackError, scoreSynthOptions, withBundledScorePrograms } from '@/utils/abc/abcScorePlayback';
import { AlertTriangle, CheckCircle2, Download, Loader2, Minimize2, RefreshCw, X } from 'lucide-react';
import abcjs from 'abcjs';
import 'abcjs/abcjs-audio.css';
import { followNoteInBox } from '@/utils/abc/abcFollow';
import { saveText } from '@/utils/storage/saveFile';
import { formatClock } from '@/utils/format/format';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { alignLyrics, shiftToRequestedKey, transposeAbc } from './scoreTransforms';

export interface Yue2ScorePreviewData {
  abc: string;
  seed: number;
  end_reason: string;
  health: { verdict: string; reason: string; bars: number; estSeconds?: number; sections: string[] };
}

interface Props {
  open: boolean;
  /** null while the plan is still running. */
  data: Yue2ScorePreviewData | null;
  error: string | null;
  onContinue: () => void;
  /** A typed seed plans with exactly that seed; undefined draws a fresh one. */
  onRetry: (seed?: number) => void;
  /** The user edited the ABC; Continue renders the edited text. */
  onAbcChange: (abc: string) => void;
  lyrics: string;
  onLyricsChange: (lyrics: string) => void;
  requestedKey?: string;
  /** Hide the sheet but keep the plan (the Create panel shows a chip to reopen it). */
  onMinimize: () => void;
  onCancel: () => void;
}

export const Yue2ScorePreviewModal: React.FC<Props> = ({ open, data, error, onContinue, onRetry, onAbcChange, lyrics, onLyricsChange, requestedKey, onMinimize, onCancel }) => {
  const { t } = useTranslation();
  const scoreRef = useRef<HTMLDivElement | null>(null);
  const audioRef = useRef<HTMLDivElement | null>(null);
  const [seedText, setSeedText] = useState('');
  const [shiftText, setShiftText] = useState('0');
  const shiftValid = /^[+-]?0*(?:[0-9]|1[0-2])$/.test(shiftText);
  const [transformMessage, setTransformMessage] = useState('');
  const key = requestedKey?.trim();
  const transform = (fn: () => { abc: string; message?: string }) => {
    try {
      const result = fn();
      if (result.abc !== data?.abc) onAbcChange(result.abc);
      setTransformMessage(result.message ?? '');
    }
    catch (e) { setTransformMessage(e instanceof Error ? e.message : String(e)); }
  };
  const cancel = () => { setTransformMessage(''); onCancel(); };
  const align = (abc: string) => transform(() => {
    const result = alignLyrics(abc, lyrics);
    const messages = [result.abc !== abc
      ? t('createPanel.scoreAligned', 'Estimated alignment added. You can edit the w: lines.')
      : result.remaining
        ? t('createPanel.scoreNoVocalNotes', 'No lyrics were added. The matching sections have no singable Vocal notes.')
        : result.unmatched.length
          ? t('createPanel.scoreNoMatchingTags', 'No lyrics were added. No lyric tags with words match a score section.')
          : t('createPanel.scoreNoLyrics', 'No lyrics were added. Enter words within a tagged lyric section.')];
    if (result.remaining) messages.push(t('createPanel.scoreRemaining', '{{count}} syllables did not fit.', { count: result.remaining }));
    if (result.skipped.length) messages.push(t('createPanel.scoreSkippedSections', 'Score sections left without words ({{sections}}).', { sections: result.skipped.join(', ') }));
    if (result.unmatched.length) messages.push(t('createPanel.scoreUnmatchedTags', 'Lyric tags with words and no matching score section ({{tags}}).', { tags: result.unmatched.join(', ') }));
    return { abc: result.abc, message: messages.join(' ') };
  });
  const seedNum = seedText.trim() === '' ? undefined : Number(seedText);
  const seedBad = seedNum !== undefined && !Number.isInteger(seedNum);

  useEffect(() => {
    if (!open || !data?.abc || !scoreRef.current) return;
    // Typing re-renders; wait for a pause so each keystroke does not rebuild the synth.
    let stop: (() => void) | undefined;
    const timer = window.setTimeout(() => { stop = draw(); }, 300);
    return () => { window.clearTimeout(timer); stop?.(); };
    function draw(): (() => void) | undefined {
    if (!data || !scoreRef.current) return;
    scoreRef.current.innerHTML = '';
    let tunes: ReturnType<typeof abcjs.renderAbc> | undefined;
    try {
      tunes = abcjs.renderAbc(scoreRef.current, data.abc, { responsive: 'resize', add_classes: true });
    } catch {
      return;
    }
    if (!tunes?.[0] || !audioRef.current || !abcjs.synth.supportsAudio()) return;
    audioRef.current.innerHTML = '';
    const control = createScoreController();
    const box = scoreRef.current.parentElement;
    let lit: Element[] = [];
    control.load(audioRef.current, {
      onStart() { lit.forEach(el => el.classList.remove('abcjs-highlight')); lit = []; },
      onEvent(ev: { elements?: Element[][] }) {
        lit.forEach(el => el.classList.remove('abcjs-highlight'));
        lit = (ev.elements ?? []).flat();
        lit.forEach(el => el.classList.add('abcjs-highlight'));
        followNoteInBox(lit[0], box);
      },
      onFinished() { lit.forEach(el => el.classList.remove('abcjs-highlight')); lit = []; },
    }, { displayLoop: false, displayRestart: true, displayPlay: true, displayProgress: true, displayWarp: false });
    void control.setTune(withBundledScorePrograms(tunes[0]), false, scoreSynthOptions).catch(reportScorePlaybackError);
    // Continue/Cancel/Retry all close or replace the sheet; the synth keeps
    // playing on its own AudioContext unless it is told to stop.
    return () => { try { control.pause(); } catch { /* nothing was playing */ } };
    }
  }, [open, data?.abc]);

  // The whole score is already in the client, so this needs no server round-trip.
  // MuseScore, EasyABC and abcjs all read plain ABC, so a text blob is enough.
  const downloadAbc = () => {
    if (!data?.abc) return;
    const title = data.abc.match(/^T:(.+)$/m)?.[1]?.trim() || 'lead-sheet';
    // Anything that is not a letter, number, underscore or hyphen becomes a
    // hyphen — so accented titles survive and slashes never reach the OS.
    const slug = (title.replace(/[^\p{L}\p{N}_-]+/gu, '-').replace(/^-+|-+$/g, '') || 'lead-sheet').slice(0, 60);
    saveText(data.abc, `${slug}.abc`, "text/plain;charset=utf-8");
  };

  if (!open) return null;

  const verdict = data?.health.verdict;
  const verdictTone = verdict === 'runaway' ? 'text-red-600 dark:text-red-400'
    : verdict === 'long' ? 'text-amber-600 dark:text-amber-400'
    : 'text-emerald-600 dark:text-emerald-400';

  return ReactDOM.createPortal(
    <div className="fixed inset-0 z-[10000] flex items-center justify-center bg-black/60 backdrop-blur-sm p-4" data-portal-layer>
      <div className="w-full max-w-4xl max-h-[90vh] flex flex-col rounded-2xl bg-white dark:bg-zinc-900 border border-zinc-200 dark:border-white/10 shadow-2xl">
        <div className="flex items-center justify-between px-5 py-3 border-b border-zinc-200 dark:border-white/10">
          <div>
            <h3 className="text-sm font-bold text-zinc-900 dark:text-white">
              {t('createPanel.yue2ScorePreviewTitle', 'Lead sheet preview')}
            </h3>
            <p className="text-[11px] text-zinc-500">
              {t('createPanel.yue2ScorePreviewHint', 'The planner wrote this score for your caption and lyrics. Continue renders exactly this; Retry plans again with a new seed.')}
            </p>
          </div>
          <div className="flex items-center gap-1">
            <button onClick={onMinimize} className="p-1 rounded-lg text-zinc-500 hover:text-zinc-900 dark:hover:text-white" title={t('createPanel.yue2ScoreMinimise', 'Minimise (keeps the plan)')}>
              <Minimize2 size={16} />
            </button>
            <button onClick={cancel} className="p-1 rounded-lg text-zinc-500 hover:text-zinc-900 dark:hover:text-white" title={t('common.cancel', 'Cancel')}>
              <X size={16} />
            </button>
          </div>
        </div>

        <div className="flex-1 min-h-0 overflow-auto px-5 py-3 space-y-3">
          {!data && !error && (
            <div className="flex items-center gap-2 text-xs text-zinc-600 dark:text-zinc-400 py-8 justify-center">
              <Loader2 size={14} className="animate-spin" /> {t('createPanel.yue2ScorePlanning', 'Planning the lead sheet…')}
            </div>
          )}
          {error && (
            <div className="flex items-start gap-2 text-xs text-red-600 dark:text-red-400">
              <AlertTriangle size={14} className="mt-0.5 shrink-0" /> <span>{error}</span>
            </div>
          )}
          {data && (
            <>
              <div className={`flex items-start gap-2 text-xs ${verdictTone}`}>
                {verdict === 'healthy' ? <CheckCircle2 size={14} className="mt-0.5 shrink-0" /> : <AlertTriangle size={14} className="mt-0.5 shrink-0" />}
                <span>
                  <span className="font-semibold uppercase tracking-wider">{verdict}</span> — {data.health.reason}
                  {data.health.estSeconds ? ` · ~${formatClock(data.health.estSeconds)}` : ''}
                  {` · seed ${data.seed}`}
                  {data.health.sections.length ? ` · ${data.health.sections.join(' → ')}` : ''}
                </span>
              </div>
              {/* Same paper as the Training Studio sheet viewer: white, black
                  ink, the playing note lit amber. Two nested divs on purpose —
                  abcjs's responsive mode rewrites the inline style of the div
                  it renders into, so the scroll box must be its parent. */}
              <div className="bg-white rounded-lg border border-zinc-200 dark:border-white/10 overflow-y-auto overflow-x-hidden" style={{ maxHeight: '50vh' }}>
                <div ref={scoreRef} className="text-black p-2 [&_svg]:fill-current [&_.abcjs-highlight]:fill-amber-500 [&_.abcjs-highlight]:stroke-amber-500" />
              </div>
              <div ref={audioRef} className="text-xs" />
              <div className="flex flex-wrap items-end gap-2 text-xs">
                <div>
                  <ParamLabel label={t('createPanel.scoreTranspose', 'Transpose (semitones)')} info={t('createPanel.scoreTransposeInfo', 'Shift the score by -12 to +12 semitones.')} />
                  <input aria-label={t('createPanel.scoreTranspose', 'Transpose (semitones)')} type="text" value={shiftText} onChange={e => setShiftText(e.target.value)}
                    onKeyDown={e => {
                      const { selectionStart, selectionEnd } = e.currentTarget;
                      if ((e.key === '-' || e.key === '+') && !e.ctrlKey && !e.metaKey && !e.altKey
                          && shiftText && selectionStart === selectionEnd) {
                        e.preventDefault();
                        setShiftText(e.key + (shiftText === '0' ? '' : shiftText.replace(/^[+-]/, '')));
                      }
                    }}
                    className="w-16 rounded border border-zinc-300 dark:border-white/10 bg-transparent px-2 py-1" />
                </div>
                <button className="px-3 py-1 rounded border border-zinc-300 dark:border-white/10" disabled={!shiftValid} onClick={() => transform(() => ({ abc: transposeAbc(data.abc, Number(shiftText)) }))}>{t('createPanel.scoreApplyTranspose', 'Transpose')}</button>
                {key && <button className="px-3 py-1 rounded border border-zinc-300 dark:border-white/10" onClick={() => transform(() => ({ abc: transposeAbc(data.abc, shiftToRequestedKey(data.abc, key)) }))}>{t('createPanel.scoreToRequestedKey', 'To requested key')}: {key}</button>}
                <button className="px-3 py-1 rounded border border-zinc-300 dark:border-white/10" onClick={() => align(data.abc)}>{t('createPanel.scoreAlign', 'Align lyrics (estimate)')}</button>
              </div>
              {transformMessage && <p role="status" className="text-xs text-amber-700 dark:text-amber-300">{transformMessage}</p>}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <label className="block text-[11px] text-zinc-500">
                  {t('createPanel.yue2ScoreEdit', 'ABC (editable — Continue renders what is here)')}
                  <textarea value={data.abc} onChange={e => { setTransformMessage(''); onAbcChange(e.target.value); }} spellCheck={false}
                    className="mt-1 w-full h-48 resize-y rounded-lg border border-zinc-300 dark:border-white/10 bg-zinc-50 dark:bg-black/30 p-2 font-mono text-[10px] text-zinc-800 dark:text-zinc-300" />
                </label>
                <label className="block text-[11px] text-zinc-500">
                  {t('createPanel.yue2ScoreLyrics', 'Lyrics (editable — Continue uses what is here)')}
                  <textarea value={lyrics} onChange={e => { setTransformMessage(''); onLyricsChange(e.target.value); }}
                    className="mt-1 w-full h-48 resize-y rounded-lg border border-zinc-300 dark:border-white/10 bg-zinc-50 dark:bg-black/30 p-2 text-xs text-zinc-800 dark:text-zinc-300" />
                </label>
              </div>
            </>
          )}
        </div>

        <div className="flex items-center justify-end gap-2 px-5 py-3 border-t border-zinc-200 dark:border-white/10">
          <button onClick={cancel}
            className="px-3 py-1.5 rounded-lg text-xs font-semibold border border-zinc-300 dark:border-white/10 text-zinc-700 dark:text-zinc-300 hover:bg-zinc-100 dark:hover:bg-white/5">
            {t('common.cancel', 'Cancel')}
          </button>
          <button onClick={downloadAbc} disabled={!data}
            className="px-3 py-1.5 rounded-lg text-xs font-semibold border border-zinc-300 dark:border-white/10 text-zinc-700 dark:text-zinc-300 hover:bg-zinc-100 dark:hover:bg-white/5 disabled:opacity-40 flex items-center gap-1.5">
            <Download size={12} /> {t('createPanel.yue2ScoreDownload', 'Download .abc')}
          </button>
          <input value={seedText} onChange={e => setSeedText(e.target.value)} inputMode="numeric" placeholder={t('createPanel.yue2ScoreSeedPlaceholder', 'seed (blank = new)')}
            className={`w-28 px-2 py-1.5 rounded-lg text-xs border bg-transparent text-zinc-700 dark:text-zinc-300 ${seedBad ? 'border-red-500' : 'border-zinc-300 dark:border-white/10'}`} />
          <button onClick={() => { setTransformMessage(''); onRetry(seedNum); }} disabled={(!data && !error) || seedBad}
            className="px-3 py-1.5 rounded-lg text-xs font-semibold border border-amber-500/50 text-amber-700 dark:text-amber-300 hover:bg-amber-500/10 disabled:opacity-40 flex items-center gap-1.5">
            <RefreshCw size={12} /> {t('createPanel.yue2ScoreRetry', 'Retry')}
          </button>
          <button onClick={() => { setTransformMessage(''); onContinue(); }} disabled={!data}
            className="px-4 py-1.5 rounded-lg text-xs font-semibold bg-gradient-to-r from-pink-600 to-purple-600 text-white hover:from-pink-500 hover:to-purple-500 disabled:opacity-40">
            {t('createPanel.yue2ScoreContinue', 'Continue — render this score')}
          </button>
        </div>
      </div>
    </div>,
    document.body,
  );
};
