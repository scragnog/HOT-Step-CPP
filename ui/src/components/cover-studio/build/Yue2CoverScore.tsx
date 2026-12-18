import React, { useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { downloadAbcMidi } from '@/utils/abc/abcMidi';
import { AbcChart } from '@/components/cover-studio/lyrics/AbcChart';
import { MusicXmlImport } from '@/components/cover-studio/lyrics/MusicXmlImport';
import { Toggle } from '@/components/shared/controls/Toggle';
import type { ScoreRange } from './prepareView';
import { useYue2LeadSheet } from './useYue2LeadSheet';
import type { Yue2CoverJob, Yue2CoverReadiness } from '@/services/yue2CoverApi';

interface Props {
  height: number;
  /** ABC beside the rendered score instead of above it. */
  wide: boolean;
  sourceReady: boolean;
  sourceMode: 'audio' | 'musicxml';
  readiness: Yue2CoverReadiness | null;
  job: Yue2CoverJob | null;
  preparing: boolean;
  error: string;
  abc: string;
  sourceKey: string;
  scoreSource?: string | null;
  chordQuality?: 'estimated' | 'transcribed' | 'provided' | null;
  /** The confirmed score has been approved for rendering. */
  approved: boolean;
  /** One edit of the score: the Apply button of the ABC text, a chart edit or an import. */
  onAbcChange: (value: string) => void;
  onTranscribe: () => void;
  onCancel: () => void;
  /** The score is locked (Prepare's lyrics step, or a confirmed structure):
   *  no ABC, chart or import edits and no dragging a section marker. */
  readOnly: boolean;
  /** A section marker dropped on a bar. */
  onMoveSection: (index: number, bar: number) => void;
  /** The bars (1-based, inclusive) selected in Prepare's strip, drawn highlighted. */
  highlightBars: [number, number] | null;
  /** Play these bars, or (range null) stop the player however it was started.
   *  A new object each time, so the same request is acted on again. */
  play: { range: ScoreRange | null } | null;
  /** Whether a range started by `play` is sounding. */
  onPlaying: (playing: boolean) => void;
  /** The score section now playing or just picked. */
  onSection?: (index: number) => void;
}

export const Yue2CoverScore: React.FC<Props> = p => {
  const { t } = useTranslation();
  // The ABC text is typed freely and applied as one edit, so Prepare's undo has one step per Apply.
  const [typed, setTyped] = useState({ for: p.abc, text: p.abc });
  if (typed.for !== p.abc) setTyped({ for: p.abc, text: p.abc });
  const draft = typed.text;
  // The left pane shows the raw ABC or the same score as a song chart.
  const [view, setView] = useState<'abc' | 'chart'>(() =>
    localStorage.getItem('cover-studio-abcView') === 'chart' ? 'chart' : 'abc');
  useEffect(() => { localStorage.setItem('cover-studio-abcView', view); }, [view]);
  const [click, setClick] = useState(() => localStorage.getItem('cover-studio-barClick') !== 'off');
  useEffect(() => { localStorage.setItem('cover-studio-barClick', click ? 'on' : 'off'); }, [click]);
  const busy = p.preparing || p.job?.status === 'queued' || p.job?.status === 'running';
  // Side by side, the ABC and the score share the panel's height, less its
  // heading, the import row and the approve button.
  const boxHeight = p.wide ? Math.max(128, p.height - 158) : undefined;
  const { notation, audio, previewValid, playingBar, playBar } = useYue2LeadSheet({
    abc: p.abc,
    height: boxHeight,
    maxHeight: p.wide ? undefined : '12rem',
    resetKey: JSON.stringify([p.sourceMode, p.sourceKey, p.readOnly]),
    cover: true,
    click,
    onMoveSection: p.readOnly ? undefined : p.onMoveSection,
    highlightBars: p.highlightBars,
    play: p.play,
    onPlaying: p.onPlaying,
    onSection: p.onSection,
  });
  const viewToggle = <div className="inline-flex items-center gap-2">
    <div className="inline-flex rounded-md border border-zinc-300 dark:border-white/10 text-[11px]">
      {(['abc', 'chart'] as const).map(mode => <button key={mode} type="button" onClick={() => setView(mode)}
        className={`px-2 py-0.5 ${view === mode ? 'bg-cyan-500/20 text-cyan-700 dark:text-cyan-300' : 'text-zinc-500'}`}>
        {mode === 'abc' ? 'ABC' : 'Chart'}</button>)}
    </div>
    <button type="button" onClick={() => downloadAbcMidi(p.abc, `score-${p.sourceKey || 'cover'}`)}
      title={t('cover.prepare.score.downloadMidiInfo')}
      className="text-[11px] text-cyan-700 dark:text-cyan-300 hover:underline">{t('cover.prepare.score.downloadMidi')}</button>
    <Toggle size="sm" accent="cyan" checked={click} onChange={setClick} label="Bar click"
      info="Plays a click on beat 1 of every bar, so a score whose bar lines are a beat off the song is easy to hear." />
  </div>;
  const editor = view === 'chart' && p.abc.trim()
    ? <AbcChart abc={p.abc} disabled={busy || p.readOnly} height={boxHeight ?? 320} playingBar={playingBar}
      onAbcChange={p.onAbcChange} onPlayBar={playBar} />
    : <div className="space-y-1">
      <textarea aria-label="Editable ABC score" value={draft} disabled={busy} readOnly={p.readOnly} onChange={e => setTyped({ for: p.abc, text: e.target.value })}
        placeholder="Paste an ABC score here to skip transcription" style={{ height: p.wide && boxHeight ? boxHeight - 24 : boxHeight }}
        className={`w-full ${p.wide ? 'resize-none' : 'h-28 resize-y'} rounded-lg border border-zinc-300 dark:border-white/10 bg-white dark:bg-black/20 p-2 text-xs font-mono text-zinc-900 dark:text-white`} />
      {!p.readOnly && <button type="button" onClick={() => p.onAbcChange(draft)} disabled={busy || draft === p.abc}
        className="text-xs text-cyan-700 dark:text-cyan-300 disabled:opacity-40">{t('cover.prepare.score.applyAbc')}</button>}
    </div>;
  const transcribe = <button onClick={p.onTranscribe} disabled={!p.sourceReady || busy || p.readiness?.ready === false}
    className="rounded-lg bg-cyan-500/20 px-3 py-1.5 text-xs text-cyan-700 dark:text-cyan-300 disabled:opacity-40">
    {p.abc ? 'Retranscribe' : 'Transcribe full score'}
  </button>;
  // The ABC and the score, under the import row so both start level. The
  // score scales to its column (responsive: 'resize'), so the half-width one
  // zooms out. Wrapping it in MusicXmlImport or not (and a new sourceKey)
  // remounts scoreRef's div, which is why the render effect keys on those too.
  const sheet = <div className={`grid gap-3 items-start ${p.wide ? 'grid-cols-2' : 'grid-cols-1'}`}>
    {/* Imported scores have no import row, so the toggle sits on the box. */}
    <div className="min-w-0">{(p.sourceMode !== 'audio' || p.readOnly) && p.abc.trim() && <div className="mb-1 flex justify-end">{viewToggle}</div>}{editor}</div>
    {notation}
    <div className={p.wide ? '' : 'order-last'}>
      {p.approved && <p className="text-xs text-emerald-600 dark:text-emerald-400">{t('cover.prepare.score.approved')}</p>}
    </div>
    {audio}
  </div>;

  return (
    <div className="min-h-0 flex-shrink-0 border-t border-zinc-200 dark:border-white/10 p-4 space-y-3 overflow-y-auto max-h-[calc(100%-160px)]" style={{ height: p.height }}>
      <div>
        <h3 className="text-sm font-semibold text-zinc-800 dark:text-zinc-200">YuE2 lead sheet</h3>
        <p className="text-xs text-zinc-500">{p.sourceMode === 'audio'
          ? 'Transcribe the source melody and chords or paste ABC, then fix its sections and confirm the structure.'
          : 'Review the imported ABC score, then fix its sections and confirm the structure.'}</p>
      </div>
      {p.sourceMode === 'audio' && p.readiness?.message && <p className="text-xs text-amber-600 dark:text-amber-400">{p.readiness.message}</p>}
      {busy && (
        <div className="space-y-1 text-xs text-zinc-500">
          <p>{p.preparing ? 'Preparing source audio…' : `${p.job?.phase || 'Queued'}${p.job?.total ? ` · ${p.job.done}/${p.job.total}` : ''}`}</p>
          <button onClick={p.onCancel} className="text-red-500">Cancel transcription</button>
        </div>
      )}
      {p.error && <p role="alert" className="text-xs text-red-500">{p.error}</p>}
      {p.chordQuality && <p className="text-xs text-zinc-500">{t('cover.chordQuality', 'Chords')}: {p.chordQuality === 'estimated'
        ? t('cover.chordEstimated', 'estimated, review before approving') : p.chordQuality === 'provided'
        ? t('cover.chordProvided', 'provided') : t('cover.chordTranscribed', 'transcribed')}</p>}
      {p.scoreSource === 'dataset' && <p className="text-xs text-cyan-600 dark:text-cyan-300">Score from dataset · editable</p>}
      {p.abc.trim() && !previewValid && <p className="text-xs text-amber-500">The ABC could not be previewed. Check its notation before confirming.</p>}
      {p.sourceMode === 'audio' && !p.readOnly
        ? <MusicXmlImport key={p.sourceKey} abc={p.abc} disabled={busy} onAbcChange={p.onAbcChange} action={transcribe}
          wide={p.wide} toggle={p.abc.trim() ? viewToggle : undefined}>{sheet}</MusicXmlImport>
        : sheet}
    </div>
  );
};
