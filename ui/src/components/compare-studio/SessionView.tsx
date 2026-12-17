// SessionView.tsx - one Compare session: sticky transport, take rows, diff trace.
// Keys: Space play/pause, 1-9 switch active take, B (or Tab) A/B quick switch.

import React, { useMemo, useState } from 'react';
import { ConfirmDialog } from '@/components/shared/overlays/ConfirmDialog';
import { useTranslation } from 'react-i18next';
import { Play, Pause, ArrowLeft, Archive, ArchiveRestore, Trash2, X } from 'lucide-react';
import { useQueries, useQuery } from '@tanstack/react-query';
import { compareQueries } from '@/queries/compare/queries';
import { songsOptions } from '@/queries/shell-queue/songs';
import { useArchiveCompareSession, useDeleteCompareSession } from '@/queries/compare/writes';
import type { CompareAnalysis, CompareSession } from '@/services/compareApi';
import { useAbEngine, type AbEngine, type AbTake } from './useAbEngine';
import { useAbTime } from './abEngine/useAbTime';
import { TakeRow } from './TakeRow';
import { DiffTrace } from './DiffTrace';
import { CompareSpectrum } from './CompareSpectrum';
import { LoopOverlay, Playhead } from './Waveform';
import { Toggle } from '@/components/shared/controls/Toggle';
import { usePersistedState } from '@/hooks/usePersistedState';
import { formatClock } from '@/utils/format/format';
import { QueryError } from '@/components/shared/feedback/QueryError';
import { initialPair, normalizePair, setSlot, tapTake, toggleTarget, type AbPair } from './abPair';
import { useGlobalEvent } from '@/hooks/useGlobalEvent';

interface CompareSource extends AbTake {
  songId: string;
  variant: 'raw' | 'pp';
}

const mmss = (s: number) => formatClock(s);

const TimeLabel: React.FC<{ engine: AbEngine; duration: number }> = ({ engine, duration }) => {
  const t = useAbTime(engine);
  return (
    <span className="font-mono text-xs text-zinc-500 tabular-nums">
      {mmss(t)} / {mmss(duration)}
    </span>
  );
};

const SeekBar: React.FC<{ engine: AbEngine; duration: number }> = ({ engine, duration }) => {
  const seekAt = (e: React.PointerEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    if (!duration) return;
    engine.seek(Math.min(Math.max((e.clientX - r.left) / r.width, 0), 1) * duration);
  };
  return (
    <div
      role="slider"
      aria-valuemin={0}
      aria-valuemax={duration}
      className="relative flex-1 h-8 rounded-md bg-zinc-200 dark:bg-zinc-800 cursor-pointer touch-none overflow-hidden"
      onPointerDown={(e) => {
        e.currentTarget.setPointerCapture(e.pointerId);
        seekAt(e);
      }}
      onPointerMove={(e) => {
        if (e.buttons) seekAt(e);
      }}
    >
      <LoopOverlay loop={engine.loop} duration={duration} />
      <Playhead engine={engine} duration={duration} />
    </div>
  );
};

interface Props {
  session: CompareSession;
  onBack: () => void;
}

export const SessionView: React.FC<Props> = ({ session, onBack }) => {
  const { t } = useTranslation();
  const takes = session.takes;
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [showSpectrum, setShowSpectrum] = usePersistedState('hs-compare-show-spectrum', false);
  const [levelMatch, setLevelMatch] = usePersistedState('hs-compare-level-match', false);
  const archive = useArchiveCompareSession();
  const remove = useDeleteCompareSession();

  // One analysis entry per take, shared with any other view that asked for
  // the same song. A failed analysis stays local to its take row.
  const { analysis, analysisQueries } = useQueries({
    queries: useMemo(() => takes.map((tk) => compareQueries.analysis(tk.songId)), [takes]),
    combine: (results) => {
      const analysis: Record<string, CompareAnalysis> = {};
      results.forEach(({ data }, i) => {
        if (data) analysis[takes[i].songId] = data;
      });
      return { analysis, analysisQueries: results };
    },
  });

  const library = useQuery(songsOptions());
  const { sources, processedBySong } = useMemo(() => {
    const urls = new Map(library.data?.songs.map((song) => [song.id, song.masteredAudioUrl]));
    const raw: CompareSource[] = [];
    const processed = new Map<string, CompareSource>();
    for (const take of takes) {
      if (!take.audioUrl) continue;
      const songId = take.songId;
      raw.push({
        id: songId,
        songId,
        url: take.audioUrl,
        variant: 'raw',
        integratedLufs: analysis[songId]?.integratedLufs,
      });
      const url = urls.get(songId);
      if (url && url !== take.audioUrl) {
        // A replacement PP file must never reuse the previous file's decoded buffer.
        processed.set(songId, { id: `pp:${songId}:${url}`, songId, url, variant: 'pp' });
      }
    }
    return { sources: [...raw, ...processed.values()], processedBySong: processed };
  }, [takes, analysis, library.data]);

  const baselineId = session.baselineSongId ?? takes[0]?.songId ?? null;
  const sourceIds = useMemo(() => sources.map((source) => source.id), [sources]);
  const [rawPair, setPair] = useState<AbPair>(() => initialPair(sourceIds, baselineId));
  const pair = useMemo(
    () => normalizePair(rawPair, sourceIds, baselineId),
    [rawPair, sourceIds, baselineId],
  );
  const engine = useAbEngine(sources, pair, levelMatch);
  const activeId = engine.activeId;
  const activeRawId = sources.find(
    (source) => source.id === activeId && source.variant === 'raw',
  )?.songId;
  const duration =
    engine.duration ||
    Math.max(0, ...takes.map((tk) => analysis[tk.songId]?.durationSec ?? tk.duration ?? 0));

  const diffQuery = useQuery({
    ...compareQueries.diff(activeRawId ?? '', baselineId ?? ''),
    enabled: !!activeRawId && !!baselineId && activeRawId !== baselineId,
  });

  const activateTake = (id: string) => {
    if (!sourceIds.includes(id)) return;
    setPair((p) => tapTake(normalizePair(p, sourceIds, baselineId), activeId, id));
    void engine.unlock();
    engine.setActive(id);
  };
  const setAbSlot = (slot: 'a' | 'b', id: string) =>
    setPair((p) => setSlot(normalizePair(p, sourceIds, baselineId), slot, id));
  const abSwitch = () => {
    const target = toggleTarget(pair, activeId);
    if (target) {
      void engine.unlock();
      engine.setActive(target);
    }
  };
  const sourceLabel = (id: string | null) => {
    const source = sources.find((item) => item.id === id);
    if (!source) return '-';
    const number = takes.findIndex((take) => take.songId === source.songId) + 1;
    if (!processedBySong.has(source.songId)) return String(number);
    return `${number} ${source.variant === 'pp' ? t('compare.pp', 'PP') : t('compare.raw', 'Raw')}`;
  };

  useGlobalEvent('keydown', (e) => {
      const el = e.target as HTMLElement | null;
      if (el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.isContentEditable))
        return;
      const onControl = el?.closest('button, a, [tabindex]');
      if (e.code === 'Space' && !onControl) {
        e.preventDefault();
        void engine.unlock().then(() => engine.toggle());
        return;
      }
      const tabSwitch = e.key === 'Tab' && engine.isPlaying && !e.shiftKey && !onControl;
      if (
        (e.key.toLowerCase() === 'b' || tabSwitch) &&
        !e.ctrlKey &&
        !e.metaKey &&
        !e.altKey &&
        sources.length > 1
      ) {
        e.preventDefault();
        abSwitch();
        return;
      }
      const n = parseInt(e.key, 10);
      if (n >= 1 && n <= 9 && takes[n - 1]) {
        e.preventDefault();
        activateTake(takes[n - 1].songId);
      }
  });

  const setIn = () => {
    const now = engine.getCurrentTime();
    const end = engine.loop && engine.loop.end > now + 0.1 ? engine.loop.end : duration;
    if (end - now > 0.1) engine.setLoop({ start: now, end });
  };
  const setOut = () => {
    const now = engine.getCurrentTime();
    const start = engine.loop && engine.loop.start < now - 0.1 ? engine.loop.start : 0;
    if (now - start > 0.1) engine.setLoop({ start, end: now });
  };

  const titleOf = (id: string | null) => takes.find((tk) => tk.songId === id)?.title || id || '';
  const spectrumSource = (id: string) => {
    const songId = sources.find((source) => source.id === id)?.songId;
    return { id, label: `${sourceLabel(id)} · ${titleOf(songId ?? null)}` };
  };
  const btn =
    'h-10 px-3 rounded-lg text-xs font-semibold border border-zinc-300 dark:border-white/10 text-zinc-700 dark:text-zinc-300 hover:border-pink-400';

  return (
    <div className="flex flex-col min-h-0 h-full">
      <ConfirmDialog
        isOpen={confirmDelete}
        title={t('compare.deleteTitle', 'Delete comparison')}
        message={t(
          'compare.deleteConfirm',
          'Delete this comparison and its scores? Songs stay in the library.',
        )}
        danger
        onConfirm={() => {
          setConfirmDelete(false);
          remove.mutate(session.id, { onSuccess: () => onBack() });
        }}
        onCancel={() => setConfirmDelete(false)}
      />
      <div className="sticky top-0 z-10 px-3 sm:px-4 py-3 bg-white/90 dark:bg-zinc-950/90 backdrop-blur border-b border-zinc-200 dark:border-white/5">
        <div className="flex items-center gap-2 mb-2">
          <button
            onClick={onBack}
            className="p-2 rounded-lg text-zinc-500 hover:text-pink-400"
            aria-label={t('compare.back', 'Back to sessions')}
          >
            <ArrowLeft size={18} />
          </button>
          <div className="min-w-0 flex-1">
            <div className="text-sm font-bold truncate text-zinc-900 dark:text-zinc-100">
              {session.name}
            </div>
            <div className="text-[11px] text-zinc-500">
              {session.group || t('compare.ungrouped', 'Ungrouped')} · {session.scored}/
              {session.total} {t('compare.scored', 'scored')}
            </div>
          </div>
          <button
            onClick={() => archive.mutate({ id: session.id, archived: !session.archived })}
            className="p-2 rounded-lg text-zinc-500 hover:text-pink-400"
            data-tooltip={
              session.archived
                ? t('compare.unarchive', 'Unarchive')
                : t('compare.archive', 'Archive')
            }
            aria-label={
              session.archived
                ? t('compare.unarchive', 'Unarchive')
                : t('compare.archive', 'Archive')
            }
          >
            {session.archived ? <ArchiveRestore size={18} /> : <Archive size={18} />}
          </button>
          <button
            onClick={() => {
              setConfirmDelete(true);
            }}
            className="p-2 rounded-lg text-zinc-500 hover:text-red-400"
            data-tooltip={t('compare.delete', 'Delete')}
            aria-label={t('compare.delete', 'Delete')}
          >
            <Trash2 size={18} />
          </button>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={() => void engine.unlock().then(() => engine.toggle())}
            className="w-12 h-12 shrink-0 rounded-full bg-pink-500 hover:bg-pink-400 text-white flex items-center justify-center"
            aria-label={engine.isPlaying ? t('compare.pause', 'Pause') : t('compare.play', 'Play')}
          >
            {engine.isPlaying ? <Pause size={22} /> : <Play size={22} />}
          </button>
          {sources.length > 1 && (
            <button
              onClick={abSwitch}
              className="h-12 min-w-[48px] px-3 shrink-0 rounded-xl border-2 border-pink-500 text-pink-500 hover:bg-pink-500/10 flex flex-col items-center justify-center leading-tight"
              data-tooltip={t(
                'compare.sourceSwitchInfo',
                'Switch between the sources in slot A and slot B at the same playhead. Press B or use Set A and Set B to choose the pair.',
              )}
              aria-label={t('compare.abSwitch', 'A/B switch')}
            >
              <span className="text-sm font-black">A/B</span>
              <span className="text-[10px] font-mono whitespace-nowrap">
                {t('compare.abSlots', 'A: {{a}} / B: {{b}}', {
                  a: sourceLabel(pair.a),
                  b: sourceLabel(pair.b),
                })}
              </span>
            </button>
          )}
          <SeekBar engine={engine} duration={duration} />
          <span className="hidden sm:inline">
            <TimeLabel engine={engine} duration={duration} />
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-2 mt-2">
          <button className={btn} onClick={setIn}>
            {t('compare.loopIn', 'In')}
          </button>
          <button className={btn} onClick={setOut}>
            {t('compare.loopOut', 'Out')}
          </button>
          {engine.loop && (
            <button
              className={`${btn} flex items-center gap-1`}
              onClick={() => engine.setLoop(null)}
            >
              <X size={12} /> {t('compare.loopClear', 'Clear loop')} {mmss(engine.loop.start)}-
              {mmss(engine.loop.end)}
            </button>
          )}
          <span className="sm:hidden">
            <TimeLabel engine={engine} duration={duration} />
          </span>
          <div className="ml-auto">
            <Toggle
              size="sm"
              accent="pink"
              checked={engine.levelMatch}
              onChange={setLevelMatch}
              aria-label={t('compare.levelMatch', 'Level match')}
              label={t('compare.levelMatch', 'Level match')}
              info={t(
                'compare.rawLevelMatchInfo',
                'Matches Raw sources to the quietest measured take. PP sources play at their saved level.',
              )}
            />
          </div>
          {pair.a && pair.b && (
            <Toggle
              size="sm"
              accent="pink"
              checked={showSpectrum}
              onChange={setShowSpectrum}
              aria-label={t('compare.spectrum', 'Spectrum')}
              label={t('compare.spectrum', 'Spectrum')}
              info={t(
                'compare.spectrumInfo',
                'Show the average or live spectra of slot A and slot B at their saved levels.',
              )}
            />
          )}
        </div>
        <div className="text-[10px] text-zinc-500 mt-1 hidden sm:block">
          {t(
            'compare.sourceKeysHint',
            'Space play/pause, 1-9 play Raw, B switches A/B, drag a waveform to set a loop',
          )}
        </div>
      </div>

      <div className="flex-1 overflow-y-auto px-3 sm:px-4 py-3 flex flex-col gap-3">
        {showSpectrum && pair.a && pair.b && (
          <CompareSpectrum
            a={spectrumSource(pair.a)}
            b={spectrumSource(pair.b)}
            loadBuffer={engine.loadBuffer}
            getAnalyser={engine.getAnalyser}
            isPlaying={engine.isPlaying}
            modeStorageKey="hs-compare-spectrum-mode"
          />
        )}
        {library.isError && !library.data && (
          <QueryError error={library.error} onRetry={() => void library.refetch()} />
        )}
        {takes.length === 0 && (
          <div className="text-sm text-zinc-500">
            {t('compare.noTakes', 'No takes in this comparison.')}
          </div>
        )}
        {takes.map((tk, i) => (
          <TakeRow
            key={tk.songId}
            sessionId={session.id}
            index={i}
            take={tk}
            criteria={session.criteria}
            analysis={analysis[tk.songId] ?? null}
            analysisLoading={!!analysisQueries[i]?.isPending}
            analysisError={analysisQueries[i]?.error}
            onAnalysisRetry={() => void analysisQueries[i]?.refetch()}
            engine={engine}
            duration={duration}
            isBaseline={tk.songId === baselineId}
            processedId={processedBySong.get(tk.songId)?.id}
            pair={sources.length > 1 ? pair : null}
            onActivate={activateTake}
            onSetSlot={setAbSlot}
          />
        ))}
        {activeRawId && takes.length > 1 && (
          <>
            <DiffTrace
              diff={
                diffQuery.data &&
                diffQuery.data.a === activeRawId &&
                diffQuery.data.b === baselineId
                  ? diffQuery.data
                  : null
              }
              activeTitle={titleOf(activeRawId)}
              baselineTitle={titleOf(baselineId)}
              same={activeRawId === baselineId}
            />
            {diffQuery.isError && (
              <QueryError error={diffQuery.error} onRetry={() => void diffQuery.refetch()} />
            )}
          </>
        )}
      </div>
    </div>
  );
};
