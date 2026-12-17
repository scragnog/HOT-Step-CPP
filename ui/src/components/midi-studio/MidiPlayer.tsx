// MidiPlayer.tsx — live piano roll + synced playback for MIDI Studio
//
// Plays the ORIGINAL track (audio element) and the transcribed MIDI (WebAudio
// synth) in sync, with an equal-power crossfade slider between them — hear
// either or both. In live mode it consumes the job's SSE event stream, so
// notes appear on the roll (and become playable) while transcription is still
// running; for finished jobs it loads notes.json and offers the same player.
//
// The session (notes, synth, transport, mixer) lives in `useMidiSession`; the
// canvas and its playhead loop live in `useMidiRoll`. This file is the view.

import React, { useRef } from 'react';
import { Pause, Play, Radio } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { channelLabel, midiPhaseLabel } from '@/services/midiStudioApi';
import { MidiProgramSelect } from './MidiTrackControls';
import { QueryError } from '@/components/shared/feedback/QueryError';
import { formatClock } from '@/utils/format/format';
import { PPS, PROVISIONAL, ROLL_H, familyColor } from './midiRoll';
import { trackKey, useMidiSession } from './useMidiSession';
import { useMidiRoll } from './useMidiRoll';

interface Props {
  jobId: string;
  sourceAudioUrl?: string;
  live: boolean;
  performance?: {
    busy: boolean;
    onProgram: (source: number, target: number) => void;
  };
}

export const MidiPlayer: React.FC<Props> = ({ jobId, sourceAudioUrl, live, performance }) => {
  const { t } = useTranslation();
  const {
    notesQuery,
    parsed,
    notes,
    families,
    noteCount,
    duration,
    frontier,
    chunks,
    liveDone,
    isPlaying,
    crossfade,
    curTime,
    setCurTime,
    redraw,
    muted,
    soloed,
    audioRef,
    synthRef,
    togglePlay,
    toggleMute,
    toggleSolo,
    setCrossfade,
    seekTo,
  } = useMidiSession({ jobId, sourceAudioUrl, live });
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const { onScroll } = useMidiRoll({
    canvasRef,
    scrollRef,
    notes,
    synthRef,
    grid: notesQuery.data?.grid,
    frontier,
    duration,
    curTime,
    setCurTime,
    isPlaying,
    noteCount,
    redraw,
  });

  const fmt = (s: number) => formatClock(s);
  const tracks = parsed?.channels ?? [];

  return (
    <div className="mt-3">
      {notesQuery.isError && (
        <QueryError
          error={notesQuery.error}
          onRetry={() => void notesQuery.refetch()}
          className="mb-2"
        />
      )}
      {sourceAudioUrl && <audio ref={audioRef} src={sourceAudioUrl} preload="metadata" />}

      {/* transport */}
      <div className="flex items-center gap-3 gap-y-2 flex-wrap mb-2">
        <button
          onClick={togglePlay}
          disabled={!sourceAudioUrl}
          className="w-9 h-9 rounded-full bg-pink-500 hover:bg-pink-400 text-white flex items-center justify-center disabled:opacity-40 transition-colors"
          aria-label={isPlaying ? t('midiStudio.player.pause') : t('midiStudio.player.play')} data-tooltip={isPlaying ? t('midiStudio.player.pause') : t('midiStudio.player.play')}
        >
          {isPlaying ? <Pause size={16} /> : <Play size={16} className="ml-0.5" />}
        </button>
        <span className="text-[11px] tabular-nums text-zinc-500 dark:text-zinc-400 w-[86px]">
          {fmt(curTime)} / {fmt(duration)}
        </span>

        {/* crossfade: original <-> MIDI */}
        <div className="flex items-center gap-2">
          <span
            className={`text-[11px] ${crossfade < 50 ? 'font-semibold text-zinc-800 dark:text-zinc-200' : 'text-zinc-400 dark:text-zinc-500'}`}
          >
            {t('midiStudio.player.original')}
          </span>
          <input
            type="range"
            min={0}
            max={100}
            value={crossfade}
            onChange={(e) => setCrossfade(Number(e.target.value))}
            className="w-36 accent-pink-500"
            data-tooltip={t('midiStudio.player.crossfade')}
          />
          <span
            className={`text-[11px] ${crossfade > 50 ? 'font-semibold text-zinc-800 dark:text-zinc-200' : 'text-zinc-400 dark:text-zinc-500'}`}
          >
            MIDI
          </span>
        </div>

        {live && !liveDone && chunks && (
          <span className="flex items-center gap-1.5 text-[11px] text-pink-500 dark:text-pink-400">
            <Radio size={11} className="animate-pulse" />
            {midiPhaseLabel(t, chunks.phase, chunks.sub) ??
              t('midiStudio.player.liveChunk', { done: chunks.done, total: chunks.total })}
          </span>
        )}
        <span className="text-[11px] text-zinc-400 dark:text-zinc-500">
          {t('midiStudio.player.noteCount', { count: noteCount })}
        </span>
      </div>

      {/* legend + per-track mute/solo (affects the MIDI side only) */}
      {families.length > 0 && (
        <div className="flex flex-col gap-1 mb-2">
          {families.map((f) => {
            const track = tracks.find((ch) => trackKey(ch) === f);
            const isMuted = muted.has(f);
            const isSolo = soloed.has(f);
            const audible = soloed.size > 0 ? isSolo : !isMuted;
            return (
              <span
                key={f}
                className={`flex flex-wrap items-center gap-2 text-[11px] rounded-md px-2 py-1 border transition-colors ${
                  isSolo
                    ? 'border-pink-500/60 bg-pink-500/10 text-zinc-800 dark:text-zinc-200'
                    : 'border-transparent text-zinc-600 dark:text-zinc-400'
                } ${audible ? '' : 'opacity-45'}`}
              >
                <span
                  className="w-2.5 h-2.5 rounded-sm inline-block flex-shrink-0"
                  style={{ backgroundColor: familyColor(f) }}
                />
                <span className={isMuted && soloed.size === 0 ? 'line-through' : ''}>
                  {track
                    ? channelLabel(track)
                    : f === PROVISIONAL
                      ? t('midiStudio.player.provisional')
                      : f.replace(/_/g, ' ')}
                </span>
                {track && (
                  <span className="text-zinc-400 dark:text-zinc-500">
                    {t('midiStudio.player.noteCount', { count: track.noteCount })}
                  </span>
                )}
                {track && !track.isDrums && performance && track.program <= 127 && (
                  <MidiProgramSelect
                    value={track.program}
                    disabled={performance.busy}
                    onChange={(program) =>
                      performance.onProgram(track.sourceProgram ?? track.program, program)
                    }
                  />
                )}
                <button
                  onClick={() => toggleMute(f)}
                  data-tooltip={t('midiStudio.player.mute')}
                  className={`w-4 h-4 rounded text-[9px] font-bold leading-none flex items-center justify-center transition-colors ${
                    isMuted
                      ? 'bg-red-500 text-white'
                      : 'bg-zinc-200 dark:bg-white/10 text-zinc-500 hover:bg-zinc-300 dark:hover:bg-white/20'
                  }`}
                >
                  M
                </button>
                <button
                  onClick={() => toggleSolo(f)}
                  data-tooltip={t('midiStudio.player.solo')}
                  className={`w-4 h-4 rounded text-[9px] font-bold leading-none flex items-center justify-center transition-colors ${
                    isSolo
                      ? 'bg-amber-500 text-white'
                      : 'bg-zinc-200 dark:bg-white/10 text-zinc-500 hover:bg-zinc-300 dark:hover:bg-white/20'
                  }`}
                >
                  S
                </button>
              </span>
            );
          })}
        </div>
      )}

      {/* piano roll (click to seek) */}
      <div
        ref={scrollRef}
        onScroll={onScroll}
        className="overflow-x-auto rounded-lg border border-zinc-200 dark:border-white/5 bg-zinc-50 dark:bg-black/30"
      >
        <canvas
          ref={canvasRef}
          height={ROLL_H}
          className="block cursor-pointer"
          style={{ height: ROLL_H }}
          onClick={(e) => {
            const rect = (e.target as HTMLCanvasElement).getBoundingClientRect();
            seekTo((e.clientX - rect.left) / PPS);
          }}
        />
      </div>
    </div>
  );
};

