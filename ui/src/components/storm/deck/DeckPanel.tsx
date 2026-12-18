// DeckPanel.tsx — one DJ deck: its own stream, the slot timeline it drains,
// and the four sliders that steer the slot after the one playing.
//
// Split out of `StormPage`, which rendered this panel twice (A and B) and drew
// the same slot boxes again in its own timeline. The page keeps the pair, the
// crossfade between them and the deck registration; everything inside one deck
// lives here.

import React, { useEffect, useState } from 'react';
import { Play, Square } from 'lucide-react';
import { useShallow } from 'zustand/react/shallow';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { useGlobalParamsStore } from '@/stores/globalParamsStore';
import { usePersistedState } from '@/hooks/usePersistedState';
import { useStreamAudio } from '@/hooks/useStreamAudio';
import { useLatest } from '@/hooks/useLatest';
import { formatPercent } from '@/utils/format/format';
import { KEY_TO_CAMELOT, camelotColor, keyCompat } from '../model/camelot';
import {
  BOX_CLR,
  BOX_CLS,
  BOX_LBL,
  NEXT_PARAMS,
  boxState,
  fmtT,
  type NKey,
} from '../model/deckState';

interface DeckProps {
  id: 'deck-a' | 'deck-b';
  label: string;
  otherCamelot: string;
  crossfadeGain: number;
  onRegister?: (sa: ReturnType<typeof useStreamAudio>) => void;
}

export const DeckPanel: React.FC<DeckProps> = ({
  id,
  label,
  otherCamelot,
  crossfadeGain,
  onRegister,
}) => {
  const gp = useGlobalParamsStore(
    useShallow((s) => ({
      getGlobalParams: s.getGlobalParams,
      guidanceMode: s.guidanceMode,
      guidanceScale: s.guidanceScale,
      inferMethod: s.inferMethod,
      inferenceSteps: s.inferenceSteps,
      pluginParams: s.pluginParams,
      scheduler: s.scheduler,
    })),
  );
  const sa = useStreamAudio(id);
  // The parent's register callback and the stream object are read at effect
  // time; their identity changing per render must not re-register.
  const registerRef = useLatest({ onRegister, sa });
  useEffect(() => {
    registerRef.current.onRegister?.(registerRef.current.sa);
  }, [registerRef, sa.isPlaying, sa.detectedKey]); // re-register on play state / key detection
  const [caption, setCaption] = usePersistedState(`hs-storm-${id}-caption`, '');
  const [lyrics, setLyrics] = usePersistedState(`hs-storm-${id}-lyrics`, '');
  const [bpm] = usePersistedState(`hs-storm-${id}-bpm`, 120);
  const [sliderVals, setSliderVals] = useState<Record<NKey, number>>({
    guidance_scale: gp.guidanceScale ?? 7,
    inference_steps: gp.inferenceSteps ?? 8,
    duration: 120,
    bpm: 120,
  });
  const [nextStyle, setNextStyle] = useState('');
  const [sendFlash, setSendFlash] = useState(false);

  // Apply crossfade gain whenever it changes
  useEffect(() => {
    registerRef.current.sa.setCrossfadeGain(crossfadeGain);
  }, [crossfadeGain, registerRef]);

  const camelot = KEY_TO_CAMELOT[sa.detectedKey || ''] || '';
  const compat = keyCompat(camelot, otherCamelot);
  const compatEl =
    camelot && otherCamelot ? (
      <span
        className={`text-[9px] font-medium ${compat === 'compat' ? 'text-green-700 dark:text-green-400' : compat === 'adjacent' ? 'text-yellow-700 dark:text-yellow-400' : 'text-red-700 dark:text-red-400'}`}
      >
        {compat === 'compat' ? '✓' : compat === 'adjacent' ? '~' : '✗'}
      </span>
    ) : null;

  const startDeck = () => {
    sa.start({
      ...gp.getGlobalParams(),
      caption,
      lyrics: lyrics || '[Instrumental]',
      bpm,
      taskType: 'text2music',
    });
  };

  const handleSend = () => {
    if (nextStyle.trim()) sa.sendControl('prompt', nextStyle);
    setSendFlash(true);
    setTimeout(() => setSendFlash(false), 1200);
  };

  const received = sa.currentSlot || 0;
  const playing = sa.playingSlot || 0;
  const slotCount = Math.max(received + 3, 6);
  const allSlots = Array.from({ length: slotCount }, (_, i) => i);

  return (
    <div
      className={`flex flex-col flex-1 min-w-0 shrink-0 lg:shrink rounded-xl border p-3 gap-2.5 lg:overflow-y-auto hide-scrollbar ${sa.isPlaying ? 'border-pink-500/50 bg-zinc-50 dark:bg-zinc-900/60' : 'border-zinc-200 dark:border-zinc-700 bg-white dark:bg-zinc-900/30'}`}
    >
      {/* Deck header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <span className="text-xs font-bold text-zinc-700 dark:text-zinc-300">{label}</span>
          {camelot && (
            <span className="flex items-center gap-1">
              <span
                className="text-[10px] font-bold px-1.5 py-0.5 rounded"
                style={{
                  background: camelotColor(camelot) + '30',
                  color: camelotColor(camelot),
                  border: `1px solid ${camelotColor(camelot)}60`,
                }}
              >
                {camelot}
              </span>
              {compatEl}
            </span>
          )}
          {sa.detectedBpm > 0 && (
            <span className="text-[9px] text-orange-600 dark:text-orange-400 tabular-nums">♩{sa.detectedBpm}</span>
          )}
        </div>
        {/* Start / Stop */}
        <button
          onClick={sa.isPlaying ? sa.stop : startDeck}
          className={`flex items-center gap-1 text-[10px] px-2.5 py-1 rounded-lg font-medium transition-all ${
            sa.isPlaying
              ? 'bg-red-600 hover:bg-red-500 text-white'
              : 'bg-pink-600 hover:bg-pink-500 text-white'
          }`}
        >
          {sa.isPlaying ? (
            <>
              <Square size={10} /> Stop
            </>
          ) : (
            <>
              <Play size={10} /> Start
            </>
          )}
        </button>
      </div>

      {/* Caption */}
      <textarea
        value={caption}
        onChange={(e) => setCaption(e.target.value)}
        rows={2}
        placeholder="Style description…"
        className="w-full px-2 py-1.5 rounded-lg bg-zinc-50 dark:bg-zinc-800 border border-zinc-300 dark:border-zinc-700 text-xs text-zinc-900 dark:text-zinc-200 placeholder:text-zinc-400 dark:placeholder:text-zinc-600 outline-none resize-none focus:border-pink-500/40 transition-colors"
      />

      {/* Lyrics (collapsed by default) */}
      <textarea
        value={lyrics}
        onChange={(e) => setLyrics(e.target.value)}
        rows={2}
        placeholder="Lyrics (leave blank for instrumental)…"
        className="w-full px-2 py-1.5 rounded-lg bg-zinc-50 dark:bg-zinc-800 border border-zinc-300 dark:border-zinc-700 text-xs text-zinc-900 dark:text-zinc-200 placeholder:text-zinc-400 dark:placeholder:text-zinc-600 outline-none resize-none focus:border-violet-500/40 transition-colors"
      />

      {/* Slot timeline — always visible */}
      <div className="flex gap-0.5">
        {allSlots.map((slot) => {
          const s = boxState(slot, playing, received);
          return (
            <div
              key={slot}
              className={`flex-1 rounded px-0.5 py-1 border text-center ${BOX_CLS[s]}`}
            >
              <div className="text-[8px] text-zinc-500 dark:text-zinc-400 tabular-nums">{slot}</div>
              <div className={`text-[7px] leading-tight ${BOX_CLR[s]}`}>{BOX_LBL[s]}</div>
              {s === 'rendering' && (
                <div className="flex justify-center mt-0.5">
                  <span className="w-1 h-1 rounded-full bg-amber-500 animate-pulse" />
                </div>
              )}
            </div>
          );
        })}
      </div>

      {/* Mini player */}
      {sa.isPlaying && (
        <div className="space-y-1.5">
          {/* Progress */}
          <div className="w-full h-0.5 rounded-full bg-zinc-200 dark:bg-zinc-800 overflow-hidden">
            <div
              className="h-full rounded-full bg-gradient-to-r from-pink-600 to-violet-500"
              style={{
                width: `${sa.bufferedTime ? Math.min(100, (sa.currentTime / sa.bufferedTime) * 100) : 0}%`,
              }}
            />
          </div>
          <div className="flex items-center justify-between text-[9px] text-zinc-500">
            <span>
              Slot {playing}/{received}
            </span>
            <span className="tabular-nums">
              {fmtT(sa.currentTime)} / {fmtT(sa.bufferedTime)}
            </span>
          </div>
          {/* Volume */}
          <div className="flex items-center gap-2">
            <ParamLabel
              label="Vol"
              className="text-[9px] text-zinc-500 dark:text-zinc-400"
              rootClassName="w-6"
              info="Playback volume for this deck's monitor output. Does not change the render."
            />
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={sa.volume}
              onChange={(e) => sa.setVolume(Number(e.target.value))}
              className="flex-1 accent-pink-500 h-1"
            />
            <span className="text-[9px] text-zinc-600 dark:text-zinc-400 w-8 text-right tabular-nums">
              {formatPercent(sa.volume)}
            </span>
          </div>
        </div>
      )}

      {/* Next-slot params (when playing) */}
      {sa.isPlaying && (
        <div className="space-y-1.5">
          {NEXT_PARAMS.map((p) => (
            <div key={p.key} className="flex items-center gap-2">
              <ParamLabel
                label={p.label}
                info={p.info}
                className={`text-[9px] ${p.color}`}
                rootClassName="w-14"
              />
              <input
                type="range"
                min={p.min}
                max={p.max}
                step={p.step}
                value={sliderVals[p.key]}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  setSliderVals((prev) => ({ ...prev, [p.key]: v }));
                  sa.sendControl(p.key, v);
                }}
                className="flex-1 accent-pink-500 h-0.5"
              />
              <span className={`text-[9px] w-10 text-right tabular-nums ${p.color}`}>
                {p.fmt(sliderVals[p.key])}
              </span>
            </div>
          ))}
          {/* Next style */}
          <div className="flex gap-1">
            <input
              type="text"
              value={nextStyle}
              onChange={(e) => setNextStyle(e.target.value)}
              placeholder="Next style…"
              className="flex-1 px-2 py-0.5 rounded bg-zinc-50 dark:bg-zinc-800 border border-zinc-300 dark:border-zinc-700 text-[9px] text-zinc-800 dark:text-zinc-300 placeholder:text-zinc-400 dark:placeholder:text-zinc-600 outline-none focus:border-pink-500/40"
            />
            <button
              onClick={handleSend}
              className={`text-[9px] px-2 rounded font-medium transition-all ${sendFlash ? 'bg-green-600 text-white' : 'bg-pink-600 hover:bg-pink-500 text-white'}`}
            >
              {sendFlash ? '✓' : 'Send'}
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
