// SectionLengthField.tsx — how long the next section is: bars or seconds.
//
// Bars mode only exists once the project has a real BPM (the studio fixes that
// by passing 0 until one is established), and it converts against the project's
// tempo and time signature. The estimate comes from the sung lyric lines.
//

import React from 'react';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { plural } from '@/utils/format/plural';
import { BAR_PRESETS } from '../model/sectionLength';

export interface SectionLengthFieldProps {
  lengthMode: 'bars' | 'seconds';
  onLengthMode: (mode: 'bars' | 'seconds') => void;
  nextBars: number;
  onNextBars: (bars: number) => void;
  nextLength: number;
  onNextLength: (seconds: number) => void;
  /** The project's tempo; 0 = Auto, which disables bars mode. */
  bpm: number;
  beatsPerBar: number;
  timeSignature: string;
  /** Derived: the chosen bar count in seconds. */
  barsSeconds: number;
  /** Derived: sung lines in the draft lyrics. */
  lyricLineCount: number;
  onEstimateFromLyrics: () => void;
}

export const SectionLengthField: React.FC<SectionLengthFieldProps> = ({
  lengthMode,
  onLengthMode,
  nextBars,
  onNextBars,
  nextLength,
  onNextLength,
  bpm,
  beatsPerBar,
  timeSignature,
  barsSeconds,
  lyricLineCount,
  onEstimateFromLyrics,
}) => (
  <div className="mb-3">
    <div className="flex items-center justify-between mb-1.5">
      <ParamLabel
        label="Length"
        className="text-xs text-zinc-400"
        info="How long this section is. Bars mode (only available once the project has a real BPM) converts a bar count to seconds using the project's BPM and time signature, so the section lines up on the beat. Seconds mode is a plain 5-90s slider. '≈ from lyrics' estimates a bar count from the number of sung lines, about 2 bars per line, as a starting point you then adjust."
      />
      {bpm > 0 && (
        <div className="flex gap-1">
          <button
            onClick={() => onLengthMode('bars')}
            className={`px-2 py-0.5 rounded text-[10px] ${lengthMode === 'bars' ? 'bg-pink-500 text-white' : 'bg-white/5 text-zinc-400 hover:text-white'}`}
          >
            Bars
          </button>
          <button
            onClick={() => onLengthMode('seconds')}
            className={`px-2 py-0.5 rounded text-[10px] ${lengthMode === 'seconds' ? 'bg-pink-500 text-white' : 'bg-white/5 text-zinc-400 hover:text-white'}`}
          >
            Seconds
          </button>
        </div>
      )}
    </div>

    {lengthMode === 'bars' && bpm > 0 ? (
      <div>
        <div className="flex flex-wrap items-center gap-1.5 mb-1.5">
          {BAR_PRESETS.map((b) => (
            <button
              key={b}
              onClick={() => onNextBars(b)}
              className={`px-2.5 py-1 rounded-full text-[11px] ${nextBars === b ? 'bg-pink-500 text-white' : 'bg-white/5 text-zinc-400 hover:text-white'}`}
            >
              {b}
            </button>
          ))}
          <input
            type="number"
            min={1}
            max={64}
            value={nextBars}
            onChange={(e) => onNextBars(Math.max(1, parseInt(e.target.value, 10) || 1))}
            className="w-14 px-2 py-1 rounded bg-black/20 border border-white/10 text-xs text-white focus:outline-none focus:border-pink-500"
          />
          <span className="text-[11px] text-zinc-500">bars</span>
        </div>
        <div className="flex items-center justify-between">
          <span className="text-[11px] text-pink-300">
            ≈ {barsSeconds}s
            <span className="text-zinc-600">
              {' '}
              at {bpm} BPM · {beatsPerBar}/{timeSignature.split('/')[1] || '4'}
            </span>
          </span>
          <button
            onClick={onEstimateFromLyrics}
            disabled={lyricLineCount === 0}
            className="text-[11px] text-pink-400 hover:text-pink-300 disabled:opacity-40"
            data-tooltip="Estimate bars from the number of lyric lines (~2 bars per line) — a starting point you can adjust"
          >
            ≈ from lyrics ({lyricLineCount} {plural(lyricLineCount, 'line')})
          </button>
        </div>
      </div>
    ) : (
      <div className="flex items-center gap-3">
        <input
          type="range"
          min={5}
          max={90}
          step={1}
          value={nextLength}
          onChange={(e) => onNextLength(Number(e.target.value))}
          className="flex-1 accent-pink-500"
        />
        <span className="text-xs text-pink-300 w-10 text-right">{nextLength}s</span>
      </div>
    )}
  </div>
);
