// Timeline and rest explicit expansion for regroup verification.

import abcjs from 'abcjs';
import { lenText, meterOf, parseLen, wholes } from './abcRebarSyntax';

/** The score with every `Z` bar written out as plain rests, timed by its own
 *  meter: abcjs times a `Z` by the header meter. */
function explicitRests(abc: string): string {
  let meter = '',
    length = '',
    voice = '',
    body = false;
  const meters = new Map<string, string>();
  return abc
    .split(/(\r?\n)/)
    .map((line) => {
      if (/^M:/.test(line)) {
        if (body) meters.set(voice, meterOf(line.slice(2)) ?? '');
        else meter = meterOf(line.slice(2)) ?? '';
        return line;
      }
      if (/^L:/.test(line)) {
        length = line.slice(2).trim();
        return line;
      }
      if (/^K:/.test(line)) {
        body = true;
        return line;
      }
      if (/^V:/.test(line)) {
        voice = line.slice(2).trim().split(/\s+/)[0] ?? '';
        return line;
      }
      if (!body || !meter || !line.includes('Z') || /^([A-Za-z]:|%)/.test(line)) return line;
      const unit = length
        ? (parseLen(length.replace(/^1(?=\/)/, '')) ?? 1 / 8)
        : wholes(meter) < 0.75
          ? 1 / 16
          : 1 / 8;
      const units = lenText(wholes(meters.get(voice) || meter) / unit);
      return line.replace(
        /(^|\|)((?:"[^"]*")*)Z(\d*)(?=\|)/g,
        (_, bar: string, chords: string, count: string) =>
          bar +
          Array.from({ length: Number(count || 1) }, (_, i) => `${i ? '' : chords}z${units}`).join(
            '|',
          ),
      );
    })
    .join('');
}

interface AbcElement {
  el_type: string;
  duration?: number;
  rest?: unknown;
  chord?: Array<{ name: string }>;
}
interface AbcTune {
  lines: Array<{ staff?: Array<{ voices: AbcElement[][] }> }>;
  setUpAudio(): {
    totalDuration: number;
    tracks: Array<
      Array<{ cmd: string; pitch: number; start: number; duration: number; startChar?: number }>
    >;
  };
}

/** What the score sounds like, as abcjs reads it: each track's notes
 *  [pitch, start, length], each staff's chord symbols [name, start] and
 *  rests [start, end] (adjacent rests joined), and the total length. */
export function scoreTimeline(abc: string) {
  const tune = abcjs.parseOnly(explicitRests(abc))[0] as unknown as AbcTune;
  const audio = tune.setUpAudio();
  const staves = new Map<
    string,
    { at: number; chords: Array<[string, number]>; rests: Array<[number, number]> }
  >();
  for (const line of tune.lines)
    line.staff?.forEach((staff, s) =>
      staff.voices.forEach((elements, v) => {
        const key = `${s}.${v}`;
        const staffLine = staves.get(key) ?? { at: 0, chords: [], rests: [] };
        staves.set(key, staffLine);
        for (const el of elements) {
          if (el.el_type !== 'note') continue;
          const d = el.duration ?? 0;
          for (const chord of el.chord ?? []) staffLine.chords.push([chord.name, staffLine.at]);
          const last = staffLine.rests.at(-1);
          if (el.rest && last && Math.abs(last[1] - staffLine.at) < 1e-9) last[1] += d;
          else if (el.rest) staffLine.rests.push([staffLine.at, staffLine.at + d]);
          staffLine.at += d;
        }
      }),
    );
  return {
    total: audio.totalDuration,
    notes: audio.tracks.map((track) =>
      track
        .filter((e) => e.cmd === 'note' && e.startChar !== undefined)
        .map((e) => [e.pitch, e.start, e.duration]),
    ),
    staves: [...staves.values()].map(({ chords, rests }) => ({ chords, rests })),
  };
}

export const rounded = (value: unknown) =>
  JSON.stringify(value, (_, x) => (typeof x === 'number' ? Math.round(x * 1e9) / 1e9 : x));
