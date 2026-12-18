// Render played measures and inferred accompaniment bars into the ABC score.

import { len, spell, split, type Pitch } from './abc';
import type { Sounding } from './harmony';
import type { Bar } from './navigation';

interface RenderArgs {
  played: {
    implicit: boolean;
    changes: { at: number; key?: string; meter?: string }[];
    barTicks: number;
    key: Record<string, number>;
  }[];
  sounding: { notes: Sounding[] }[][];
  order: number[];
  bars: Bar[];
  playedWords: string[];
  chordSource: 'score' | 'inferred' | null;
  firstMeter: string;
  firstKey: string;
  tempo: number;
}

export function renderScore({
  played,
  sounding,
  order,
  bars,
  playedWords,
  chordSource,
  firstMeter,
  firstKey,
  tempo,
}: RenderArgs): { abc: string; lyrics: string; chords: 'score' | 'inferred' | null } {
  // Up to four bars per group, Vocal then Ins; whole-bar rests are Z, runs of them Z2-Z4.
  const line = (group: Bar[]) => {
    const out: string[] = [];
    for (const bar of group) {
      const last = out[out.length - 1];
      if (!bar.rest) out.push(bar.body);
      else if (last?.startsWith('Z')) out[out.length - 1] = `Z${Number(last.slice(1) || 1) + 1}`;
      else out.push('Z');
    }
    return out.join('|') + '|';
  };
  const insBars: Bar[] = played.map((m, playedIndex) => {
    const notes = sounding
      .flatMap((p) => p[order[playedIndex]]?.notes ?? [])
      .filter((n) => n.weight === 1);
    if (!notes.length && !m.changes.length) return { body: '', rest: true };
    const limit = m.barTicks;
    const points = [
      ...new Set([
        0,
        limit,
        ...m.changes.map((c) => c.at),
        ...notes.flatMap((n) => [
          Math.max(0, Math.min(limit, Math.round(n.start))),
          Math.max(0, Math.min(limit, Math.round(n.end))),
        ]),
      ]),
    ].sort((a, b) => a - b);
    const letter = new Map<string, number>(),
      exact = new Map<string, number>();
    const names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];
    const tokens: string[] = [];
    for (let i = 0; i + 1 < points.length; i++) {
      const a = points[i],
        b = points[i + 1];
      if (b <= a) continue;
      for (const change of m.changes.filter((c) => c.at === a)) {
        if (change.key) tokens.push(`[K:${change.key}]`);
        if (change.meter) tokens.push(`[M:${change.meter}]`);
      }
      const note = notes.filter((n) => n.start < b && n.end > a).sort((x, y) => y.midi - x.midi)[0];
      if (!note) {
        for (const length of split(b - a)) tokens.push('z' + len(length));
        continue;
      }
      const name = names[((note.midi % 12) + 12) % 12];
      const p: Pitch = {
        step: name[0],
        alter: name.length > 1 ? 1 : 0,
        octave: Math.floor(note.midi / 12) - 1,
      };
      const spelled = spell(p, m.key, letter, exact);
      const parts = split(b - a);
      parts.forEach((length, j) =>
        tokens.push(
          spelled.replace(/^[_^=]+/, j === 0 ? '$&' : '') +
            len(length) +
            (j < parts.length - 1 ? '-' : ''),
        ),
      );
    }
    return { body: tokens.join(''), rest: false };
  });
  const lines = [
    'X:1',
    'T:',
    `M:${firstMeter}`,
    'L:1/32',
    `Q:1/4=${Math.round(tempo)}`,
    'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"',
    'V: Ins clef=treble name="Ins Melody" snm="Inst."',
    `K:${firstKey}`,
    '% verse',
  ];
  for (let i = 0; i < bars.length; i += 4) {
    const group = bars.slice(i, i + 4);
    lines.push('V: Vocal', line(group), 'V: Ins', line(insBars.slice(i, i + 4)));
  }
  return {
    abc: lines.join('\n') + '\n',
    lyrics: playedWords.length ? `[Verse]\n${playedWords.join(' ')}\n` : '',
    chords: chordSource,
  };
}
