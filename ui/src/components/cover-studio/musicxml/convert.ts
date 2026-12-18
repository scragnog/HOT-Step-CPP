// Convert one MusicXML part into the YuE2 ABC score.

import { byNumber } from '@/utils/sort';
import { MusicXmlImportError } from './types';
import { child, children, value, descendants } from './xml';
import { TICKS_PER_QUARTER, keyAlters, len, pitch, soundingKey, spell, split, transposePitch, type Pitch, type Transpose } from './abc';
import { harmony, inferChord, label, partHarmony, type Chord } from './harmony';
import { playOrder, type Bar } from './navigation';
import { renderScore } from './render';

export function convert(
  part: Element,
  others: Element[],
  warnings: Set<string>,
  staff: number,
  verse: string,
): { abc: string; lyrics: string; chords: 'score' | 'inferred' | null } {
  let divisions = 1,
    keyName = 'C',
    key: Record<string, number> = {},
    keyFifths = 0,
    meter = '4/4',
    tempo = 120;
  let firstKey = 'C',
    firstMeter = '4/4';
  const selectedVoice =
    children(part, 'measure')
      .flatMap((m) => descendants(m, 'note'))
      .find((n) => (Number(value(n, 'staff')) || 1) === staff && !!child(n, 'voice'))
      ?.querySelector('voice')
      ?.textContent?.trim() ?? '1';
  let keySeen = false,
    meterSeen = false,
    tempoSeen = false,
    quantised = false;
  const measures: {
    implicit: boolean;
    events: {
      start: number;
      end: number;
      pitch: Pitch | null;
      tie: boolean;
      key: Record<string, number>;
    }[];
    chords: { at: number; chord: Chord | null }[];
    changes: { at: number; key?: string; meter?: string }[];
    key: Record<string, number>;
    keyName: string;
    keyFifths: number;
    meter: string;
    barTicks: number;
    words: string[];
  }[] = [];
  let transposition: Transpose = { diatonic: 0, chromatic: 0, octave: 0 };
  for (const measure of children(part, 'measure')) {
    let cursor = 0;
    const events: (typeof measures)[number]['events'] = [];
    const chords: (typeof measures)[number]['chords'] = [];
    const changes: (typeof measures)[number]['changes'] = [];
    const words: string[] = [];
    // Onsets and ends snap to the 32nd grid; a tuplet or 64th lands on its nearest tick.
    const tick = (n: number) => {
      const exact = (n * TICKS_PER_QUARTER) / divisions;
      if (Math.abs(exact - Math.round(exact)) > 1e-6) quantised = true;
      return Math.round(exact);
    };
    for (const item of Array.from(measure.children)) {
      if (item.localName === 'attributes') {
        const d = Number(value(item, 'divisions'));
        if (d) divisions = d;
        const trans = child(item, 'transpose');
        if (trans)
          transposition = {
            diatonic: Number(value(trans, 'diatonic')) || 0,
            chromatic: Number(value(trans, 'chromatic')) || 0,
            octave: Number(value(trans, 'octave-change')) || 0,
          };
        const k = child(item, 'key');
        if (k) {
          const fifths = Number(value(k, 'fifths'));
          const mode = value(k, 'mode') || 'major';
          const sounding =
            Number.isInteger(fifths) && Math.abs(fifths) <= 7
              ? soundingKey(fifths, mode, transposition.chromatic)
              : undefined;
          const name = sounding?.name;
          if (!name) warnings.add('Unsupported key signature: written in C with accidentals');
          else {
            if (mode !== 'major' && mode !== 'minor')
              warnings.add(`Key mode ${mode} is written as its major signature`);
            if (!keySeen) firstKey = name;
            else if (name !== keyName) changes.push({ at: tick(cursor), key: name });
            keyName = name;
            key = keyAlters(sounding!.fifths);
            keyFifths = sounding!.fifths;
            keySeen = true;
          }
        }
        const t = child(item, 'time');
        if (t) {
          const next = `${value(t, 'beats')}/${value(t, 'beat-type')}`;
          if (!/^\d+\/\d+$/.test(next)) warnings.add('Unsupported meter');
          else {
            if (!meterSeen) firstMeter = next;
            else if (next !== meter) changes.push({ at: tick(cursor), meter: next });
            meter = next;
            meterSeen = true;
          }
        }
      }
      if (item.localName === 'direction') {
        const sound = child(item, 'sound');
        const q = Number(
          sound?.getAttribute('tempo') ?? descendants(item, 'per-minute')[0]?.textContent?.trim(),
        );
        if (q > 0) {
          if (tempoSeen && q !== tempo)
            warnings.add('Later tempo changes are ignored; the first tempo is kept');
          else if (!tempoSeen) {
            tempo = q;
            tempoSeen = true;
          }
        }
      }
      if (item.localName === 'harmony') {
        const chord = harmony(item, warnings);
        if (chord !== undefined)
          chords.push({
            at: Math.max(0, tick(cursor + (Number(value(item, 'offset')) || 0))),
            chord,
          });
      }
      if (item.localName === 'backup' || item.localName === 'forward') {
        const n = Number(value(item, 'duration'));
        if (!Number.isFinite(n)) throw new MusicXmlImportError('Invalid cursor duration');
        cursor += item.localName === 'backup' ? -n : n;
      }
      if (item.localName !== 'note') continue;
      if (child(item, 'grace')) {
        warnings.add('Grace notes are omitted');
        continue;
      }
      if (child(item, 'chord')) {
        warnings.add('Chords are omitted');
        continue;
      }
      const n = Number(value(item, 'duration'));
      if (!Number.isFinite(n) || n <= 0) throw new MusicXmlImportError('Invalid note duration');
      const start = cursor;
      cursor = start + n;
      if (cursor < 0 || start < 0) throw new MusicXmlImportError('Invalid cursor movement');
      if (value(item, 'staff') && Number(value(item, 'staff')) !== staff) continue;
      if (value(item, 'voice') && value(item, 'voice') !== selectedVoice) continue;
      const lyric = children(item, 'lyric').find((l) => (l.getAttribute('number') ?? '') === verse);
      const word = lyric ? value(lyric, 'text').replace(/\s+/g, ' ').trim() : '';
      if (word) {
        const joined = words.length && /-$/.test(words[words.length - 1]);
        const syllabic = value(lyric!, 'syllabic');
        const piece = word + (syllabic === 'begin' || syllabic === 'middle' ? '-' : '');
        if (joined) words[words.length - 1] = words[words.length - 1].slice(0, -1) + piece;
        else words.push(piece);
      }
      events.push({
        start: tick(start),
        end: tick(start + n),
        pitch: child(item, 'rest') ? null : transposePitch(pitch(item), transposition),
        key: { ...key },
        tie: children(item, 'tie').some((t) => t.getAttribute('type') === 'start'),
      });
    }
    const [beats, beatType] = meter.split('/').map(Number);
    const barTicks = (32 * beats) / beatType;
    if (!Number.isInteger(barTicks))
      throw new MusicXmlImportError(`Meter ${meter} cannot be written in 32nd notes`);
    measures.push({
      implicit: measure.getAttribute('implicit') === 'yes',
      events,
      chords,
      changes,
      key: { ...key },
      keyName,
      keyFifths,
      meter,
      barTicks,
      words,
    });
  }
  if (quantised)
    warnings.add('Tuplets and notes shorter than a 32nd are rounded to the 32nd-note grid');

  const order = playOrder(children(part, 'measure'), warnings);
  const played = order.map((i) => ({
    ...measures[i],
    events: measures[i].events.map((e) => ({ ...e })),
    chords: [...measures[i].chords],
  }));
  // Chords: the score's own <harmony>, else inferred from the other staves and parts.
  // A measure whose melody part has no chord symbols takes all of its chords
  // from the first other part, in score order, that has some there; parts never mix.
  const sounding = [
    partHarmony(part, selectedVoice, staff, warnings),
    ...others.map((o) => partHarmony(o, null, 0, warnings)),
  ];
  played.forEach((m, playedIndex) => {
    const i = order[playedIndex];
    if (!m.chords.length)
      m.chords.push(...(sounding.slice(1).find((p) => p[i]?.chords.length)?.[i].chords ?? []));
  });
  let chordSource: 'score' | 'inferred' | null = played.some((m) => m.chords.length)
    ? 'score'
    : null;
  if (!chordSource) {
    if (sounding.some((p) => p.some((m) => m.notes.some((n) => n.weight === 1)))) {
      played.forEach((m, playedIndex) => {
        const notes = sounding.flatMap((p) => p[order[playedIndex]]?.notes ?? []);
        // A pickup bar is read whole; any other bar by halves when the meter has an even beat count.
        const whole = m.implicit
          ? Math.max(0, ...m.events.map((e) => e.end), ...notes.map((n) => n.end))
          : m.barTicks;
        const [beats] = m.meter.split('/').map(Number);
        const half = !m.implicit && beats % 2 === 0 ? whole / 2 : whole;
        const first = inferChord(notes, 0, half);
        const second = half < whole ? inferChord(notes, half, whole) : null;
        if (first ?? second) m.chords.push({ at: 0, chord: (first ?? second)! });
        if (first && second && label(second, m.keyFifths) !== label(first, m.keyFifths))
          m.chords.push({ at: half, chord: second });
      });
      if (played.some((m) => m.chords.length)) {
        chordSource = 'inferred';
        warnings.add(
          'Chords are inferred from the accompaniment (the score has no chord symbols): check them before approving',
        );
      }
    }
  }

  // A tie holds only into the melody's next note at the same pitch; a tie into a
  // skipped chord tone, another voice or a rest would be invalid in the native score.
  let offset = 0;
  const timeline = played.flatMap((m) => {
    const at = offset;
    offset += m.implicit ? m.events.reduce((t, e) => Math.max(t, e.end), 0) : m.barTicks;
    return [...m.events]
      .sort(byNumber((x) => x.start))
      .map((e) => ({ e, start: at + e.start, end: at + e.end }));
  });
  timeline.forEach((x, i) => {
    const next = timeline[i + 1];
    const p = x.e.pitch,
      q = next?.e.pitch;
    if (
      x.e.tie &&
      !(
        p &&
        q &&
        next.start === x.end &&
        p.step === q.step &&
        p.octave === q.octave &&
        p.alter === q.alter
      )
    )
      x.e.tie = false;
  });

  let active: string | null = null;
  const playedWords: string[] = [];
  const bars: Bar[] = played.map(
    ({
      implicit,
      events,
      chords,
      changes: scoreChanges,
      keyFifths: measureFifths,
      barTicks,
      words,
    }) => {
      for (const word of words) {
        const joined = playedWords.length && /-$/.test(playedWords[playedWords.length - 1]);
        if (joined)
          playedWords[playedWords.length - 1] =
            playedWords[playedWords.length - 1].slice(0, -1) + word;
        else playedWords.push(word);
      }
      events.sort(byNumber((x) => x.start));
      const letter = new Map<string, number>(),
        exact = new Map<string, number>();
      const used = events.reduce((t, e) => Math.max(t, e.end), 0);
      // A pickup bar is padded before its notes, any other short bar after them.
      const lead = implicit && used < barTicks ? barTicks - used : 0;
      const notes: { start: number; end: number; name: string; tie: boolean }[] = [];
      let end = 0;
      let changeIndex = 0;
      for (const event of events) {
        while (changeIndex < scoreChanges.length && scoreChanges[changeIndex].at <= event.start) {
          if (scoreChanges[changeIndex].key) {
            letter.clear();
            exact.clear();
          }
          changeIndex++;
        }
        if (event.end <= event.start) continue;
        if (event.start < end) {
          warnings.add('Overlapping notes are omitted');
          continue;
        }
        if (event.pitch)
          notes.push({
            start: lead + event.start,
            end: lead + event.end,
            name: spell(event.pitch, event.key, letter, exact),
            tie: event.tie,
          });
        end = event.end;
      }
      if (lead + end > barTicks) warnings.add('Some bars are longer than the meter');
      // Only notes stretch a bar past the meter; trailing rests are cut to it.
      const barEnd = Math.max(barTicks, ...notes.map((n) => n.end));
      // Chord changes in written ticks. As SheetSage writes it, the chord still
      // sounding at a bar line is repeated there, and a note a change falls inside
      // is split and tied.
      const chordChanges = new Map<number, string | null>();
      if (active) chordChanges.set(0, active);
      for (const c of [...chords].sort(byNumber((x) => x.at)))
        chordChanges.set(
          Math.min(lead + c.at, barEnd - 1),
          c.chord && label(c.chord, measureFifths),
        );
      const points = [
        ...new Set([
          0,
          barEnd,
          ...chordChanges.keys(),
          ...scoreChanges.map((c) => lead + c.at),
          ...notes.flatMap((n) => [n.start, n.end]),
        ]),
      ].sort((a, b) => a - b);
      const tokens: string[] = [];
      // Adjacent rests merge into one before they are split into written lengths.
      let pending = 0;
      const flush = () => {
        for (const p of split(pending)) tokens.push('z' + len(p));
        pending = 0;
      };
      for (let i = 0; i + 1 < points.length; i++) {
        const a = points[i],
          b = points[i + 1];
        for (const change of scoreChanges.filter((c) => lead + c.at === a)) {
          flush();
          if (change.key) tokens.push(`[K:${change.key}]`);
          if (change.meter) tokens.push(`[M:${change.meter}]`);
        }
        if (chordChanges.has(a)) {
          flush();
          active = chordChanges.get(a)!;
          if (active) tokens.push(`"${active}"`);
        }
        const note = notes.find((n) => n.start <= a && a < n.end);
        if (!note) {
          pending += b - a;
          continue;
        }
        flush();
        const parts = split(b - a);
        parts.forEach((p, k) =>
          tokens.push(
            note.name.replace(/^[_^=]+/, a === note.start && k === 0 ? '$&' : '') +
              len(p) +
              (k < parts.length - 1 || b < note.end || note.tie ? '-' : ''),
          ),
        );
      }
      flush();
      return {
        body: tokens.join(''),
        rest: !notes.length && !tokens.some((t) => t.startsWith('"')),
      };
    },
  );

  return renderScore({ played, sounding, order, bars, playedWords, chordSource, firstMeter, firstKey, tempo });
}
