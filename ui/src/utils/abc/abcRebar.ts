// Regrouping a run of bars into bars of one meter: 3/4 + 4/4 + 1/4 becomes
// two 4/4 bars. Every voice is cut at the same new bar lines. A note that
// crosses one is split and tied, a rest is split, a whole-bar `Z` is written
// out at its real length. Chord symbols keep their positions. A note whose
// accidental came from a bar line that moved, or that its new bar would read
// another way, gets its accidental written in, so abcjs (per letter and
// octave) and YuE2 (per letter) read the same pitch. Everything outside the
// run is left as written: the bar after it gets its meter back.
//
// Nothing is applied here. The result is checked with abcjs (each note's
// pitch, start and length, chord positions, rests, total length) and anything
// this cannot do exactly is refused with a reason, the score untouched.

import type { Group, Item, Part } from './abcSectionMove';
import {
  barLine,
  cut,
  label,
  meterOf,
  scan,
  sliceBars,
  sourceEvents,
  unitCount,
  wholes,
  type Row,
} from './abcRebarSyntax';
import { rounded, scoreTimeline } from './abcRebarTimeline';

export { scoreTimeline };

export type RegroupResult = { abc: string; bars: [number, number] } | { error: string };

/** Each score bar's meter, Vocal numbering (a `Z4` is four bars), or why the score cannot be read. */
export function barMeters(abc: string): string[] | { error: string } {
  const s = scan(abc);
  return typeof s === 'string' ? { error: s } : (s.rows.get(s.lead) ?? []).map((row) => row.meter);
}

/** Bars `range` (first and last, Vocal numbering, inclusive) rewritten as
 *  bars of `targetMeter` in every voice, with the new bar numbers of the run,
 *  or why not. Section boundaries inside the run must fall on a new bar line;
 *  a key or tempo change inside it, voices that do not line up, or notation
 *  this cannot read are refused. */
export function previewRegroup(
  abc: string,
  range: [number, number],
  targetMeter: string,
): RegroupResult {
  const s = scan(abc);
  if (typeof s === 'string') return { error: s };
  const target = meterOf(targetMeter);
  if (!target) return { error: `"${targetMeter}" is not a meter such as 4/4.` };
  const [first, last] = range;
  const total = s.groups.reduce((sum, g) => sum + g.bars, 0);
  if (
    !Number.isInteger(first) ||
    !Number.isInteger(last) ||
    first < 1 ||
    last < first ||
    last > total
  )
    return { error: `Choose bars between 1 and ${total}.` };
  const span = s.groups.filter((g) => g.bars && g.firstBar <= last && g.firstBar + g.bars > first);
  const gFirst = span[0],
    gLast = span.at(-1)!;
  if (!gFirst) return { error: `Bars ${first}–${last} are not in the score.` };
  const voices = gFirst.parts.map((p) => p.voice);
  const where = first === last ? `bar ${first}` : `bars ${first}–${last}`;
  if (
    span.some(
      (g) =>
        g.parts.length !== voices.length ||
        g.parts.some((p, i) => p.voice !== voices[i] || unitCount(p) !== g.bars),
    )
  )
    return {
      error: `The voices do not line up in ${where}, so they cannot be regrouped together.`,
    };

  // What sits between the run's groups: section markers, V: and M: lines only.
  const index = (g: Group) =>
    s.items.findIndex((item) => item.kind === 'group' && item.group === g);
  const iFirst = index(gFirst),
    iLast = index(gLast);
  const markers: Array<{ text: string; bar: number }> = [];
  for (let i = iFirst + 1; i <= iLast; i++) {
    const item = s.items[i];
    if (!item) continue;
    if (item.kind === 'marker') {
      const next = s.items.slice(i + 1).find((it) => it.kind === 'group') as Extract<
        Item,
        { kind: 'group' }
      >;
      markers.push({ text: item.text, bar: next.group.firstBar });
    }
    for (const line of item.kind === 'line'
      ? [item.text]
      : item.kind === 'group'
        ? item.group.parts.flatMap((p) => p.pre)
        : []) {
      const text = line.trim();
      if (/^K:/.test(text))
        return {
          error: `The key changes inside ${where}; regroup the bars on each side of the change instead.`,
        };
      if (/^Q:/.test(text))
        return {
          error: `The tempo changes inside ${where}; regroup the bars on each side of the change instead.`,
        };
      if (text && !/^[VM]:/.test(text))
        return { error: `"${text}" inside ${where} is not supported here.` };
    }
  }

  const runs = voices.map((v) => {
    const all = s.rows.get(v)!;
    const rows = all.filter((r) => span.includes(r.group) && r.bar >= first && r.bar <= last);
    return { voice: v, all, rows, at: all.indexOf(rows[0]!) };
  });
  const leadRun = runs[0]!;
  for (const run of runs) {
    for (const [k, row] of run.rows.entries()) {
      if (row.meter !== leadRun.rows[k]?.meter)
        return {
          error: `The voices disagree on the meter of bar ${row.bar}, so they cannot be regrouped together.`,
        };
      if (/\[K:/.test(row.text))
        return {
          error: `The key changes inside ${where}; regroup the bars on each side of the change instead.`,
        };
      if (/\[Q:/.test(row.text))
        return {
          error: `The tempo changes inside ${where}; regroup the bars on each side of the change instead.`,
        };
    }
  }
  const lead = leadRun.rows;
  if (lead.every((r) => r.meter === target))
    return {
      error: `${where.slice(0, 1).toUpperCase()}${where.slice(1)} ${first === last ? 'is' : 'are'} already ${target}.`,
    };

  const size = wholes(target) / s.unit;
  const units = (rows: Row[]) => rows.reduce((sum, r) => sum + wholes(r.meter) / s.unit, 0);
  const count = units(lead) / size;
  if (Math.abs(count - Math.round(count)) > 1e-9) {
    const beats = Math.round(units(lead) * s.unit * Number(target.split('/')[1]) * 1e6) / 1e6;
    return {
      error: `${where.slice(0, 1).toUpperCase()}${where.slice(1)} hold ${beats} beats, which is not a whole number of ${target} bars.`,
    };
  }
  const cuts = [0];
  for (const marker of markers) {
    const at = units(lead.filter((r) => r.bar < marker.bar)) / size;
    if (Math.abs(at - Math.round(at)) > 1e-9)
      return {
        error: `"${label(marker.text)}" would start inside a new ${target} bar (it starts at bar ${marker.bar}). Move or merge that section boundary first.`,
      };
    cuts.push(Math.round(at));
  }
  cuts.push(Math.round(count));

  const newBars: string[][] = [];
  for (const run of runs) {
    // A note tied into the run: walk back to where its tie chain starts.
    let from = run.at;
    while (from > 0 && /-\s*$/.test(run.all[from - 1]?.text ?? '')) from--;
    const chain = sourceEvents(run.all.slice(from, run.at), s.unit, run.voice, null, false);
    if (typeof chain === 'string')
      return { error: `The note tied into bar ${first} uses notation this cannot read.` };
    const lastNote = chain.filter((ev) => ev.kind !== 'mark').at(-1);
    const tieIn =
      lastNote?.kind === 'note' && lastNote.tie
        ? { index: lastNote.index, alt: lastNote.alt }
        : null;
    const evs = sourceEvents(run.rows, s.unit, run.voice, tieIn);
    if (typeof evs === 'string') return { error: evs };
    newBars.push(cut(evs, size, run.rows[0]?.sig ?? []));
    if (newBars.at(-1)!.length !== Math.round(count))
      return {
        error: `${where.slice(0, 1).toUpperCase()}${where.slice(1)} could not be regrouped exactly.`,
      };
  }

  // The run's groups are rewritten; the bars around it stay as written.
  const meterOfPart = (p: Part) => s.partMeters.get(p)!;
  const lead0 = first - gFirst.firstBar,
    tail = gLast.firstBar + gLast.bars - 1 - last;
  const span0: string[] = [];
  if (lead0)
    for (const p of gFirst.parts) span0.push(...p.pre, barLine(sliceBars(p.bars, 0, lead0)));
  for (let k = 0; k + 1 < cuts.length; k++) {
    const marker = markers[k - 1];
    if (marker) span0.push(marker.text);
    gFirst.parts.forEach((p, v) => {
      if (!k && !lead0) span0.push(...p.pre.filter((line) => !/^M:/.test(line.trim())));
      else if (p.header) span0.push(p.header);
      const before = k ? target : lead0 ? meterOfPart(p).meter : meterOfPart(p).before;
      if (before !== target) span0.push(`M:${target}`);
      span0.push(barLine((newBars[v] ?? []).slice(cuts[k], cuts[k + 1])));
    });
  }
  const pre = new Map<Part, string[]>();
  if (tail) {
    for (const p of gLast.parts) {
      if (p.header) span0.push(p.header);
      if (meterOfPart(p).meter !== target) span0.push(`M:${meterOfPart(p).meter}`);
      span0.push(barLine(sliceBars(p.bars, unitCount(p) - tail, unitCount(p))));
    }
  } else {
    // Each voice's next part gets its meter back.
    const after = s.items
      .slice(iLast + 1)
      .flatMap((it) => (it.kind === 'group' ? it.group.parts : []));
    for (const p of voices
      .map((v) => after.find((part) => part.voice === v))
      .filter((p) => p !== undefined)) {
      if (p.pre.some((line) => /^M:/.test(line.trim())) || meterOfPart(p).meter === target)
        continue;
      const v = p.pre.map((line) => /^V:/.test(line.trim())).lastIndexOf(true);
      pre.set(p, [...p.pre.slice(0, v + 1), `M:${meterOfPart(p).meter}`, ...p.pre.slice(v + 1)]);
    }
  }
  const emit = (item: Item) =>
    item.kind === 'group'
      ? item.group.parts.flatMap((p) => [...(pre.get(p) ?? p.pre), p.line])
      : [item.text];
  const out = [
    ...s.items.slice(0, iFirst).flatMap(emit),
    ...span0,
    ...s.items.slice(iLast + 1).flatMap(emit),
  ].join('\n');
  const result = abc.includes('\r\n') ? out.replace(/\n/g, '\r\n') : out;

  let same: boolean;
  try {
    same = rounded(scoreTimeline(abc)) === rounded(scoreTimeline(result));
  } catch {
    same = false;
  }
  if (!same)
    return {
      error: 'Regrouping these bars would change the music, so the score was left as it was.',
    };
  return { abc: result, bars: [first, first + Math.round(count) - 1] };
}
