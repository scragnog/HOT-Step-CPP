// Regrouping syntax: meter/key/length helpers, bar reading, scanning and cutting.

import { isVocal, parseScore, type Bar, type Group, type Part } from './abcSectionMove';

export interface Row {
  bar: number;
  group: Group;
  text: string;
  z: string | null;
  meter: string;
  sig: number[];
}
export interface PartMeters {
  before: string;
  meter: string;
}
interface Note {
  kind: 'note';
  acc: string;
  name: string;
  len: number;
  lenText?: string;
  tie: boolean;
  index: number;
  step: number;
  alt: number;
  cont: boolean;
}
interface Rest {
  kind: 'rest';
  char: string;
  len: number;
  lenText?: string;
}
interface Mark {
  kind: 'mark';
  text: string;
  space: boolean;
}
export type Ev = Note | Rest | Mark;

const STEPS = 'CDEFGAB';
const MARK: Record<string, number> = { '=': 0, '^': 1, '^^': 2, _: -1, __: -2 };
// The lengths the transcriber writes; a longer new piece is tied from these.
const LENGTHS = [48, 32, 24, 16, 12, 8, 6, 4, 3, 2, 1];
const TOKEN = /(\s+)|("[^"]*")|(\^\^|\^|__|_|=)?([A-Ga-g][,']*)([\d/]*)(-?)|([zx])([\d/]*)|(.)/g;
const MODES: Record<string, number> = {
  '': 0,
  maj: 0,
  major: 0,
  ion: 0,
  ionian: 0,
  mix: -1,
  mixolydian: -1,
  dor: -2,
  dorian: -2,
  m: -3,
  min: -3,
  minor: -3,
  aeo: -3,
  aeolian: -3,
  phr: -4,
  phrygian: -4,
  loc: -5,
  locrian: -5,
  lyd: 1,
  lydian: 1,
};
const FIFTHS: Record<string, number> = { C: 0, G: 1, D: 2, A: 3, E: 4, B: 5, F: -1 };

export function meterOf(text: string): string | null {
  const t = text.trim();
  if (t === 'C') return '4/4';
  if (t === 'C|') return '2/2';
  const m = /^(\d+)\/(\d+)$/.exec(t);
  return m && Number(m[1]) && Number(m[2]) ? `${Number(m[1])}/${Number(m[2])}` : null;
}
export const wholes = (meter: string) => {
  const [n = 0, d = 1] = meter.split('/').map(Number);
  return n / d;
};

/** Per-letter alterations (C..B) of a K: field, or null for one this cannot read. */
function keySignature(field: string): number[] | null {
  const words = field.trim().split(/\s+/);
  const m = /^([A-G])([#b]?)(.*)$/.exec(words[0] ?? '');
  if (!m) return null;
  let mode = (m[3] ?? '').toLowerCase();
  const rest = words.slice(1);
  if (!mode && rest[0] && Object.hasOwn(MODES, rest[0].toLowerCase()))
    mode = rest.shift()!.toLowerCase();
  if (!Object.hasOwn(MODES, mode) || rest.some((word) => !word.includes('='))) return null;
  const count =
    (FIFTHS[m[1] ?? ''] ?? 0) + (m[2] === '#' ? 7 : m[2] === 'b' ? -7 : 0) + (MODES[mode] ?? 0);
  if (Math.abs(count) > 7) return null;
  const sig = [0, 0, 0, 0, 0, 0, 0],
    order = count > 0 ? 'FCGDAEB' : 'BEADGCF';
  for (let i = 0; i < Math.abs(count); i++) sig[STEPS.indexOf(order[i] ?? '')] = Math.sign(count);
  return sig;
}

/** An ABC length (`2`, `/`, `3/2`, `//`) in L: units; null unless its denominator is a power of two. */
export function parseLen(text: string): number | null {
  const m = /^(\d*)(\/*)(\d*)$/.exec(text);
  if (!m) return null;
  const slashes = m[2]?.length ?? 0;
  const den = !slashes
    ? m[3]
      ? NaN
      : 1
    : m[3]
      ? slashes === 1
        ? Number(m[3])
        : NaN
      : 2 ** slashes;
  const num = Number(m[1] || 1);
  return num > 0 && den > 0 && Number.isInteger(Math.log2(den)) ? num / den : null;
}

export function lenText(x: number): string {
  let d = 1;
  while (!Number.isInteger(x * d)) d *= 2;
  const n = x * d;
  return d === 1 ? (n === 1 ? '' : `${n}`) : `${n === 1 ? '' : n}/${d}`;
}

/** A new piece's lengths: whole units the transcriber would not write are tied from ones it would. */
function chunks(x: number): number[] {
  if (!Number.isInteger(x) || LENGTHS.includes(x)) return [x];
  const out: number[] = [];
  while (x > 0) {
    const c = LENGTHS.find((v) => v <= x)!;
    out.push(c);
    x -= c;
  }
  return out;
}

const written = (alt: number) => (alt > 0 ? '^'.repeat(alt) : alt < 0 ? '_'.repeat(-alt) : '=');
export const barLine = (bars: string[]) => bars.map((bar) => `${bar}|`).join('');
export const unitCount = (part: Part) => part.bars.reduce((sum, bar) => sum + bar.count, 0);
export const label = (marker: string) => marker.trim().slice(1).trim();

/** Bars `from` to `to` (unit offsets, a multi-bar rest counting each bar) of a part, cutting a `Zn` where needed. */
export function sliceBars(bars: Bar[], from: number, to: number): string[] {
  const out: string[] = [];
  let at = 0;
  for (const bar of bars) {
    const lo = Math.max(from, at),
      hi = Math.min(to, at + bar.count);
    if (lo < hi) {
      out.push(
        hi - lo === bar.count
          ? bar.text
          : `${lo === at ? bar.text.slice(0, bar.text.lastIndexOf('Z')) : ''}Z${hi - lo > 1 ? hi - lo : ''}`,
      );
    }
    at += bar.count;
  }
  return out;
}

/** The score's parse, its L: unit and each voice's bars with their meter and key. */
export function scan(abc: string) {
  const parsed = parseScore(abc);
  if (typeof parsed === 'string') return parsed;
  const lines = abc.replace(/\r\n?/g, '\n').split('\n');
  const keyLine = lines.findIndex((line) => /^K:/.test(line.trim()));
  const header = lines.slice(0, keyLine + 1).map((line) => line.trim());
  const field = (tag: string) => header.find((line) => line.startsWith(`${tag}:`))?.slice(2);
  const headerMeter = meterOf(field('M') ?? '');
  if (!headerMeter) return 'The score needs an M: line with a meter such as 4/4.';
  const length = field('L');
  const unit =
    length === undefined
      ? wholes(headerMeter) < 0.75
        ? 1 / 16
        : 1 / 8
      : parseLen(length.trim().replace(/^1(?=\/)/, ''));
  if (!unit) return `Unsupported note length "L:${length}".`;
  const headerSig = keySignature(field('K') ?? '');
  if (!headerSig) return `Unsupported key "K:${field('K')}".`;
  if (
    lines
      .slice(keyLine + 1)
      .some(
        (line) => /^L:/.test(line.trim()) || (!line.trim().startsWith('%') && /\[[LM]:/.test(line)),
      )
  )
    return 'Length changes and inline meter changes are not supported here.';

  const meters = new Map<string, string>(),
    keys = new Map<string, number[]>();
  const rows = new Map<string, Row[]>(),
    partMeters = new Map<Part, PartMeters>();
  let voice = '';
  const apply = (line: string): string | null => {
    const text = line.trim();
    if (/^V:/.test(text)) voice = text.slice(2).trim().split(/\s+/)[0] ?? '';
    else if (/^M:/.test(text)) {
      const m = meterOf(text.slice(2));
      if (!m) return `Unsupported meter "${text}".`;
      meters.set(voice, m);
    } else if (/^K:/.test(text)) {
      const k = keySignature(text.slice(2));
      if (!k) return `Unsupported key "${text}".`;
      keys.set(voice, k);
    }
    return null;
  };
  for (const item of parsed.items.slice(keyLine + 1)) {
    const problem = item.kind === 'line' ? apply(item.text) : null;
    if (problem) return problem;
    if (item.kind !== 'group') continue;
    for (const part of item.group.parts) {
      const before = meters.get(part.voice) ?? headerMeter;
      for (const line of part.pre) {
        const p = apply(line);
        if (p) return p;
      }
      const meter = meters.get(part.voice) ?? headerMeter;
      partMeters.set(part, { before, meter });
      const list = rows.get(part.voice) ?? [];
      rows.set(part.voice, list);
      let bar = item.group.firstBar;
      for (const b of part.bars) {
        const sig = keys.get(part.voice) ?? headerSig;
        const multi = b.text
          .replace(/"[^"]*"/g, '')
          .trim()
          .match(/^Z(\d*)$/);
        const prefix = b.text.slice(0, b.text.lastIndexOf('Z'));
        for (let i = 0; i < b.count; i++)
          list.push({
            bar: bar++,
            group: item.group,
            text: multi ? '' : b.text,
            z: multi ? (i ? '' : prefix) : null,
            meter,
            sig,
          });
        // A key change inside a bar governs the bars after it.
        for (const [, k] of b.text.matchAll(/\[K:([^\]]*)\]/g)) {
          const s = keySignature(k ?? '');
          if (s) keys.set(part.voice, s);
        }
      }
    }
  }
  const parts = parsed.groups.flatMap((g) => g.parts);
  const lead = parts.find((p) => !p.header || isVocal(p.header))?.voice ?? '';
  return { ...parsed, unit, rows, partMeters, lead };
}

/** A bar's events, or the bit of notation this cannot read. */
function readBar(text: string): Ev[] | string {
  const evs: Ev[] = [];
  for (const m of text.matchAll(TOKEN)) {
    const [whole, space, chord, acc, name, len, tie, rest, restLen, other] = m;
    if (space || chord) {
      evs.push({ kind: 'mark', text: whole, space: !!space });
      continue;
    }
    if (other) return other;
    const l = parseLen((name ? len : restLen) ?? '');
    if (l === null) return whole;
    if (!name) {
      evs.push({ kind: 'rest', char: rest ?? '', len: l, lenText: restLen });
      continue;
    }
    const first = name[0] ?? '';
    const step = STEPS.indexOf(first.toUpperCase());
    const octave =
      (first === first.toUpperCase() ? 4 : 5) +
      (name.match(/'/g)?.length ?? 0) -
      (name.match(/,/g)?.length ?? 0);
    evs.push({
      kind: 'note',
      acc: acc ?? '',
      name,
      len: l,
      lenText: len,
      tie: !!tie,
      index: 7 * octave + step,
      step,
      alt: 0,
      cont: false,
    });
  }
  return evs;
}

/** The voice's events for `rows`, each note with the alteration it sounds at
 *  and whether a tie carries it on from the note before. */
export function sourceEvents(
  rows: Row[],
  unit: number,
  voice: string,
  tieIn: { index: number; alt: number } | null,
  full = true,
): Ev[] | string {
  const evs: Ev[] = [];
  let tie = tieIn;
  for (const row of rows) {
    const size = wholes(row.meter) / unit;
    const read = readBar(row.z ?? row.text);
    if (typeof read === 'string')
      return `Bar ${row.bar} has notation this cannot regroup ("${read}").`;
    if (row.z !== null) read.push({ kind: 'rest', char: 'z', len: size });
    const units = read.reduce((sum, ev) => sum + (ev.kind === 'mark' ? 0 : ev.len), 0);
    if (full && Math.abs(units - size) > 1e-9) {
      return `Bar ${row.bar}${voice ? ` in ${voice}` : ''} does not fill its ${row.meter} meter, so the voices cannot be regrouped together.`;
    }
    const exact = new Map<number, number>();
    for (const ev of read) {
      if (ev.kind === 'rest') tie = null;
      if (ev.kind !== 'note') continue;
      ev.cont = tie?.index === ev.index;
      ev.alt = ev.cont
        ? tie!.alt
        : ev.acc
          ? (MARK[ev.acc] ?? 0)
          : (exact.get(ev.index) ?? row.sig[ev.step] ?? 0);
      if (!ev.cont && ev.acc) exact.set(ev.index, ev.alt);
      tie = ev.tie ? { index: ev.index, alt: ev.alt } : null;
    }
    evs.push(...read);
  }
  return evs;
}

/** The events cut into bars of `size` units, with ties and accidentals for the new bar lines. */
export function cut(evs: Ev[], size: number, sig: number[]): string[] {
  const bars: string[] = [];
  let cur = '',
    t = 0,
    exact = new Map<number, number>(),
    letter = new Map<number, number>();
  const close = () => {
    bars.push(cur);
    cur = '';
    t = 0;
    exact = new Map();
    letter = new Map();
  };
  // abcjs reads a tied-on note at the tied pitch and ignores its accidental,
  // so only the letter view (YuE2's) follows one; any other note sets both.
  const prefix = (ev: Note, cont: boolean, acc: string) => {
    if (cont) {
      if (!acc && (letter.get(ev.step) ?? sig[ev.step]) === ev.alt) return '';
      letter.set(ev.step, ev.alt);
      return acc || written(ev.alt);
    }
    if (
      !acc &&
      (exact.get(ev.index) ?? sig[ev.step]) === ev.alt &&
      (letter.get(ev.step) ?? sig[ev.step]) === ev.alt
    )
      return '';
    exact.set(ev.index, ev.alt);
    letter.set(ev.step, ev.alt);
    return acc || written(ev.alt);
  };
  // Rests next to each other are one rest, cut where the new bar lines fall.
  const joined: Ev[] = [];
  for (const ev of evs) {
    const prev = joined.at(-1);
    if (ev.kind === 'rest' && prev?.kind === 'rest' && prev.char === ev.char)
      joined[joined.length - 1] = { ...prev, len: prev.len + ev.len, lenText: undefined };
    else joined.push(ev);
  }
  for (const ev of joined) {
    if (t === size) close();
    if (ev.kind === 'mark') {
      if (!ev.space || cur) cur += ev.text;
      continue;
    }
    let left = ev.len,
      first = true;
    while (left > 1e-9) {
      if (t === size) close();
      const piece = Math.min(left, size - t);
      const lens = piece === ev.len && ev.lenText !== undefined ? [ev.len] : chunks(piece);
      for (const l of lens) {
        const text = piece === ev.len && ev.lenText !== undefined ? ev.lenText : lenText(l);
        left -= l;
        t += l;
        if (ev.kind === 'rest') cur += ev.char + text;
        else
          cur +=
            prefix(ev, ev.cont || !first, first ? ev.acc : '') +
            ev.name +
            text +
            (left > 1e-9 || ev.tie ? '-' : '');
        first = false;
      }
    }
  }
  if (cur) close();
  return bars;
}
