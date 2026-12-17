// Chord symbols: parsing, spelling, spell-out and pitch-class inference.

import { child, children, value } from './xml';
import { NATURAL, TICKS_PER_QUARTER, type Transpose } from './abc';

const KINDS: Record<string, [string, boolean]> = {
  major: ['', true],
  minor: ['m', true],
  augmented: ['aug', true],
  diminished: ['dim', true],
  dominant: ['7', true],
  'major-seventh': ['maj7', true],
  'minor-seventh': ['m7', true],
  'diminished-seventh': ['dim7', true],
  'half-diminished': ['m7b5', true],
  'major-minor': ['m(maj7)', true],
  'major-sixth': ['6', true],
  'minor-sixth': ['m6', true],
  'suspended-fourth': ['sus4', true],
  'suspended-second': ['sus2', true],
  'augmented-seventh': ['aug', false],
  'dominant-ninth': ['7', false],
  'dominant-11th': ['7', false],
  'dominant-13th': ['7', false],
  'major-ninth': ['maj7', false],
  'major-11th': ['maj7', false],
  'major-13th': ['maj7', false],
  'minor-ninth': ['m7', false],
  'minor-11th': ['m7', false],
  'minor-13th': ['m7', false],
  power: ['', false],
  pedal: ['', false],
};
const accidental = (alter: number) => (alter < 0 ? 'b'.repeat(-alter) : '#'.repeat(alter));

export interface Chord {
  root: number;
  quality: string;
  bass: string;
}
// Each quality's tones as steps on the line of fifths from the root (dim7's 6th is a bb7).
const FIFTHS_FROM_ROOT: Record<string, number[]> = {
  '': [0, 4, 1],
  m: [0, -3, 1],
  aug: [0, 4, 8],
  dim: [0, -3, -6],
  sus4: [0, -1, 1],
  '7sus4': [0, -1, 1, -2],
  sus2: [0, 2, 1],
  '7': [0, 4, 1, -2],
  maj7: [0, 4, 1, 5],
  m7: [0, -3, 1, -2],
  'm(maj7)': [0, -3, 1, 5],
  '6': [0, 4, 1, 3],
  m6: [0, -3, 1, 3],
  dim7: [0, -3, -6, -9],
  m7b5: [0, -3, -6, -2],
};
const LINE_OF_FIFTHS: Record<string, number> = { F: 0, C: 1, G: 2, D: 3, A: 4, E: 5, B: 6 };

/** The root's name as SheetSage2 spells chords (sheetsage-events.h correct_chord,
 *  after upstream correct_chord_spelling): the spelling whose tones sit closest to
 *  the key signature on the line of fifths, the root counting twice; ties go to C-B order. */
function rootName(chord: Chord, fifths: number): string {
  const window = fifths + 1 + 2;
  let best = { score: Infinity, name: '' };
  for (const step of 'CDEFGAB') {
    const alter = ((((chord.root - NATURAL[step] + 6) % 12) + 12) % 12) - 6;
    const pos = LINE_OF_FIFTHS[step] + 7 * alter;
    const far = (off: number) => Math.max(Math.abs(pos + off - window) - 3, 0);
    const score =
      (FIFTHS_FROM_ROOT[chord.quality] ?? [0]).reduce((s, off) => s + far(off), 0) + far(0);
    if (score < best.score) best = { score, name: step + accidental(alter) };
  }
  return best.name;
}
export const label = (chord: Chord, fifths: number) =>
  rootName(chord, fifths) + chord.quality + chord.bass;

/** A <harmony> as a chord; null for N.C., undefined when unsupported. */
export function harmony(item: Element, warnings: Set<string>): Chord | null | undefined {
  const kind = value(item, 'kind');
  if (kind === 'none') return null;
  const root = child(item, 'root'),
    bass = child(item, 'bass');
  const mapped = KINDS[kind];
  if (!root || !mapped || !(value(root, 'root-step') in NATURAL)) {
    warnings.add('Chord symbols of an unsupported type are omitted');
    return undefined;
  }
  let [quality, exact] = mapped;
  const degrees = children(item, 'degree').map((d) => value(d, 'degree-value'));
  if (quality === 'sus4' && degrees.length === 1 && degrees[0] === '7') quality = '7sus4';
  else if (degrees.length) exact = false;
  if (!exact) warnings.add("Chord symbols outside YuE2's chord set are simplified");
  const name = (node: Element, prefix: string) =>
    value(node, `${prefix}-step`) +
    accidental(Math.round(Number(value(node, `${prefix}-alter`) || 0)));
  const alter = Math.round(Number(value(root, 'root-alter') || 0));
  return {
    root: ((NATURAL[value(root, 'root-step')] ?? NaN) + alter + 12) % 12,
    quality,
    bass: bass ? '/' + name(bass, 'bass') : '',
  };
}

export interface Sounding {
  start: number;
  end: number;
  pc: number;
  midi: number;
  weight: number;
}

/** Every sounding note and chord symbol of a part per measure, in 32nd ticks, for
 *  chords from other parts and chord inference. With `melodyVoice`, notes of the
 *  imported melody line weigh half. */
export function partHarmony(
  part: Element,
  melodyVoice: string | null,
  melodyStaff: number,
  warnings: Set<string>,
): { notes: Sounding[]; chords: { at: number; chord: Chord | null }[] }[] {
  let divisions = 1,
    transposition: Transpose = { diatonic: 0, chromatic: 0, octave: 0 };
  return children(part, 'measure').map((measure) => {
    let cursor = 0,
      last = 0;
    const notes: Sounding[] = [];
    const chords: { at: number; chord: Chord | null }[] = [];
    for (const item of Array.from(measure.children)) {
      if (item.localName === 'attributes') {
        divisions = Number(value(item, 'divisions')) || divisions;
        const trans = child(item, 'transpose');
        if (trans)
          transposition = {
            diatonic: Number(value(trans, 'diatonic')) || 0,
            chromatic: Number(value(trans, 'chromatic')) || 0,
            octave: Number(value(trans, 'octave-change')) || 0,
          };
      }
      if (item.localName === 'harmony') {
        const chord = harmony(item, warnings);
        if (chord !== undefined)
          chords.push({
            at: Math.max(
              0,
              Math.round(
                ((cursor + (Number(value(item, 'offset')) || 0)) * TICKS_PER_QUARTER) / divisions,
              ),
            ),
            chord,
          });
      }
      if (item.localName === 'backup' || item.localName === 'forward') {
        const n = Number(value(item, 'duration')) || 0;
        cursor += item.localName === 'backup' ? -n : n;
      }
      if (item.localName !== 'note' || child(item, 'grace')) continue;
      const n = Number(value(item, 'duration')) || 0;
      const chord = !!child(item, 'chord');
      const start = chord ? last : cursor;
      if (!chord) {
        last = cursor;
        cursor += n;
      }
      const p = child(item, 'pitch');
      if (!p || child(item, 'rest')) continue;
      const step = value(p, 'step'),
        alter = Math.round(Number(value(p, 'alter') || 0)),
        octave = Number(value(p, 'octave'));
      if (!(step in NATURAL) || !Number.isFinite(octave)) continue;
      const melody =
        melodyVoice !== null &&
        !chord &&
        (Number(value(item, 'staff')) || 1) === melodyStaff &&
        (value(item, 'voice') || melodyVoice) === melodyVoice;
      const midi =
        12 * (octave + 1) +
        NATURAL[step] +
        alter +
        transposition.chromatic +
        12 * transposition.octave;
      if (
        Math.abs(
          (start * TICKS_PER_QUARTER) / divisions -
            Math.round((start * TICKS_PER_QUARTER) / divisions),
        ) > 1e-6 ||
        Math.abs(
          ((start + n) * TICKS_PER_QUARTER) / divisions -
            Math.round(((start + n) * TICKS_PER_QUARTER) / divisions),
        ) > 1e-6
      )
        warnings.add('Tuplets and notes shorter than a 32nd are rounded to the 32nd-note grid');
      notes.push({
        start: (start * TICKS_PER_QUARTER) / divisions,
        end: ((start + n) * TICKS_PER_QUARTER) / divisions,
        pc: ((midi % 12) + 12) % 12,
        midi,
        weight: melody ? 0.5 : 1,
      });
    }
    return { notes, chords };
  });
}

const TEMPLATES: [string, number[]][] = [
  ['', [0, 4, 7]],
  ['m', [0, 3, 7]],
  ['7', [0, 4, 7, 10]],
  ['m7', [0, 3, 7, 10]],
  ['maj7', [0, 4, 7, 11]],
  ['dim', [0, 3, 6]],
];

/** The best-matching chord for the notes sounding in [from, to), or null if none sound.
 *  ponytail: duration-weighted pitch-class template match over six chord types,
 *  with a bonus for the lowest note as root; no voice leading, key context or
 *  slash chords. A real chord recogniser (or SheetSage on a render) if this misreads. */
export function inferChord(notes: Sounding[], from: number, to: number): Chord | null {
  const chroma = new Array<number>(12).fill(0);
  let bass: Sounding | null = null;
  for (const n of notes) {
    const overlap = Math.min(n.end, to) - Math.max(n.start, from);
    if (overlap <= 0) continue;
    chroma[n.pc] += overlap * n.weight;
    if (n.weight === 1 && (!bass || n.midi < bass.midi)) bass = n;
  }
  const total = chroma.reduce((a, b) => a + b, 0);
  if (!total) return null;
  let best = { score: -Infinity, root: 0, quality: '' };
  for (let root = 0; root < 12; root++) {
    for (const [quality, intervals] of TEMPLATES) {
      const inside = intervals.reduce((s, i) => s + chroma[(root + i) % 12], 0);
      const score =
        2 * inside -
        total -
        (intervals.length > 3 ? 0.15 * total : 0) +
        (bass?.pc === root ? 0.1 * total : 0);
      if (score > best.score) best = { score, root, quality };
    }
  }
  return { root: best.root, quality: best.quality, bass: '' };
}

