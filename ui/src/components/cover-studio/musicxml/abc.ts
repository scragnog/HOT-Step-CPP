// ABC pitch, key and duration helpers for the MusicXML importer.

import { MusicXmlImportError } from './types';
import { child, value } from './xml';

export const NATURAL: Record<string, number> = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };

export const TICKS_PER_QUARTER = 8;
const LENGTHS = [48, 32, 24, 16, 12, 8, 6, 4, 3, 2, 1];
export function split(ticks: number): number[] {
  const out: number[] = [];
  while (ticks > 0) {
    const n = LENGTHS.find((l) => l <= ticks)!;
    out.push(n);
    ticks -= n;
  }
  return out;
}
export const len = (n: number) => (n === 1 ? '' : String(n));

const MAJOR_SHARP = ['C', 'G', 'D', 'A', 'E', 'B', 'F#', 'C#'];
const MAJOR_FLAT = ['C', 'F', 'Bb', 'Eb', 'Ab', 'Db', 'Gb', 'Cb'];
const MINOR_SHARP = ['A', 'E', 'B', 'F#', 'C#', 'G#', 'D#', 'A#'];
const MINOR_FLAT = ['A', 'D', 'G', 'C', 'F', 'Bb', 'Eb', 'Ab'];
export function keyAlters(fifths: number): Record<string, number> {
  const order = fifths >= 0 ? 'FCGDAEB' : 'BEADGCF';
  return Object.fromEntries(
    Array.from(order.slice(0, Math.abs(fifths)), (l) => [l, Math.sign(fifths)]),
  );
}
export function soundingKey(
  fifths: number,
  mode: string,
  chromatic: number,
): { name: string; fifths: number } {
  const names = mode === 'minor' ? [MINOR_FLAT, MINOR_SHARP] : [MAJOR_FLAT, MAJOR_SHARP];
  const root = (name: string) =>
    (NATURAL[name[0]] + (name.includes('b') ? -1 : name.includes('#') ? 1 : 0) + 12) % 12;
  const written = fifths < 0 ? names[0][-fifths] : names[1][fifths];
  const target = (root(written) + chromatic + 120) % 12;
  const candidates = Array.from({ length: 15 }, (_, i) => i - 7).filter(
    (f) => root(f < 0 ? names[0][-f] : names[1][f]) === target,
  );
  const chosen =
    candidates.sort((a, b) => Math.abs(a - fifths) - Math.abs(b - fifths))[0] ?? fifths;
  return {
    name: (chosen < 0 ? names[0][-chosen] : names[1][chosen]) + (mode === 'minor' ? 'm' : ''),
    fifths: chosen,
  };
}

export interface Pitch {
  step: string;
  octave: number;
  alter: number;
}
export interface Transpose {
  diatonic: number;
  chromatic: number;
  octave: number;
}
const STEPS = 'CDEFGAB';
export function transposePitch(p: Pitch, t: Transpose): Pitch {
  const old = p.octave * 7 + STEPS.indexOf(p.step);
  const next = old + t.diatonic + 7 * t.octave;
  const step = STEPS[((next % 7) + 7) % 7];
  const octave = Math.floor(next / 7);
  const midi = 12 * (p.octave + 1) + NATURAL[p.step] + p.alter + t.chromatic + 12 * t.octave;
  const alter = midi - (12 * (octave + 1) + NATURAL[step]);
  if (Math.abs(alter) > 2) throw new MusicXmlImportError('Unsupported transposed pitch');
  return { step, octave, alter };
}
export function pitch(note: Element): Pitch {
  const p = child(note, 'pitch');
  if (!p) throw new MusicXmlImportError('Unpitched notes are unsupported');
  const step = value(p, 'step');
  const octave = Number(value(p, 'octave'));
  const alter = Number(value(p, 'alter') || 0);
  if (!/^[A-G]$/.test(step) || !Number.isInteger(octave) || ![-2, -1, 0, 1, 2].includes(alter))
    throw new MusicXmlImportError('Unsupported pitch');
  return { step, octave, alter };
}

/** Writes accidentals so the pitch reads the same whether an accidental carries
 *  to every octave of its letter for the rest of the bar (YuE2's training
 *  convention) or only to its own octave (standard ABC, abcjs). */
export function spell(
  p: Pitch,
  key: Record<string, number>,
  letter: Map<string, number>,
  exact: Map<string, number>,
): string {
  const inKey = key[p.step] ?? 0;
  const id = p.step + p.octave;
  const mark =
    (letter.get(p.step) ?? inKey) === p.alter && (exact.get(id) ?? inKey) === p.alter
      ? ''
      : p.alter < 0
        ? '_'.repeat(-p.alter)
        : p.alter > 0
          ? '^'.repeat(p.alter)
          : '=';
  if (mark) {
    letter.set(p.step, p.alter);
    exact.set(id, p.alter);
  }
  return (
    mark +
    (p.octave >= 5
      ? p.step.toLowerCase() + "'".repeat(p.octave - 5)
      : p.step + ','.repeat(Math.max(0, 4 - p.octave)))
  );
}

