// camelot.ts — the Camelot wheel: a key name to its wheel code, a wheel code
// to its colour, and how two wheel codes mix. Pure tables and functions, so
// StormPage renders and this file is the only place the wheel is defined.

/** Key names as the analyser writes them, major on B and minor on A. */
export const KEY_TO_CAMELOT: Record<string, string> = {
  C: '8B',
  G: '9B',
  D: '10B',
  A: '11B',
  E: '12B',
  B: '1B',
  'F#': '2B',
  'C#': '3B',
  'G#': '4B',
  'D#': '5B',
  'A#': '6B',
  F: '7B',
  Am: '8A',
  Em: '9A',
  Bm: '10A',
  'F#m': '11A',
  'C#m': '12A',
  'G#m': '1A',
  'D#m': '2A',
  'A#m': '3A',
  Fm: '4A',
  Cm: '5A',
  Gm: '6A',
  Dm: '7A',
};

/** One hue per wheel position; the A and B halves of a position share it. */
const CAMELOT_HUE: Record<string, string> = {
  '1': '#e74c3c',
  '2': '#e67e22',
  '3': '#f1c40f',
  '4': '#2ecc71',
  '5': '#1abc9c',
  '6': '#3498db',
  '7': '#9b59b6',
  '8': '#e91e63',
  '9': '#ff5722',
  '10': '#4caf50',
  '11': '#00bcd4',
  '12': '#673ab7',
};

export function camelotColor(c: string): string {
  return CAMELOT_HUE[c?.replace(/[AB]/, '')] || '#555';
}

/** Same code, or a step either way on the same half (12 wraps to 1). */
export function keyCompat(a: string, b: string): 'compat' | 'adjacent' | 'clash' {
  if (!a || !b) return 'clash';
  const an = parseInt(a),
    am = a.slice(-1),
    bn = parseInt(b),
    bm = b.slice(-1);
  if (an === bn && am === bm) return 'compat';
  if (am === bm && (Math.abs(an - bn) === 1 || Math.abs(an - bn) === 11)) return 'compat';
  if (an === bn) return 'adjacent';
  if (am === bm && (Math.abs(an - bn) === 2 || Math.abs(an - bn) === 10)) return 'adjacent';
  return 'clash';
}
