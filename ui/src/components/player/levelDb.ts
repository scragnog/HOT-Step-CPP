/** Quietest level the meter shows. Silence is -Infinity in dB; this keeps it a number. */
export const LEVEL_FLOOR_DB = -90;

export interface LevelDb {
  /** Highest absolute sample, in dBFS (0 = full scale). */
  peakDb: number;
  /** Root-mean-square of the samples, in dBFS. A full-scale sine is -3.01. */
  rmsDb: number;
}

const toDb = (linear: number): number =>
  linear > 0 ? Math.max(LEVEL_FLOOR_DB, 20 * Math.log10(linear)) : LEVEL_FLOOR_DB;

/** Peak and RMS of one block of samples (-1..1), in dBFS, clamped to LEVEL_FLOOR_DB. */
export function levelDb(samples: ArrayLike<number>): LevelDb {
  const n = samples.length;
  if (!n) return { peakDb: LEVEL_FLOOR_DB, rmsDb: LEVEL_FLOOR_DB };
  let peak = 0;
  let sumSquares = 0;
  for (let i = 0; i < n; i++) {
    const s = samples[i];
    const a = s < 0 ? -s : s;
    if (a > peak) peak = a;
    sumSquares += s * s;
  }
  return { peakDb: toDb(peak), rmsDb: toDb(Math.sqrt(sumSquares / n)) };
}
