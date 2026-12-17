// spectrumPlot.ts — shared geometry and math for the spectrum graphs
// (Compare, Training ladder A/B comparison and PlayerRta).

export const HEIGHT = 236;
export const LEFT = 47;
export const TOP = 25;
export const BOTTOM = HEIGHT - 27;
export const MIN_HZ = 20;
export const MAX_HZ = 20_000;
const MIN_DB = -100;
const HALF_BAND = 2 ** (1 / 24); // Half-width of a 1/12-octave band
export const FREQUENCIES = [20, 50, 100, 200, 500, 1_000, 2_000, 5_000, 10_000, 20_000];
export const LEVELS = [0, -20, -40, -60, -80, -100];

// Web Audio's Blackman window has a gain of 0.42. A full-scale sinusoid
// contributes half its amplitude to each side of the FFT.
export const FULL_SCALE_POWER = (0.42 / 2) ** 2;
export const FULL_SCALE_DB = 10 * Math.log10(FULL_SCALE_POWER);

export const yAt = (db: number) =>
  TOP + (BOTTOM - TOP) * Math.min(1, Math.max(0, db / MIN_DB));

export const hzToX = (hz: number, left: number, right: number) =>
  left + (right - left) * Math.log(hz / MIN_HZ) / Math.log(MAX_HZ / MIN_HZ);

export function plot(values: Float32Array, binHz: number, xAt: (hz: number) => number): string {
  const start = Math.ceil(MIN_HZ / binHz);
  const end = Math.min(values.length - 1, Math.floor(MAX_HZ / binHz));
  const points: string[] = [];
  for (let bin = start; bin <= end; bin++) {
    points.push(`${xAt(bin * binHz).toFixed(2)},${yAt(values[bin]).toFixed(2)}`);
  }
  return points.join(' ');
}

/** Average linear power in each fractional-octave band before plotting in dB. */
export function octaveSmoother(length: number) {
  const cumulative = new Float64Array(length + 1);
  const smoothed = new Float32Array(length);
  const bands = Array.from({ length }, (_, bin) => ({
    first: Math.ceil(bin / HALF_BAND),
    last: Math.min(length - 1, Math.floor(bin * HALF_BAND)),
  }));
  return (db: Float32Array) => {
    for (let bin = 0; bin < length; bin++) {
      cumulative[bin + 1] = cumulative[bin] + 10 ** (db[bin] / 10);
    }
    for (let bin = 0; bin < length; bin++) {
      const { first, last } = bands[bin];
      const power = (cumulative[last + 1] - cumulative[first]) / (last - first + 1);
      smoothed[bin] = 10 * Math.log10(power);
    }
    return smoothed;
  };
}

export const spectrumLabels = (width: number) =>
  width < 440 ? [20, 100, 1_000, 5_000, 20_000] : FREQUENCIES;
