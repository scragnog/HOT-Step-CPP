// waveformPalette.ts — the canvas colours shared by the player waveforms.
// Reads the same CSS channel tokens Tailwind uses, so a skin recolours the
// waveforms with the rest of the UI.
export interface WaveformPalette {
  primary: string;
  accent: string;
  labelBackground: string;
  labelColor: string;
}

const channel = (name: string, fallback: string): string => {
  if (typeof document === 'undefined') return fallback;
  const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return value ? `rgb(${value})` : fallback;
};

export const waveformPalette = (): WaveformPalette => ({
  primary: channel('--pink-500', 'rgb(236 72 153)'),
  accent: channel('--rose-500', 'rgb(244 63 94)'),
  labelBackground: channel('--zinc-900', 'rgb(24 24 27)'),
  labelColor: channel('--zinc-200', 'rgb(228 228 231)'),
});
