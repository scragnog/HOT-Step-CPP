// Pure bars ↔ seconds maths for Song Builder's section-length control.
//
// Bars are the musical unit the section is authored in; the control also
// offers seconds, and the estimate reads the lyrics. Both directions are
// arithmetic only, so they live here and not in the studio.

/** Common bar counts the length presets offer. */
export const BAR_PRESETS = [2, 4, 6, 8, 12, 16, 24, 32];

/** Seconds a bar count covers at the project's tempo; 0 when there is no BPM. */
export function barsToSeconds(bars: number, beatsPerBar: number, bpm: number): number {
  return bpm > 0 ? Math.max(1, Math.round((bars * beatsPerBar * 60) / bpm)) : 0;
}

/** The inverse: how many bars a stored section length covers at the project's
 *  tempo, so a section can be described in the unit it was authored in. */
export function secondsToBars(seconds: number, beatsPerBar: number, bpm: number): number {
  return bpm > 0 && seconds > 0 ? Math.round((seconds * bpm) / (beatsPerBar * 60)) : 0;
}

/** Sung lines in a lyric block — blank lines and [structure] tags excluded. */
export function sungLineCount(lyrics: string): number {
  return lyrics
    .split('\n')
    .map((line) => line.trim())
    .filter((line) => line && !/^\[.*\]$/.test(line)).length;
}

/** Snap a rough bar estimate to the closest common bar count. */
export function snapBars(bars: number): number {
  return BAR_PRESETS.reduce(
    (a, b) => (Math.abs(b - bars) < Math.abs(a - bars) ? b : a),
    BAR_PRESETS[0],
  );
}
