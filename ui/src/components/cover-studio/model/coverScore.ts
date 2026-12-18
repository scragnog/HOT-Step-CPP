// coverScore.ts — the score's tempo and key, read from its ABC header.
//
// Split out of CoverStudio.tsx: the studio keeps the score document and the
// JSX, this module answers what the header says and whether that disagrees with
// the analysed source. No React, no I/O, callable from a test.

import { coverScoreKeyLabel } from './coverSettings';

/** The score's tempo from its `Q:` header, 0 when it has none. */
export function scoreBpmOf(abc: string): number {
  return Math.round(Number(abc.match(/^Q:[^=\r\n]*=\s*(\d+(?:\.\d+)?)/m)?.[1]) || 0);
}

/** The ½×/2× factor, only while it belongs to this score: a new score starts at 1. */
export function scoreTempoFactorOf(scale: { abc: string; factor: number }, abc: string): number {
  return scale.abc === abc ? scale.factor : 1;
}

/** The tempo a dataset save writes: the score's own, scaled. */
export function scaledScoreBpmOf(bpm: number, factor: number): number {
  return Math.round(bpm * factor);
}

/** The factor after one ½×/2× press. */
export function nextTempoFactor(current: number, by: number): number {
  return current * by;
}

/** The score's key with its mode capitalised: "c major" → "C Major". */
export function scoreKeyOf(abc: string): string {
  return coverScoreKeyLabel(abc).replace(
    /(major|minor|dorian|phrygian|lydian|mixolydian|locrian)$/,
    (m) => m[0].toUpperCase() + m.slice(1),
  );
}

/** Whether the score's tempo or key disagrees with the analysed source, which
 *  is what offers the "Save to dataset" line. */
export function scoreDetailsDifferOf(input: {
  leadSheetMode: boolean;
  datasetAnalysis: boolean;
  analysis: { bpm: number; key: string } | null;
  scoreBpm: number;
  scoreKey: string;
}): boolean {
  const { leadSheetMode, datasetAnalysis, analysis, scoreBpm, scoreKey } = input;
  return (
    leadSheetMode &&
    datasetAnalysis &&
    !!analysis &&
    scoreBpm > 0 &&
    !!scoreKey &&
    (Math.round(analysis.bpm) !== scoreBpm ||
      analysis.key.toLowerCase() !== scoreKey.toLowerCase())
  );
}
