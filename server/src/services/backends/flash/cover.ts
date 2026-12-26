import { z } from 'zod';
import { scoreBarClock } from '../yue2/scoreClock.js';
import { transposeAbc } from '../yue2/abcTranspose.js';
import { shiftOctave } from '../yue2/coverArrangement.js';
import { isScoreVocalVoice, vocalVoiceIds } from '../yue2/scoreHealth.js';

const coverInput = z.object({
  score: z.string().min(1).refine(score => Buffer.byteLength(score) <= 32768
    && !/\0|[\uD800-\uDFFF]|<\/?(?:abc|think)>|<\|/u.test(score)),
  sourceId: z.string().min(1),
  sourceLabel: z.string().min(1),
  keyShift: z.number().int().min(-12).max(12),
  vocalOctave: z.number().int().min(-2).max(2),
});

export function flashCoverInput(value: unknown) {
  if (value === undefined) return undefined;
  const parsed = coverInput.safeParse(value);
  if (!parsed.success) throw new Error('Invalid Flash cover score or source');
  return parsed.data;
}

export function buildFlashCoverScore(approvedAbc: string, keyShift: number, vocalOctave: number): string {
  const abc = transposeAbc(approvedAbc, keyShift);
  if (!vocalOctave) return abc;
  const lines = abc.split('\n');
  const firstVoice = lines.find(line => /^V:/.test(line.trimStart()));
  const vocalIds = vocalVoiceIds(abc);
  let vocal = !firstVoice || isScoreVocalVoice(firstVoice.trimStart(), vocalIds);
  let inBody = false;
  return lines.map(line => {
    const text = line.trimStart();
    if (/^[A-Za-z]:/.test(text)) {
      if (text.startsWith('V:') && inBody) vocal = isScoreVocalVoice(text, vocalIds);
      if (text.startsWith('K:')) inBody = true;
      return line;
    }
    return inBody && vocal ? shiftOctave(line, vocalOctave) : line;
  }).join('\n');
}

export function flashCoverDuration(abc: string, sourceSeconds: number): number {
  // Allow a short recording tail and bar rounding, even on long recordings.
  const tolerance = Math.min(6, Math.max(1, sourceSeconds * 0.03));
  try {
    const seconds = scoreBarClock(abc, true, { maxBars: 32768 }).at(-1)?.end;
    if (seconds && Number.isFinite(seconds) && seconds >= 0.08 && Math.abs(seconds - sourceSeconds) > tolerance) {
      return Math.min(seconds, 600);
    }
  } catch {
    // Flash also accepts scores without a timed Vocal part.
  }
  return Math.min(sourceSeconds, 600);
}

/** Header fields in the spelling used by Flash plans. */
export function flashScoreMetas(abc: string): { keyscale?: string; timesignature?: string; bpm?: number } {
  const key = /^K:[ \t]*([A-G])([#b]?)(m|min|minor|maj|major)?[ \t]*\r?$/m.exec(abc);
  const metre = /^M:[ \t]*(\d+)\/(\d+)[ \t]*\r?$/m.exec(abc);
  const tempo = /^Q:[ \t]*(\d+)\/(\d+)[ \t]*=[ \t]*(\d+(?:\.\d+)?)[ \t]*\r?$/m.exec(abc);
  const bpm = tempo ? Math.round(Number(tempo[3]) * 40 * Number(tempo[1]) / Number(tempo[2])) / 10 : 0;
  return {
    ...(key ? { keyscale: key[1] + key[2].replace('b', '♭') + (/^m(?:in(?:or)?)?$/.test(key[3] ?? '') ? ' minor' : ' major') } : {}),
    ...(metre && Number(metre[1]) > 0 && Number(metre[2]) > 0 ? { timesignature: metre[1] } : {}),
    ...(bpm >= 0.08 && bpm <= 300 ? { bpm } : {}),
  };
}
