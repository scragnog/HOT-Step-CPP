import { z } from 'zod';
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
