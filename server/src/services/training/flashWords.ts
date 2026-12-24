import fs from 'node:fs/promises';
import path from 'node:path';
import type { FlashWords } from '../../contracts/flashTraining.js';
import { runOnGpuLane } from '../generation/gpuLane.js';
import { normalizeLanguage } from '../languageCodes.js';
import { findWhisperModel, isWhisperAvailable, transcribeWithWhisper } from '../whisperTranscribe.js';

// whisper.cpp v1.8.4, g_lang. Flash plans can name languages outside the dataset picker.
const languages = new Set((
  'en zh de es ru ko fr ja pt tr pl ca nl ar sv it id hi fi vi he uk el ms cs ro da hu ta no th ur hr bg lt la mi ml cy sk te fa lv bn ' +
  'sr az sl kn et mk br eu is hy ne mn bs kk sq sw gl mr pa si km sn yo so af oc ka be tg sd gu am yi lo uz fo ht ps tk nn mt sa lb my ' +
  'bo tl mg as tt haw ln ha ba jw su yue'
).split(' '));

function words(text: string): string[] {
  return text.toLowerCase().replace(/\[[^\]]*\]|\([^)]*\)/g, ' ').replace(/’/g, "'")
    .match(/[\p{L}\p{N}]+(?:'[\p{L}\p{N}]+)?/gu) ?? [];
}

/** Count matches along the minimum-edit alignment. On a tie take the diagonal, then a deletion,
 *  then an insertion. Extra words affect alignment but never subtract from the number heard right. */
export function countFlashWords(lyrics: string, transcript: string): FlashWords {
  const reference = words(lyrics), heard = words(transcript);
  const total = reference.length;
  if (!total) return 'instrumental';
  // Keep a runaway transcript from tying up the server.
  if (total * heard.length > 10_000_000) return 'unclear';
  const row = () => ({ cost: new Uint32Array(heard.length + 1), right: new Uint32Array(heard.length + 1),
    missing: new Uint32Array(heard.length + 1) });
  let prev = row(), next = row();
  for (let j = 0; j <= heard.length; j++) prev.cost[j] = j;
  for (let i = 1; i <= total; i++) {
    next.cost[0] = next.missing[0] = i;
    for (let j = 1; j <= heard.length; j++) {
      const same = reference[i - 1] === heard[j - 1];
      const diagonal = prev.cost[j - 1] + Number(!same);
      const remove = prev.cost[j] + 1, insert = next.cost[j - 1] + 1;
      const cost = next.cost[j] = Math.min(diagonal, remove, insert);
      if (cost === diagonal) {
        next.right[j] = prev.right[j - 1] + Number(same);
        next.missing[j] = prev.missing[j - 1];
      } else if (cost === remove) {
        next.right[j] = prev.right[j];
        next.missing[j] = prev.missing[j] + 1;
      } else {
        next.right[j] = next.right[j - 1];
        next.missing[j] = next.missing[j - 1];
      }
    }
    [prev, next] = [next, prev];
  }
  return prev.missing[heard.length] > total / 2 ? 'unclear' : { right: prev.right[heard.length], total };
}

/** A failed word check leaves the score mark alone. Only an explicit cancellation interrupts the job. */
export async function checkFlashWords(file: string, temp: string, lyrics: string, language: string | undefined,
  signal: AbortSignal): Promise<FlashWords> {
  try {
    signal.throwIfAborted();
    if (!words(lyrics).length) return 'instrumental';
    const first = language?.split(',')[0].trim().toLowerCase() || 'auto';
    const code = normalizeLanguage(first, first);
    if (code !== 'auto' && !languages.has(code)) return 'language';
    const model = findWhisperModel(undefined, { quiet: true });
    if (!model) return 'no-model';
    const name = path.basename(model);
    if ((/\.en[.-]/i.test(name) && code !== 'en') || (code === 'yue' && !/large-v3/i.test(name))) return 'language';
    if (!isWhisperAvailable()) return 'no-cli';

    // Whisper writes and deletes <wav>.json, which holds the score and seed on a saved preview.
    const input = path.join(temp, path.basename(file));
    if (input !== file) await fs.copyFile(file, input);
    const result = await runOnGpuLane(() => transcribeWithWhisper(input, '', { model: name, language: code, signal }),
      { label: 'flash word check', signal });
    signal.throwIfAborted();
    return result ? countFlashWords(lyrics, result.segments.map(s => s.text).join(' ')) : 'failed';
  } catch {
    signal.throwIfAborted();
    return 'failed';
  }
}
