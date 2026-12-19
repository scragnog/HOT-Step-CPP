// A Flash song's music tokens, kept beside its audio as `<stem>.flash-codes.json`
// (a JSON array, 0..32767 at 25 per second). YuE2 renders the same song from
// them (codec_ids). Songs from before the engine reported them have none.
import fs from 'node:fs';
import path from 'node:path';
import { config } from '../../../config.js';
import { getDb } from '../../../db/database.js';

export const FLASH_CODES_EXT = '.flash-codes.json';

export function flashCodesPath(audioUrl: string): string {
  return path.join(config.data.audioDir, path.basename(audioUrl).replace(/\.[^.]+$/, '') + FLASH_CODES_EXT);
}

export function validFlashCodes(codes: unknown): codes is number[] {
  return Array.isArray(codes) && codes.length > 0
    && codes.every(code => Number.isInteger(code) && code >= 0 && code < 32768);
}

/** The codes of a Flash song the user owns. Throws a message for the user. */
export function readFlashCodes(songId: string, userId: string): number[] {
  const song = getDb().prepare('SELECT audio_url, backend FROM songs WHERE id = ? AND user_id = ?')
    .get(songId, userId) as { audio_url: string | null; backend: string | null } | undefined;
  if (!song?.audio_url || song.backend !== 'flash') throw new Error('The Flash song for these codes is gone.');
  let codes: unknown;
  try {
    codes = JSON.parse(fs.readFileSync(flashCodesPath(song.audio_url), 'utf8'));
  } catch {
    throw new Error('This Flash song has no saved music codes.');
  }
  if (!validFlashCodes(codes)) throw new Error('The saved Flash music codes are damaged.');
  return codes;
}
