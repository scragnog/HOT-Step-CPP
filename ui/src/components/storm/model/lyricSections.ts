import { isPresent } from '@/utils/guards';

/** The lyric blocks the stream cycles through: split on `[header]` markers when
 *  there are any, else on blank lines, else the whole text is one block. */
export function parseLyricSections(lyrics: string): string[] {
  const byHeader = lyrics
    .split(/\n(?=\[)/)
    .map((s) => s.trim())
    .filter(isPresent);
  if (byHeader.length > 1) return byHeader;
  const byBlank = lyrics
    .split(/\n\n+/)
    .map((s) => s.trim())
    .filter(isPresent);
  if (byBlank.length > 1) return byBlank;
  return [lyrics.trim()].filter(isPresent);
}
