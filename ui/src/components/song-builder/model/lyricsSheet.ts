// Pure lyric-sheet assembly for Song Builder.
//
// The sheet is what the engine is fed for the next section: the chosen
// sections' tags and lyrics in musical order, with the pending section at the
// end (append) or at the start (prepend). No React, store or DOM here — the
// studio passes the values in, so the formatting is testable on its own.

import type { BuilderDirection } from '@/services/api';
import { isPresent } from '@/utils/guards';

export interface SheetSection {
  label: string;
  lyrics: string;
}

/** Format one section's contribution to the cumulative lyric sheet. */
export function fmtBlock(label: string, lyrics: string): string {
  const body = (lyrics || '').trim();
  const tag = label ? `[${label}]` : '';
  if (!body) return tag; // instrumental / structural section → just the tag
  return tag ? `${tag}\n${body}` : body;
}

/** The whole sheet: the timeline's blocks plus the section about to be built. */
export function cumulativeLyricSheet(
  timeline: readonly SheetSection[],
  direction: BuilderDirection,
  label: string,
  lyrics: string,
): string {
  // Use the per-section lyric the user entered/edited (NOT the chosen song's
  // lyrics, which holds the full cumulative sheet fed at that step and would
  // double-count). Editing a section's lyrics here is what flows forward.
  const blocks = timeline.map((s) => fmtBlock(s.label, s.lyrics));
  const pending = fmtBlock(label, lyrics);
  const all = direction === 'prepend' ? [pending, ...blocks] : [...blocks, pending];
  return all.filter(isPresent).join('\n\n') || '[Instrumental]';
}
