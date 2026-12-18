// promptOverrides.ts — the editable system prompts, read at request time.
//
// Lyric Studio's "Edit System Prompts" panel writes `prompt_<name>` into the
// settings table (routes/lireek.ts). This module is what makes that edit reach
// the pipeline: each call site asks for the effective prompt instead of
// importing the constant, so a saved override wins and an empty one falls back
// to prompts.ts. The read happens per request, so a save takes effect on the
// next generation without a restart.
//
// Scope: the in-app pipeline only. The MCP server shares prompts.ts (the text),
// not this reader, so it keeps the shipped defaults — there is no settings
// table behind a stdio client.

import * as db from '../../db/lireekDb.js';
import { isDbInitialized } from '../../db/database.js';
import {
  GENERATION_SYSTEM_PROMPT,
  SONG_METADATA_SYSTEM_PROMPT,
  REFINEMENT_SYSTEM_PROMPT,
  PROFILE_PROMPT_1,
  PROFILE_PROMPT_2,
  PROFILE_PROMPT_3,
} from './prompts.js';

/** What routes/lireek.ts joins the three profiler prompts with before showing
 *  them as one editable text; the split below is its inverse. */
export const PROFILE_PROMPT_SEPARATOR = '\n\n---\n\n';

/** A saved prompt, or null when none was saved (or it was cleared to blanks).
 *  No database means no settings table, so the shipped prompt is used: the
 *  pipeline is exercised without one by its own tests and by CLI callers. */
function custom(name: string): string | null {
  if (!isDbInitialized()) return null;
  const value = db.getSetting(`prompt_${name}`);
  return value.trim() ? value : null;
}

export function generationSystemPrompt(): string {
  return custom('generation_system') ?? GENERATION_SYSTEM_PROMPT;
}

export function metadataSystemPrompt(): string {
  return custom('metadata_system') ?? SONG_METADATA_SYSTEM_PROMPT;
}

export function refineSystemPrompt(): string {
  return custom('refine_system') ?? REFINEMENT_SYSTEM_PROMPT;
}

/**
 * The profiler is three calls; the editor shows them as one text joined with
 * the separator. A custom text that splits into three parts feeds one call
 * each; a single block is the user's one instruction set and goes to all three,
 * because re-splitting an edit into roles we invented would be a guess.
 *
 * Pure, so the split is testable without a database.
 */
export function splitProfilePrompt(customText: string | null): [string, string, string] {
  const defaults: [string, string, string] = [PROFILE_PROMPT_1, PROFILE_PROMPT_2, PROFILE_PROMPT_3];
  if (!customText || !customText.trim()) return defaults;
  const parts = customText
    .split(PROFILE_PROMPT_SEPARATOR)
    .map((part) => part.trim())
    .filter(Boolean);
  if (parts.length >= 3) return [parts[0], parts[1], parts[2]];
  return [customText, customText, customText];
}

export function profileSystemPrompts(): [string, string, string] {
  return splitProfilePrompt(custom('profile_system'));
}
