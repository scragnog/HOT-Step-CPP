/**
 * keyScale.ts — canonical key spelling for generation requests.
 *
 * The engine's metadata FSM builds its keyscale vocabulary from
 * `modes[] = { "major", "minor" }` (engine/src/metadata-fsm.h) — 70 values, all
 * lower-case. "D Major" is OUT OF VOCABULARY, not merely untidy.
 *
 * This exists because the two Lyric Studio paths that send a generation to the
 * engine had already drifted: Send-to-Create normalised the casing inline while
 * the audio queue passed `gen.key` through raw. The dataset sidecars spell the
 * mode capitalised ("E Minor", "C# Major"), so 99.6% of stored generations
 * carry a capitalised mode and only one of the two paths was correcting it.
 * Both now call this.
 *
 * Server-side counterpart: `normalizeKeyScale` in
 * server/src/services/lireek/prompts.ts, which canonicalises on write.
 */
export function normalizeKeyScale(key?: string | null): string {
  const raw = String(key ?? '').trim();
  const m = raw.match(/^([A-Ga-g])\s*([#b♯♭])?\s+([Mm]ajor|[Mm]inor)$/);
  if (!m) return raw;
  return `${(m[1] ?? '').toUpperCase()}${m[2] ?? ''} ${(m[3] ?? '').toLowerCase()}`;
}

/** Dropdown values retain the established request spelling; labels use common key names. */
export const KEY_SIGNATURES = ['', ...['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'].flatMap(note => [`${note} major`, `${note} minor`])];

const FLATS: Record<string, string> = { 'C# major': 'Db major', 'D# major': 'Eb major', 'G# major': 'Ab major', 'A# major': 'Bb major', 'D# minor': 'Eb minor', 'A# minor': 'Bb minor' };
export function keyLabel(value: string): string { return FLATS[value] ?? value; }

/** Match flat or legacy sharp spellings without changing the stored request. */
export function keyOption(value: string): string {
  const normalized = normalizeKeyScale(value).replace(/♯/g, '#').replace(/♭/g, 'b');
  return KEY_SIGNATURES.find(key => key === normalized || keyLabel(key) === normalized) ?? normalized;
}
