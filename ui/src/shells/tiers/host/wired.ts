// What this shell has wired to the real server. The importer routes the engine panel's cards and the Modules panel
// through these (scripts/import-tiers.mjs), so what is not wired is not offered. Grow them with each slice.

/** The engines whose request has been checked against the server's. */
export const WIRED_ENGINES: readonly string[] = ['ace', 'minimax-m3'];
/** Modules whose service is still the simulated one: reference tracks (Timbre), the recording (Continue), the score and
 *  the build session (YuE2). */
export const HIDDEN_MODULES: ReadonlySet<string> = new Set(['timbre', 'cont', 'score', 'build']);
