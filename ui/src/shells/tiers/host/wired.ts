// What this shell has wired to the real server. The importer routes the engine panel's cards and the Modules panel
// through these (scripts/import-tiers.mjs), so what is not wired is not offered. Grow them with each slice.

/** The engines whose request has been checked against the server's. */
export const WIRED_ENGINES: readonly string[] = ['ace', 'minimax-m3', 'sa3', 'heartmula'];
/** Modules awaiting their YuE2 integration: Continue, score and the build session. */
export const HIDDEN_MODULES: ReadonlySet<string> = new Set(['cont', 'score', 'build']);
