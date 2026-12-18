// settingsKeys.ts — the env keys the Settings UI treats specially: the ones
// that only take effect after a server restart. The list mirrors the server's
// own, because the server is what refuses to apply them until it restarts. Split
// out of SettingsPrimitives.tsx so that file exports components only
// (react-refresh/only-export-components).
//
// Secret keys need no list here: each one is rendered as an `EnvPasswordRow`,
// which is what masks it.

/** Restart-required keys set (mirrors server) */
export const RESTART_KEYS = new Set([
  'ACESTEPCPP_MODELS',
  'ACESTEPCPP_ADAPTERS',
  'ACESTEPCPP_PORT',
  'ACESTEPCPP_HOST',
  'SERVER_PORT',
  'DATA_DIR',
]);

