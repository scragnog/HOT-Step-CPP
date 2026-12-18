import { readAppSettings } from '@/app/appSettings';
/**
 * generationTimer.ts — the generation timeout setting.
 *
 * The C++ engine runs one generation at a time (single GPU), so jobs submitted
 * while another is running sit in the server queue as `status: 'pending'`. The
 * elapsed clock and the timeout both have to measure REAL generation time, not
 * the time spent waiting in that queue, otherwise a deep queue makes later jobs
 * show inflated timers and trip the timeout before they ever start.
 *
 * The intent queue's `follow()` loop owns that clock: it runs on the server
 * regardless of whether any browser is polling, counts only once a job leaves
 * 'pending', and reports the result as `elapsedSeconds`, which the store
 * projects onto each row. A client-side timer cannot do it — a job that starts
 * and finishes between two polls is never observed as running — so this module
 * only supplies the timeout the server enforces.
 */

/** Read the generation timeout (minutes) from localStorage settings.
 *  Mirrors SettingsPanel's clamp/default (30 min, [10, 360]).
 *
 *  The upper bound must stay >= the largest option SettingsPanel offers, or a
 *  saved value above it is silently discarded and the user drops back to 30
 *  (issue #107 — the old [10, 120] range made 120 both the maximum the UI
 *  offered and the ceiling the server clamped to, so the setting could never
 *  buy more than two hours). */
const TIMEOUT_MIN_MINUTES = 10;
const TIMEOUT_MAX_MINUTES = 360;

export function getGenerationTimeoutMinutes(): number {
  const val = readAppSettings().generationTimeoutMinutes;
  if (typeof val === 'number' && val >= TIMEOUT_MIN_MINUTES && val <= TIMEOUT_MAX_MINUTES)
    return val;
  return 30;
}
