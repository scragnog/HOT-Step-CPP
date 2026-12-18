// jsonColumn.ts — reading a JSON text column (or a JSON sidecar) without
// letting one bad value take an endpoint down.
//
// SQLite keeps tags, generation params, candidate ids and friends as TEXT, and
// anything that writes them — an import, an older build, a hand-edited
// database — can leave a value that is not JSON at all. `JSON.parse` throws on
// those, so one corrupt row used to 500 the entire list it appeared in, and a
// song whose tags were unreadable could not be edited at all: the update landed
// and then the response building threw.
//
// Every reader wants the same answer instead: the fallback, with the row still
// served. Keeping that policy in one place is what stops the next reader from
// spelling it differently.

/** The parsed value, or `fallback` when the text is absent, empty or not JSON. */
export function parseJsonValue<T>(raw: unknown, fallback: T): T {
  if (typeof raw !== 'string' || raw.trim() === '') return fallback;
  try {
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

/** A JSON object column, or `{}`. An array or a scalar is not an object here:
 *  the callers read named fields off the result. */
export function parseJsonObject(raw: unknown): Record<string, unknown> {
  const value = parseJsonValue<unknown>(raw, {});
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : {};
}

/** A JSON array column, or `[]`. */
export function parseJsonArray<T = unknown>(raw: unknown): T[] {
  const value = parseJsonValue<unknown>(raw, []);
  return Array.isArray(value) ? (value as T[]) : [];
}

/** A bounded integer from a query string.
 *
 *  `parseInt` alone cannot do this job: `?limit=-1` reached SQLite as `LIMIT -1`,
 *  which means "no limit", so a caller could ask for the whole library with a
 *  value the endpoint documents as a cap. Non-numeric input falls back; a
 *  usable number is clamped into `[min, max]`. */
export function clampQueryInt(raw: unknown, fallback: number, min: number, max: number): number {
  const n = typeof raw === 'string' ? parseInt(raw, 10) : Number(raw);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(Math.max(Math.trunc(n), min), max);
}

/** A numeric filter from the query string. Absent or empty means "no filter"
 *  (`undefined`); a value that is not an integer comes back as `NaN`, which the
 *  caller rejects with a 400.
 *
 *  `parseInt('abc')` is NaN, and NaN binds as NULL, so an unreadable filter
 *  silently returned every row — the opposite of what the caller asked for. */
export function optionalQueryInt(raw: unknown): number | undefined {
  if (raw === undefined || raw === null) return undefined;
  if (typeof raw === 'string' && raw.trim() === '') return undefined;
  const n = Number(raw);
  return Number.isInteger(n) ? n : Number.NaN;
}
