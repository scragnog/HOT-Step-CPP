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
