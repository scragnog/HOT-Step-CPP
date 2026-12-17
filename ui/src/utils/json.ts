/**
 * json.ts — read JSON text with the failure answer given once.
 *
 * Payloads from SSE frames, files and columns are all text until parsed. Each
 * caller used to wrap `JSON.parse` in its own try/catch and choose the fallback
 * there; naming it here keeps the failure policy visible at the call site.
 */

/** Parse `raw` as JSON, returning `fallback` when the text is not valid JSON. */
export function parseJson<T>(raw: string, fallback: T): T {
  try {
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}
