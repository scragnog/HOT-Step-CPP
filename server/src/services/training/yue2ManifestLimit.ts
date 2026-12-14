// Server JSON parsing and serialization are bounded separately from the engine.
export const YUE2_MANIFEST_MAX_BYTES = 256 * 1024 * 1024;
export const YUE2_MANIFEST_LIMIT_ERROR = 'YuE2 manifest exceeds 256 MiB; split the dataset.';

export function assertYue2ManifestSize(bytes: number): void {
  if (bytes > YUE2_MANIFEST_MAX_BYTES) throw new Error(YUE2_MANIFEST_LIMIT_ERROR);
}

export function serializeYue2Manifest(value: unknown): string {
  let text: string;
  try { text = JSON.stringify(value); }
  catch (error) {
    if (error instanceof RangeError) throw new Error(YUE2_MANIFEST_LIMIT_ERROR);
    throw error;
  }
  assertYue2ManifestSize(Buffer.byteLength(text, 'utf8'));
  return text;
}
