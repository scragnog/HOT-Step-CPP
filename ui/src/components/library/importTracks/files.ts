// files.ts — which files an import will take, and what happens to the rest.
//
// Split out of `ImportTracksModal.tsx`: the extension list has to agree with the
// server's IMPORT_EXTENSIONS, and the dedupe rule ("same name and size twice is
// the same file picked twice") is a decision, not markup. Both are callable from
// a test here.

/** Mirrors IMPORT_EXTENSIONS in server/src/services/library/importTrack.ts —
 *  the server is the authority and re-checks every upload. */
export const ACCEPTED_EXTENSIONS = [
  '.wav',
  '.mp3',
  '.flac',
  '.m4a',
  '.mp4',
  '.aac',
  '.ogg',
  '.opus',
  '.webm',
  '.aiff',
  '.aif',
];

function hasAcceptedExtension(name: string): boolean {
  const dot = name.lastIndexOf('.');
  return dot >= 0 && ACCEPTED_EXTENSIONS.includes(name.slice(dot).toLowerCase());
}

/**
 * Add a pick (or a drop) to what is already queued: unknown types are dropped
 * and counted, so the caller can say how many were skipped; a file already in
 * the list is the same file, not a second copy.
 */
export function mergePickedFiles(
  prev: File[],
  incoming: FileList | File[] | null,
): { files: File[]; rejected: number } {
  if (!incoming) return { files: prev, rejected: 0 };
  const all = Array.from(incoming);
  const picked = all.filter((f) => hasAcceptedExtension(f.name));
  const seen = new Set(prev.map((f) => `${f.name}:${f.size}`));
  return {
    files: [...prev, ...picked.filter((f) => !seen.has(`${f.name}:${f.size}`))],
    rejected: all.length - picked.length,
  };
}
