// audioFilename.ts: the on-disk name for a new library render.
import { randomUUID } from 'crypto';

const SLUG_MAX = 48;

/** ASCII slug of a title: accents folded, everything else non-alphanumeric to '-', capped. '' when nothing is left. */
export function titleSlug(title: string | null | undefined): string {
  return String(title ?? '')
    .normalize('NFKD').replace(/[\u0300-\u036f]/g, '')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .slice(0, SLUG_MAX)
    .replace(/^-+|-+$/g, '');
}

/** Song title from an explicit title, else the caption's first non-empty line (60 chars), else 'Untitled'. */
export function captionTitle(explicit: string | null | undefined, caption: string | null | undefined): string {
  const line = String(caption ?? '').split('\n').map(s => s.trim()).find(s => s.length > 0) || '';
  return explicit || line.substring(0, 60) || 'Untitled';
}

/**
 * `<title-slug>_<id>.<ext>`, or `<id>.<ext>` when the title has no usable
 * characters. The id keeps names unique; readers always go through the
 * stored URL, so old `<id>.<ext>` files keep working.
 */
export function libraryAudioFilename(title: string | null | undefined, ext: string, id: string = randomUUID()): string {
  const slug = titleSlug(title);
  const dotExt = ext.startsWith('.') ? ext : `.${ext}`;
  return slug ? `${slug}_${id}${dotExt}` : `${id}${dotExt}`;
}
