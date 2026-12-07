// audioFilename.ts: the on-disk name for a new library render.
import { randomUUID } from 'crypto';

const SLUG_MAX = 48;

const fold = (s: string): string => s
  .normalize('NFKD').replace(/[\u0300-\u036f]/g, '')
  .toLowerCase()
  .replace(/[^a-z0-9]+/g, '-')
  .replace(/^-+|-+$/g, '');

/**
 * ASCII slug of a title: accents folded, everything else non-alphanumeric to
 * '-', capped at SLUG_MAX. A trailing `(\u2026)` group, which is how takes and
 * tracks are numbered (`(take 2)`, `(1.2)`), keeps its room inside the cap so
 * a long title cannot cut it off. '' when nothing is left.
 */
export function titleSlug(title: string | null | undefined): string {
  // Titles come from requests with no length limit: find the group with a
  // linear scan (no backtracking regex) and fold only a bounded prefix.
  const t = String(title ?? '').trimEnd();
  const open = t.endsWith(')') ? t.lastIndexOf('(') : -1;
  const inner = open >= 0 ? t.slice(open + 1, -1) : '';
  const grouped = open >= 0 && !inner.includes(')');
  const tail = grouped ? fold(inner.slice(0, SLUG_MAX)).slice(0, SLUG_MAX / 2).replace(/-+$/, '') : '';
  const head = fold((grouped ? t.slice(0, open) : t).slice(0, SLUG_MAX * 4));
  if (!tail) return head.slice(0, SLUG_MAX).replace(/-+$/, '');
  const kept = head.slice(0, SLUG_MAX - tail.length - 1).replace(/-+$/, '');
  return kept ? `${kept}-${tail}` : tail;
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
