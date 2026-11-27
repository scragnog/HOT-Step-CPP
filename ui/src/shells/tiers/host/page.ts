// The page root. What the concept puts on <html> and <body> (state classes such as running, kbnav, tier-morph and
// logs-open, the logs height, the tooltip and the drag image) goes here instead, so it stays inside the shell. It is
// also the page's scroller: the host locks the document's own scrolling. The importer points those call sites here
// (scripts/import-tiers.mjs, IMPORT.md).

/* while the page is not mounted, writes land on an element outside the document and do nothing */
const away = document.createElement('div');
export const tiersPage = (): HTMLElement => document.querySelector<HTMLElement>('.tiers-page') ?? away;

/** Holds the page's content at its height while the desk is laid out again, so the scroll position is not clamped
 *  meanwhile (the concept held <html>'s min-height; the scroller itself must keep its own height). */
export function holdHeight(on: boolean): void {
  const app = document.getElementById('app');
  if (app) app.style.minHeight = on ? app.offsetHeight + 'px' : '';
}
