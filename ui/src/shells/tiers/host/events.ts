// The listeners the page's features add on document and window when they load. Standalone, the page owned the
// document; here it shares it with the host and any classic page shown beside it. So each listener hears only events
// from inside the page (or from the document itself: a key with nothing focused, window focus, storage), and all of
// them are attached while the page is mounted and removed when it unmounts. The importer routes the features'
// module-level addEventListener calls here (scripts/import-tiers.mjs).

import { tiersPage } from './page.ts';

type Opts = boolean | AddEventListenerOptions | undefined;
const all: [EventTarget, string, EventListener, Opts][] = [];
let mounted = false;

const capture = (o: Opts) => (typeof o === 'boolean' ? o : !!o?.capture);
/** Whether an event comes from the page, or from the document or window themselves. */
export function fromPage(e: Event): boolean {
  const t = e.target;
  if (!(t instanceof Node)) return true;
  return t === document || t === document.documentElement || t === document.body || tiersPage().contains(t);
}

export function tiersListen<K extends keyof DocumentEventMap>(target: Document | HTMLElement, type: K, fn: (e: DocumentEventMap[K]) => unknown, o?: Opts): void;
export function tiersListen<K extends keyof WindowEventMap>(target: Window, type: K, fn: (e: WindowEventMap[K]) => unknown, o?: Opts): void;
export function tiersListen(target: EventTarget, type: string, fn: (e: Event) => unknown, o?: Opts): void;
export function tiersListen(target: EventTarget, type: string, fn: (e: never) => unknown, o?: Opts): void {
  let opts = o, hears = fromPage;
  /* a window or document scroll listener meant the document's scroll: it is the page's now, and an element's scroll
     reaches window and document only in the capture phase */
  if (type === 'scroll' && !capture(o)) {
    opts = { ...(typeof o === 'object' ? o : {}), capture: true };
    hears = e => e.target === tiersPage() || e.target === document;
  }
  const h: EventListener = e => { if (hears(e)) (fn as (e: Event) => unknown)(e); };
  all.push([target, type, h, opts]);
  if (mounted) target.addEventListener(type, h, opts);
}

/** Attaches every listener while the page is mounted, and removes them when it unmounts. */
export function mountListeners(on: boolean): void {
  if (on === mounted) return;
  mounted = on;
  for (const [t, type, h, o] of all) (on ? t.addEventListener : t.removeEventListener).call(t, type, h, o);
}
