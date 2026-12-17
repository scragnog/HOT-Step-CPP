// viewRoutes.ts — the one place every top-level route is defined.
//
// The table below answers all three questions the shell asks — which view is
// this URL, which URL is this view, and does this view have a deep URL worth
// restoring — so adding a route is one line here and nothing else: no parallel
// if-chain, no second copy of the storage keys, key names never spelled out by
// a caller again.

import { readStringOrNull } from '@/utils/storage/storageJson';

export interface ViewRoute {
  /** Identity used for `activeView` and `navigateTo(view)`. */
  view: string;
  /** Top-level path. Anything below it (artist/album/tab, dataset/phase) is
   *  part of the same view; those segments are parsed by the studio itself. */
  url: string;
  /** localStorage key holding this view's last deep URL. Absent = the view has
   *  no per-view position to remember. */
  deepLinkKey?: string;
}

/** Every top-level route, in match order. `create` is the fallback for `/`. */
export const VIEW_ROUTES: readonly ViewRoute[] = [
  { view: 'insta-gen', url: '/insta-gen' },
  { view: 'lyric-studio', url: '/lyric-studio', deepLinkKey: 'hs-lastLyricStudioUrl' },
  { view: 'cover-studio', url: '/cover-studio' },
  { view: 'stem-studio', url: '/stem-studio' },
  { view: 'stem-builder', url: '/stem-builder' },
  { view: 'song-builder', url: '/song-builder' },
  { view: 'storm', url: '/storm' },
  { view: 'midi-studio', url: '/midi-studio' },
  { view: 'training-studio', url: '/training-studio', deepLinkKey: 'hs-lastTrainingStudioUrl' },
  { view: 'compare-studio', url: '/compare' },
  { view: 'repaint', url: '/repaint' },
  { view: 'library', url: '/library' },
  { view: 'settings', url: '/settings' },
  { view: 'kit', url: '/kit' }, // dev-only UI kit gallery
  { view: 'create', url: '/' },
];

const routeForView = (view: string): ViewRoute | undefined =>
  VIEW_ROUTES.find((r) => r.view === view);

/** Derive top-level view from the browser URL */
export function viewFromUrl(path = window.location.pathname): string {
  return VIEW_ROUTES.find((r) => r.url !== '/' && path.startsWith(r.url))?.view ?? 'create';
}

/** The view's deep URL if it saved one — but only when that URL still belongs
 *  to this view. A stale or hand-written value under the key would otherwise
 *  push a URL for a different studio while the shell shows this one, and a
 *  reload would land in the wrong view. */
function savedDeepUrl(key: string, view: string): string | null {
  const saved = readStringOrNull(key);
  return saved && viewFromUrl(saved) === view ? saved : null;
}

/** Map view names to URL paths */
export function urlForView(view: string): string {
  const route = routeForView(view);
  if (!route) return '/';
  if (!route.deepLinkKey) return route.url;
  return savedDeepUrl(route.deepLinkKey, view) ?? route.url;
}

/** Where `navigateTo` should store the view it is leaving, if anywhere. */
export function deepLinkKeyFor(view: string): string | undefined {
  return routeForView(view)?.deepLinkKey;
}
