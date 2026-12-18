// navStore.ts — the app's one navigator, importable from any component.
//
// A hook cannot share React state by itself: `useState` inside a hook is
// per-component, so importing a `useViewRouting()` in two places would give two
// independent routers that disagree about the view. That is why the router used
// to exist once, in the shell, and reach everything else as props — a studio
// rendered from the view registry got none, and one caller faked navigation by
// pushing history and dispatching a synthetic `popstate`, which every other
// view's popstate handler also received.
//
// The state lives in this store instead, so `useAppNav()` works anywhere with
// no provider and no prop threading, and `navigateTo` can be called from plain
// modules too (`useAppNav.getState().navigateTo(...)`).

import { create } from 'zustand';
import { writeString } from '@/utils/storage/storageJson';
import { deepLinkKeyFor, urlForView, viewFromUrl } from './viewRoutes';

export interface AppNavState {
  /** The view on screen now. */
  activeView: string;
  /** Go to a view: carry this view's deep link along and push the target URL. */
  navigateTo: (view: string) => void;
  /** Re-derive the view after a browser back/forward. */
  syncFromUrl: () => void;
}

const initialView = (): string => (typeof window === 'undefined' ? 'create' : viewFromUrl());

export const useAppNav = create<AppNavState>((set, get) => ({
  activeView: initialView(),

  navigateTo: (view) => {
    if (typeof window === 'undefined') return;
    const { activeView } = get();
    // Leaving a deep-linked studio remembers where the user was in it. The key
    // comes from the route table, so a route owns its storage and nothing else
    // has to know the name.
    const deepLinkKey = deepLinkKeyFor(activeView);
    if (deepLinkKey && view !== activeView) {
      writeString(deepLinkKey, window.location.pathname);
    }
    set({ activeView: view });
    const url = urlForView(view);
    if (window.location.pathname !== url) {
      window.history.pushState(null, '', url);
    }
  },

  syncFromUrl: () => {
    if (typeof window === 'undefined') return;
    set({ activeView: viewFromUrl() });
  },
}));
