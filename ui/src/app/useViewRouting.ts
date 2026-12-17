// useViewRouting.ts — what the shell reads: the current view, the navigator, and
// the one place that listens for browser back/forward.
//
// The state itself is `app/navStore.ts`, so any component can call
// `useAppNav()` directly instead of receiving these two through props. This
// hook stays for the shell, which also owns the history listener.

import { useGlobalEvent } from '@/hooks/useGlobalEvent';
import { useAppNav } from './navStore';

export function useViewRouting(): {
  activeView: string;
  /** Go to a view and push its URL; remembers the current deep link first. */
  navigateTo: (view: string) => void;
} {
  const activeView = useAppNav((s) => s.activeView);
  const navigateTo = useAppNav((s) => s.navigateTo);

  // Handle browser back/forward
  useGlobalEvent('popstate', () => useAppNav.getState().syncFromUrl());

  return { activeView, navigateTo };
}
