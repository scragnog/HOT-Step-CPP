/**
 * Disguise Mode — Press X to swap all visible artist/album names and images
 * with convincing fakes. Completely invisible to observers.
 *
 * Display-only: sorting, filtering, API calls, and stored data are never affected.
 */
import { createContext, useContext } from 'react';

// ── Context type ──────────────────────────────────────────────────────────────
interface DisguiseModeContextValue {
  isDisguised: boolean;
  /** Map a real artist name to a fake one (passthrough when disguise is off) */
  disguiseArtist: (name: string) => string;
  /** Map a real album name to a fake one (passthrough when disguise is off) */
  disguiseAlbum: (name: string) => string;
  /** Swap an image URL for a fake band image (passthrough when disguise is off) */
  disguiseImageUrl: (realUrl: string | undefined, name: string) => string | undefined;
  /** Replace artist portion of "Artist - Title" format strings (passthrough when off) */
  disguiseTitle: (title: string) => string;
}

export const DisguiseModeContext = createContext<DisguiseModeContextValue>({
  isDisguised: false,
  disguiseArtist: (n) => n,
  disguiseAlbum: (n) => n,
  disguiseImageUrl: (u) => u,
  disguiseTitle: (t) => t,
});

export function useDisguiseMode(): DisguiseModeContextValue {
  return useContext(DisguiseModeContext);
}
