// GlobalBanners.tsx — the shell's banner row.
//
// Split out of `App.tsx` together with the dialog stack, the pattern
// `ServerOverlays.tsx` already uses: the shell keeps the frame and passes the
// two navigation callbacks the parameter bar raises. Each banner below renders
// nothing when it has nothing to say, so the row is one component to the shell.

import React from 'react';
import { GlobalParamBar } from '@/components/global-bar/GlobalParamBar';
import { NoModelsBanner } from '@/components/shared/feedback/NoModelsBanner';
import { RestoredQueueBanner } from '@/components/shared/feedback/RestoredQueueBanner';
import { AudioQueueMigrationBanner } from '@/components/shared/feedback/AudioQueueMigrationBanner';

export const GlobalBanners: React.FC<{
  onOpenMobileNav: () => void;
  onOpenMobilePlaylist: () => void;
}> = ({ onOpenMobileNav, onOpenMobilePlaylist }) => (
  <>
    {/* Full width, above everything. The mobile compact row (hamburger +
        Settings) lives inside GlobalParamBar so both desktop and mobile bars
        share the same backdrop and z-level. */}
    <GlobalParamBar
      onOpenMobileNav={onOpenMobileNav}
      onOpenMobilePlaylist={onOpenMobilePlaylist}
    />

    {/* Asks before running a generation queue restored from a previous
        session, rather than starting it unattended (issue #100). Renders
        nothing when there is nothing waiting. */}
    <NoModelsBanner />
    <RestoredQueueBanner />
    <AudioQueueMigrationBanner />
  </>
);
