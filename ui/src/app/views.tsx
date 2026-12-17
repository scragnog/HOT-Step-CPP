// app/views.tsx — the lazily-loaded views App can render.
//
// Split out of `App.tsx`. These are whole views, reached by URL
// or by a tab and never shown together, so each is its own chunk: opening Create
// must not download the training studio, the MIDI roll, or Cover Studio's job
// machinery. Keeping the boundaries in one module means the shell
// only has to know the names, and a new view is one line here plus one branch
// there.
//
// The classic entry used to import all ten eagerly. `ClassicPage` already splits
// per page for shell skins; this is the same boundary for the classic shell.

import React from 'react';
import { Loader2 } from 'lucide-react';

// Dev-only kit pages stay out of the initial chunk; the lazy boundary doubles as
// their production removal point.
export const KitGallery = React.lazy(() =>
  import('../components/shared/kit/KitGallery').then((m) => ({ default: m.KitGallery })),
);

// The Build tab body drags in Cover Studio's Yue2 build modules (and abcjs via
// SectionPlayback), so it is a chunk of its own; the tab row stays eager.
export const CreateBuildTab = React.lazy(() =>
  import('../components/create/CreateBuildTab').then((m) => ({ default: m.CreateBuildTab })),
);

export const LyricStudioV2 = React.lazy(() =>
  import('../components/lyric-studio/LyricStudioV2').then((m) => ({ default: m.LyricStudioV2 })),
);
export const CoverStudio = React.lazy(() =>
  import('../components/cover-studio/CoverStudio').then((m) => ({ default: m.CoverStudio })),
);
export const StemStudio = React.lazy(() =>
  import('../components/stem-studio/StemStudio').then((m) => ({ default: m.StemStudio })),
);
export const StemBuilder = React.lazy(() =>
  import('../components/stem-builder/StemBuilder').then((m) => ({ default: m.StemBuilder })),
);
export const RepaintStudio = React.lazy(() =>
  import('../components/repaint-studio/RepaintStudio').then((m) => ({ default: m.RepaintStudio })),
);
export const SongBuilder = React.lazy(() =>
  import('../components/song-builder/SongBuilder').then((m) => ({ default: m.SongBuilder })),
);
export const StormPage = React.lazy(() =>
  import('../components/storm/StormPage').then((m) => ({ default: m.StormPage })),
);
export const MidiStudio = React.lazy(() =>
  import('../components/midi-studio/MidiStudio').then((m) => ({ default: m.MidiStudio })),
);
export const TrainingStudio = React.lazy(() =>
  import('../components/training-studio/TrainingStudio').then((m) => ({ default: m.TrainingStudio })),
);
export const CompareStudio = React.lazy(() =>
  import('../components/compare-studio/CompareStudio').then((m) => ({ default: m.CompareStudio })),
);

/** Shared fallback while a studio chunk arrives. The shell, sidebar and player
 *  stay mounted, so only the content area shows it. */
export const StudioLoading = () => (
  <div className="flex h-full min-h-[160px] w-full flex-1 items-center justify-center">
    <Loader2 className="w-6 h-6 text-zinc-500 animate-spin" />
  </div>
);
