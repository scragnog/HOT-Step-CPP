// useSongView.ts — the derived view of the open project
//
// Four values are derived from the section rows on every render of the studio:
// the chosen sections, the head (the current full canvas), the section being
// auditioned, and the musical-order timeline. They are pure derivations, so
// they belong in one place rather than scattered through the container.
//
// The head's duration has one wrinkle worth keeping here: some songs (older
// repaint sections) were saved with duration 0. When the head is loaded in the
// play bar, trust the bar's real measured duration instead, so clip-point
// clamping and region math never collapse to the start of the song.
//
// Extracted from SongBuilder.tsx.

import { useMemo } from 'react';
import type { BuilderSection } from '@/services/api';
import { byText, byNumber } from '@/utils/sort';

export interface SongViewOptions {
  sections: BuilderSection[];
  /** Track currently in the global play bar, if any. */
  playingTrackId: string | null;
  /** The play bar's measured duration for that track. */
  playbarDuration: number;
}

export function useSongView({ sections, playingTrackId, playbarDuration }: SongViewOptions) {
  const chosenSections = useMemo(
    () => sections.filter((s) => s.chosen && s.status === 'chosen'),
    [sections],
  );

  const head = useMemo(() => {
    if (!chosenSections.length) return null;
    return chosenSections.reduce((a, b) => (a.created_at >= b.created_at ? a : b));
  }, [chosenSections]);

  const headSong = head?.chosen ?? null;
  const headDuration = Number(headSong?.duration) || 0;
  const headLoadedInBar = !!headSong && playingTrackId === headSong.id;
  const effHeadDuration =
    headDuration > 0
      ? headDuration
      : headLoadedInBar && playbarDuration > 0
        ? playbarDuration
        : headDuration;

  // The section currently being generated/auditioned (variants stream in while
  // 'generating', finalize at 'ready'). Either way it's the audition target.
  const activeSection = useMemo(
    () =>
      sections
        .filter((s) => s.status === 'generating' || s.status === 'ready')
        .sort(byText((x) => x.created_at, 'desc'))[0] ?? null,
    [sections],
  );

  // Timeline = chosen sections in musical (position) order
  const timeline = useMemo(
    () => chosenSections.slice().sort(byNumber((x) => x.position)),
    [chosenSections],
  );

  return { chosenSections, head, headSong, headDuration, effHeadDuration, activeSection, timeline };
}
