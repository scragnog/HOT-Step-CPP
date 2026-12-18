import React from 'react';
import { expandWildcards } from '@/utils/wildcardUtils';
import { parseLyricSections } from '../model/lyricSections';
import type { LyricsMode } from '../model/liveControlsTypes';
import type { StormStreamAudio } from '../liveControlsContext';

export function useStormLiveVerse(opts: {
  sa: StormStreamAudio;
  lyrics: string;
  lyricsMode: LyricsMode;
  streamSeed: number;
  playing: number;
}) {
  const { sa, lyrics, lyricsMode, streamSeed, playing } = opts;
  // ── Verse cycling (auto-send on slot advance) ─────────────────────────────
  // The cycle effect is the only reader: it advances the index the next slot
  // should use and nothing renders it, so a ref avoids a re-render per slot.
  const lyricSectionIdxRef = React.useRef(0);
  const lyricSections = React.useMemo(() => parseLyricSections(lyrics), [lyrics]);
  const prevPlayingForCycle = React.useRef(0);

  React.useEffect(() => {
    if (!sa.isPlaying || lyricsMode === 'loop' || lyricSections.length <= 1) return;
    if (playing <= prevPlayingForCycle.current) return;
    prevPlayingForCycle.current = playing;
    let nextIdx: number;
    if (lyricsMode === 'cycle') {
      nextIdx = (lyricSectionIdxRef.current + 1) % lyricSections.length;
    } else {
      const options = lyricSections
        .map((_, i) => i)
        .filter((i) => i !== lyricSectionIdxRef.current);
      nextIdx = options[Math.floor(Math.random() * options.length)] ?? 0;
    }
    lyricSectionIdxRef.current = nextIdx;
    sa.sendControl(
      'lyrics',
      expandWildcards(lyricSections[nextIdx], streamSeed ^ (playing || 0), playing || 0),
    );
  }, [lyricSections, lyricsMode, playing, sa, streamSeed]);

  // A stop or new lyrics restart the verse rotation. Refs only, so neither
  // re-renders the panel.
  React.useEffect(() => {
    if (!sa.isPlaying) {
      lyricSectionIdxRef.current = 0;
      prevPlayingForCycle.current = 0;
    }
  }, [sa.isPlaying]);
  React.useEffect(() => {
    lyricSectionIdxRef.current = 0;
  }, [lyrics]);
}
