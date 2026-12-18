// useSongBuilderDraft.ts — the Song Builder composer's draft state
//
// Everything the studio holds before a section exists lives here: the
// new-project form (title, style, auto BPM/key/time signature), the composer
// (direction, label, lyrics, length, overlap, clip point, seed, mastering
// preview) and the values derived from them (the cumulative lyric sheet, the
// bars↔seconds estimate, the sung-line count). The pure maths behind those
// derived values sits in `model/` (`lyricsSheet.ts`, `sectionLength.ts`).
//
// SongBuilder keeps only what is not part of the draft: project selection,
// generation tracking and the per-section lyric editor.
//
// The hook returns the plain state names, so the studio destructures them and
// its JSX reads `nextLabel`, `setNextLabel` and friends unchanged. That is the
// point of the shape: splitting the state must not rename anything in the
// markup, or the split stops being a split and becomes a rewrite.
//
// Three resets are adjustments during render rather than effects, because each
// derives one piece of state from another and must not reach a layout pass
// first:
//   • the open project re-seeds the new-project form (its style, no title),
//   • the head's presence fixes the only valid direction (`append` once a
//     section is chosen, `first` before that),
//   • a new head or direction clears the clip point (stored with the key it
//     belongs to) and the structural seed, which only mean something against
//     the previous head.
//

import { useCallback, useMemo, useState } from 'react';
import type { BuilderDirection, BuilderSection } from '@/services/api';
import { cumulativeLyricSheet } from './model/lyricsSheet';
import { barsToSeconds, snapBars, sungLineCount } from './model/sectionLength';

export interface SongBuilderDraftOptions {
  /** Project tempo; 0 when the project has no real BPM yet. */
  bpm: number;
  /** Beats per bar, from the project's time signature. */
  beatsPerBar: number;
  /** Id of the chosen head (the song so far), or null before the first pick. */
  headId: string | null;
  /** Whether a head exists. Without one, `first` is the only valid direction. */
  hasHeadSong: boolean;
  /** Chosen sections in musical order — the blocks preceding the new one. */
  timeline: BuilderSection[];
  /** The open project, and the style the new-project form is seeded from. */
  projectId: string | null;
  projectStyle: string;
}

export function useSongBuilderDraft({
  bpm,
  beatsPerBar,
  headId,
  hasHeadSong,
  timeline,
  projectId,
  projectStyle,
}: SongBuilderDraftOptions) {
  // ── New-project form ──
  const [newTitle, setNewTitle] = useState('');
  const [newStyle, setNewStyle] = useState('');
  const [newBpm, setNewBpm] = useState(0); // 0 = Auto
  const [newKey, setNewKey] = useState(''); // '' = Auto
  const [newTimeSig, setNewTimeSig] = useState(''); // '' = Auto

  // ── Composer (the next section to generate) ──
  // Section length: 'bars' (derived from BPM) or 'seconds' (manual). Bars mode
  // only applies when the project has a real BPM; otherwise we fall back to secs.
  const [lengthMode, setLengthMode] = useState<'bars' | 'seconds'>('bars');
  const [nextBars, setNextBars] = useState(8);
  const [direction, setDirection] = useState<BuilderDirection>('first');
  const [nextLabel, setNextLabel] = useState('Intro');
  const [nextLyrics, setNextLyrics] = useState('');
  const [nextLength, setNextLength] = useState(30);
  // How many seconds of the existing audio the extension overwrites at the
  // seam. The overwritten zone is regenerated as a transition, so the prior
  // section's clean resolution (or song-start, for prepend) is replaced by a
  // continuation. 0 = pure append/prepend (preserve everything, hard seam).
  const [transitionOverlap, setTransitionOverlap] = useState(4);
  // Structural seed: bias this section toward an earlier section's harmonic
  // shape (e.g. repeat a chorus's chords with new lyrics). null = free.
  const [seedSectionId, setSeedSectionId] = useState<string | null>(null);
  const [seedStrength, setSeedStrength] = useState(0.4);
  // Off by default: intermediate sections skip the mastering/PP chain entirely
  // and only run it on the finished track. Opt in for a per-section preview.
  const [previewMastering, setPreviewMastering] = useState(false);

  // Opening or creating a project re-seeds the new-project form from it: the
  // style is copied so the next project starts from the one on screen, and the
  // title is cleared so a half-typed name cannot be submitted against it.
  const [seenProjectId, setSeenProjectId] = useState(projectId);
  if (projectId !== seenProjectId) {
    setSeenProjectId(projectId);
    if (projectId) {
      setNewTitle('');
      setNewStyle(projectStyle);
    }
  }

  // When no head exists, the only valid direction is 'first'. Render-time
  // adjustment on the head's presence: the render that first has one switches
  // to append, and losing it falls back to first.
  const [directionHeaded, setDirectionHeaded] = useState(hasHeadSong);
  if (hasHeadSong !== directionHeaded) {
    setDirectionHeaded(hasHeadSong);
    setDirection(hasHeadSong ? 'append' : 'first');
  }

  // A clip point is only meaningful against the current head + direction, so it
  // is stored with the key it was captured against: changing either drops the
  // point in the same render, and a stale point never reaches a layout pass.
  const clipKey = `${headId ?? ''}|${direction}`;
  const [clip, setClip] = useState<{ key: string; point: number | null }>({
    key: clipKey,
    point: null,
  });
  if (clip.key !== clipKey) {
    setClip({ key: clipKey, point: null });
    setSeedSectionId(null);
  }
  const clipPoint = clip.point;
  // The point only ever moves through the rendered controls, never through a
  // callback or an effect, so its setter is deliberately a fresh closure: a
  // stable one would need `useCallback` over state that resets itself here.
  const setClipPoint = (point: number | null) => setClip((previous) => ({ ...previous, point }));

  // ── Derived from the draft ──
  const cumulativeLyrics = useMemo(
    () => cumulativeLyricSheet(timeline, direction, nextLabel, nextLyrics),
    [timeline, direction, nextLabel, nextLyrics],
  );

  const barsSeconds = useMemo(
    () => barsToSeconds(nextBars, beatsPerBar, bpm),
    [nextBars, beatsPerBar, bpm],
  );

  const lyricLineCount = useMemo(() => sungLineCount(nextLyrics), [nextLyrics]);

  const estimateBarsFromLyrics = useCallback(() => {
    // Rough heuristic: ~2 bars per sung line (typical verse density), snapped
    // to a common bar count. A starting point — the user adjusts from there.
    setNextBars(snapBars(Math.max(2, Math.round(lyricLineCount * 2))));
    setLengthMode('bars');
  }, [lyricLineCount]);

  return {
    newTitle,
    setNewTitle,
    newStyle,
    setNewStyle,
    newBpm,
    setNewBpm,
    newKey,
    setNewKey,
    newTimeSig,
    setNewTimeSig,
    lengthMode,
    setLengthMode,
    nextBars,
    setNextBars,
    direction,
    setDirection,
    nextLabel,
    setNextLabel,
    nextLyrics,
    setNextLyrics,
    nextLength,
    setNextLength,
    transitionOverlap,
    setTransitionOverlap,
    clipPoint,
    setClipPoint,
    seedSectionId,
    setSeedSectionId,
    seedStrength,
    setSeedStrength,
    previewMastering,
    setPreviewMastering,
    cumulativeLyrics,
    barsSeconds,
    lyricLineCount,
    estimateBarsFromLyrics,
  };
}
