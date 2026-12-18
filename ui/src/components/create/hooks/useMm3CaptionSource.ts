import { useCallback, useEffect, useState } from 'react';
import { useGlobalEvent } from '@/hooks/useGlobalEvent';
import {
  MM3_CAPTION_SOURCES_KEY,
  clearMm3CaptionSources,
  readMm3CaptionSources,
  resolveMm3Caption,
  type Mm3CaptionSourcesHandoff,
} from '@/utils/lyrics/mm3CaptionSource';
import { writeJson } from '@/utils/storage/storageJson';

/** MM3 caption source: songs sent from Lyric Studio carry the album's captioned
 *  tracks and the song's own caption in one localStorage key. */
export function useMm3CaptionSource(opts: {
  mm3Mode: boolean;
  caption: string;
  setCaption: (value: string) => void;
  bpm: number;
}) {
  const { mm3Mode, caption, setCaption, bpm } = opts;
  const [sources, setSources] = useState<Mm3CaptionSourcesHandoff | null>(() =>
    readMm3CaptionSources(),
  );
  useGlobalEvent('storage', (e) => {
    if (e.key === MM3_CAPTION_SOURCES_KEY) setSources(readMm3CaptionSources());
  });

  const sourcesActive = mm3Mode && !!sources && sources.tracks.length > 0;
  const resolved = sourcesActive
    ? resolveMm3Caption({ bpm, caption_mm3: sources!.customCaption }, sources!.tracks, sources!)
    : null;
  const locked = !!resolved && resolved.mode !== 'custom';

  // The resolved caption IS the caption: the request path sends `caption`
  // unchanged. Also re-runs when the tempo changes, since Automatic is a
  // function of it.
  const captionValue = locked ? resolved?.caption : undefined;
  useEffect(() => {
    if (captionValue !== undefined && captionValue !== caption) setCaption(captionValue);
  }, [captionValue, caption, setCaption]);

  const setMode = useCallback(
    (value: string) => {
      if (!sources) return;
      const next: Mm3CaptionSourcesHandoff =
        value === 'auto' || value === 'custom'
          ? { ...sources, mode: value, selectedTitle: undefined }
          : { ...sources, mode: 'track', selectedTitle: value.slice('track:'.length) };
      try {
        writeJson(MM3_CAPTION_SOURCES_KEY, next);
      } catch {
        /* ignore */
      }
      setSources(next);
      // Switching to Custom hands the box back with the song's own caption in it —
      // otherwise it would be left holding the dataset track's.
      if (next.mode === 'custom') setCaption(sources.customCaption);
    },
    [sources, setCaption],
  );

  const dismiss = useCallback(() => {
    clearMm3CaptionSources();
    setSources(null);
  }, []);

  return { sources, sourcesActive, resolved, locked, setMode, dismiss };
}
