import { useCallback, useEffect, useMemo, type Dispatch, type SetStateAction } from 'react';
import { extractCaptionTags } from '@/utils/lyrics/captionTags';
import type { TrainingDatasetSummary } from '@/services/trainingApi';
import {
  readYue2CaptionSelection,
  resolveYue2Caption,
  writeYue2CaptionSelection,
  type Yue2CaptionSelection,
  type Yue2SourceTrack,
} from '@/utils/lyrics/yue2CaptionSource';

/** YuE2 caption picker: which training dataset caption conditions the render,
 *  plus the tag chips that edit the Custom caption. */
export function useYue2Caption(opts: {
  yue2Mode: boolean;
  ds: { datasetId: string; datasetName: string; tracks: Yue2SourceTrack[] };
  selection: Yue2CaptionSelection;
  setSelection: Dispatch<SetStateAction<Yue2CaptionSelection>>;
  datasetOptions: TrainingDatasetSummary[];
  caption: string;
  setCaption: (value: string) => void;
  bpm: number;
}) {
  const { yue2Mode, ds, selection, setSelection, datasetOptions, caption, setCaption, bpm } =
    opts;
  const tracks = ds.tracks;
  const captionTags = useMemo(() => extractCaptionTags(tracks), [tracks]);
  const tagSourceName =
    ds.datasetName ||
    (() => {
      const dataset = datasetOptions.find((d) => d.id === ds.datasetId);
      return dataset?.name || dataset?.albumName || dataset?.slug || ds.datasetId;
    })();
  const sourcesActive = yue2Mode && tracks.length > 0;
  const resolved = sourcesActive
    ? resolveYue2Caption(selection.customCaption ?? caption, bpm, tracks, selection)
    : null;
  const locked = !!resolved && resolved.mode !== 'custom';

  // Same contract as the MM3 effect: the resolved caption IS the caption, so
  // nothing on the request path needs to know a dataset track was picked.
  const captionValue = locked ? resolved?.caption : undefined;
  useEffect(() => {
    if (captionValue !== undefined && captionValue !== caption) setCaption(captionValue);
  }, [captionValue, caption, setCaption]);

  const setMode = useCallback(
    (value: string) => {
      const datasetId = ds.datasetId;
      if (!datasetId) return;
      const prev = readYue2CaptionSelection(datasetId);
      // Leaving Custom is the last moment the user's own caption is still in the
      // box, so that is where it has to be stashed.
      const customCaption = prev.mode === 'custom' ? caption : prev.customCaption;
      const next: Yue2CaptionSelection =
        value === 'auto'
          ? { mode: 'auto', customCaption }
          : value === 'custom'
            ? { mode: 'custom', customCaption }
            : { mode: 'track', selectedName: value.slice('track:'.length), customCaption };
      writeYue2CaptionSelection(datasetId, next);
      setSelection(next);
      if (next.mode === 'custom') setCaption(customCaption ?? '');
    },
    [ds.datasetId, caption, setCaption, setSelection],
  );

  const customTagCaption = locked ? (selection.customCaption ?? '') : caption;
  const captionTagIndex = (parts: string[], phrase: string) =>
    parts.findIndex(
      (part, index) =>
        index % 2 === 0 && part.trim().toLocaleLowerCase() === phrase.toLocaleLowerCase(),
    );
  const hasCaptionTag = (phrase: string) =>
    captionTagIndex(customTagCaption.split(/([,.])/), phrase) >= 0;
  const toggleCaptionTag = (phrase: string) => {
    const parts = customTagCaption.split(/([,.])/);
    const index = captionTagIndex(parts, phrase);
    let next: string;
    if (index >= 0) {
      parts[index] = '';
      if (index + 1 < parts.length) parts[index + 1] = '';
      else if (index > 0) parts[index - 1] = '';
      next = parts
        .join('')
        .trim()
        .replace(/[,.]+$/, '')
        .trim();
    } else {
      const base = customTagCaption.trim().replace(/[,.]\s*$/, '');
      next = base ? `${base}, ${phrase}` : phrase;
    }
    if (resolved?.mode !== 'custom') setMode('custom');
    setCaption(next);
  };

  return {
    tracks,
    captionTags,
    tagSourceName,
    sourcesActive,
    resolved,
    locked,
    setMode,
    hasCaptionTag,
    toggleCaptionTag,
  };
}
