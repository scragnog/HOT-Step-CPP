// Mm3CaptionField.tsx — the MiniMax-Music3 caption for one written song, plus
// WHERE it comes from.
//
// On MiniMax-Music3 the caption that renders is a choice. Rendering new lyrics
// under one of the artist's own training-track captions, verbatim, is a strong
// style prompt and tends to end naturally. The default is this song's own
// caption; a source track (by tempo, or a named one) is the opt-in.
//
// On ACE-Step none of this appears and the box behaves exactly as it always has.

import React from 'react';
import { useTranslation } from 'react-i18next';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import type { Generation } from '@/services/lireekApi';
import {
  pickNearestBpmTrack,
  resolveMm3Caption,
  type Mm3CaptionSelection,
  type Mm3SourceTrack,
} from '@/utils/lyrics/mm3CaptionSource';

export interface Mm3CaptionFieldProps {
  gen: Generation;
  mm3Mode: boolean;
  tracks: Mm3SourceTrack[];
  selection: Mm3CaptionSelection;
  onSelectionChange: (sel: Mm3CaptionSelection) => void;
  onSaveCustom: (value: string) => void;
}

export const Mm3CaptionField: React.FC<Mm3CaptionFieldProps> = ({
  gen,
  mm3Mode,
  tracks,
  selection,
  onSelectionChange,
  onSaveCustom,
}) => {
  const { t } = useTranslation();

  // An album with no captioned source tracks has only one thing to offer, so
  // the control collapses to a hint and the box stays editable.
  const hasTracks = mm3Mode && tracks.length > 0;
  const resolved = hasTracks
    ? resolveMm3Caption(gen, tracks, selection)
    : { caption: gen.caption_mm3 || '', mode: 'custom' as const, fromTitle: undefined };
  const readOnly = resolved.mode !== 'custom';
  const autoTrack = pickNearestBpmTrack(tracks, gen.bpm);

  const selectValue =
    resolved.mode === 'track' && resolved.fromTitle ? `track:${resolved.fromTitle}` : resolved.mode;

  const onSelect = (value: string) => {
    if (value === 'auto' || value === 'custom') onSelectionChange({ mode: value });
    else onSelectionChange({ mode: 'track', selectedTitle: value.slice('track:'.length) });
  };

  return (
    <div className="px-3 py-2 rounded-lg bg-white/5 border border-zinc-200 dark:border-white/5">
      <ParamLabel
        label={t('lyric.mm3CaptionLabel', 'MM3 Caption — MiniMax-Music3 Structured Caption')}
        info={t(
          'lyric.mm3CaptionLabelInfo',
          "MiniMax-Music3's three-heading Structured Caption, a different text from the ACE-Step/YuE2 caption above and generated separately. MM3 lands off-genre when handed the other caption instead, so this box is what an MM3 render actually reads.",
        )}
        className="text-[10px] text-zinc-500 uppercase tracking-wider"
        rootClassName="block mb-1"
      />

      {mm3Mode &&
        (hasTracks ? (
          <div className="flex items-center gap-2 mb-2">
            <ParamLabel
              label={t('lyric.mm3CaptionSource', 'Caption source')}
              info={t(
                'lyric.mm3CaptionSourceInfo',
                "Which MM3 caption conditions this song's render. Automatic uses the training dataset track nearest this song's BPM; picking a named track pins that track's caption instead; Custom uses this song's own MM3 caption below, editable directly.",
              )}
              className="text-[10px] text-zinc-500 uppercase tracking-wider"
              rootClassName="flex-shrink-0"
            />
            <StyledSelect
              accent="pink"
              value={selectValue}
              onChange={onSelect}
              options={[
                {
                  value: 'auto',
                  label:
                    t('lyric.mm3CaptionAuto', 'Automatic from dataset') +
                    (autoTrack
                      ? ` (${t('lyric.mm3CaptionNearestTempo', 'nearest tempo')}: ${autoTrack.title})`
                      : ''),
                },
                ...tracks.map((track) => ({
                  value: `track:${track.title}`,
                  label:
                    `${t('lyric.mm3CaptionTrack', 'Track')}: ${track.title}` +
                    (track.bpm ? ` · ${track.bpm} BPM` : ''),
                })),
                {
                  value: 'custom',
                  label: t('lyric.mm3CaptionCustom', "Custom (this song's own caption)"),
                },
              ]}
              className="flex-1 min-w-0"
            />
          </div>
        ) : (
          <p className="text-[10px] text-amber-400/70 mb-2">
            {t(
              'lyric.mm3CaptionNoTracks',
              'No source track on this album has an MM3 caption — using this song’s own caption.',
            )}
          </p>
        ))}

      {readOnly ? (
        <>
          <textarea
            key={`mm3-resolved-${gen.id}`}
            readOnly
            className="w-full bg-transparent text-xs font-mono text-zinc-500 dark:text-zinc-500 focus:outline-none border-b border-transparent resize-y cursor-default"
            rows={6}
            value={resolved.caption}
          />
          <p className="text-[10px] text-cyan-400/70 mt-1">
            {t('lyric.mm3CaptionFromTrack', 'From dataset track')}: {resolved.fromTitle}
          </p>
        </>
      ) : (
        <textarea
          key={`mm3-custom-${gen.id}`}
          className="w-full bg-transparent text-xs font-mono text-zinc-700 dark:text-zinc-300 focus:outline-none border-b border-transparent hover:border-white/20 focus:border-cyan-500/50 transition-colors resize-y"
          rows={gen.caption_mm3 ? 6 : 2}
          placeholder="None — written before this field existed, or the MM3 caption call failed. The MM3 backend will fall back to the caption above."
          defaultValue={gen.caption_mm3 || ''}
          onBlur={(e) => {
            if (e.target.value !== (gen.caption_mm3 || '')) onSaveCustom(e.target.value);
          }}
        />
      )}
    </div>
  );
};
