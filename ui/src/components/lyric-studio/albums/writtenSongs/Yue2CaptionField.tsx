// Yue2CaptionField.tsx — the ACE-Step caption box, plus a source picker when
// YuE2 is the active backend.
//
// It sits on THIS box and not on the MM3 one because YuE2 renders from this
// caption — MM3's three-heading Structured Caption is a different text for a
// different model. Same control, different home.
//
// The choice is stored per song AND per dataset (see writeYue2SongSelection):
// the caption list belongs to one training dataset, so a track title chosen
// under one album means nothing under another's.
//
// The default is Automatic when the album's preset names a YuE2 adapter — a
// caption the adapter was actually trained on is what lands in the album's
// character — and Custom on a base-model render, which has no adapter to be
// in distribution for. This song's own caption is always the opt-in, and it
// is never altered by the choice — the picker only decides which text
// conditions the render.
//
// On any other backend this renders exactly the box that was there before.

import React, { useCallback, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import type { Generation } from '@/services/lireekApi';
import {
  pickNearestBpmTrack,
  readYue2SongSelection,
  resolveYue2Caption,
  writeYue2SongSelection,
  yue2TrackBpm,
  hasStoredYue2SongSelection,
  hasStoredYue2CaptionSelection,
  type Yue2CaptionSelection,
  type Yue2SourceTrack,
} from '@/utils/lyrics/yue2CaptionSource';

export interface Yue2CaptionFieldProps {
  gen: Generation;
  yue2Mode: boolean;
  datasetId: string;
  datasetName: string;
  /** Whether the album's preset names a YuE2 adapter — decides the default
   *  mode when nothing has been stored for this song yet. */
  hasAdapter: boolean;
  tracks: Yue2SourceTrack[];
  onSave: (value: string) => void;
}

export const Yue2CaptionField: React.FC<Yue2CaptionFieldProps> = ({
  gen,
  yue2Mode,
  datasetId,
  datasetName,
  hasAdapter,
  tracks,
  onSave,
}) => {
  const { t } = useTranslation();
  // Nothing stored anywhere for this song or this dataset: fall back to a
  // default that depends on whether the album has an adapter, rather than
  // readYue2SongSelection's own default (Automatic whenever a dataset is
  // linked, adapter or not — right for Create, wrong for a base-model album).
  const resolveSel = useCallback((): Yue2CaptionSelection => {
    if (!datasetId) return { mode: 'custom' };
    if (hasStoredYue2SongSelection(datasetId, gen.id) || hasStoredYue2CaptionSelection(datasetId)) {
      return readYue2SongSelection(datasetId, gen.id);
    }
    return hasAdapter ? { mode: 'auto' } : { mode: 'custom' };
  }, [datasetId, gen.id, hasAdapter]);
  const [sel, setSel] = useState<Yue2CaptionSelection>(resolveSel);
  // Lazy init: the state holds resolveSel itself, not its result.
  const [selFrom, setSelFrom] = useState(() => resolveSel);
  if (selFrom !== resolveSel) {
    setSelFrom(() => resolveSel);
    setSel(resolveSel());
  }

  const hasTracks = yue2Mode && !!datasetId && tracks.length > 0;
  const resolved = hasTracks
    ? resolveYue2Caption(gen.caption || '', gen.bpm, tracks, sel)
    : { caption: gen.caption || '', mode: 'custom' as const, fromName: undefined };
  const readOnly = resolved.mode !== 'custom';
  const autoTrack = pickNearestBpmTrack(tracks, gen.bpm);

  const selectValue =
    resolved.mode === 'track' && resolved.fromName ? `track:${resolved.fromName}` : resolved.mode;

  const onSelect = (value: string) => {
    const next: Yue2CaptionSelection =
      value === 'auto' || value === 'custom'
        ? { mode: value }
        : { mode: 'track', selectedName: value.slice('track:'.length) };
    writeYue2SongSelection(datasetId, gen.id, next);
    setSel(next);
  };

  return (
    <div className="px-3 py-2 rounded-lg bg-white/5 border border-zinc-200 dark:border-white/5">
      <ParamLabel
        label={t('lyric.yue2CaptionLabel', 'Caption — ACE-Step')}
        info={t(
          'lyric.yue2CaptionLabelInfo',
          'The caption box that ACE-Step and YuE2 both render from. Edit it directly, or on YuE2, with a source picker below, let a training-track caption take over instead.',
        )}
        className="text-[10px] text-zinc-500 uppercase tracking-wider"
        rootClassName="block mb-1"
      />

      {hasTracks && (
        <div className="flex items-center gap-2 mb-2">
          <ParamLabel
            label={
              t('lyric.yue2CaptionSource', 'Caption source') +
              (datasetName ? ` · ${datasetName}` : '')
            }
            info={t(
              'lyric.yue2CaptionSourceInfo',
              "Which caption text conditions a YuE2 render for this song. Automatic uses the training dataset track nearest this song's BPM; picking a named track pins that track's caption instead; Custom uses this song's own caption below, editable directly.",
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
                  t('lyric.yue2CaptionAuto', 'Automatic from dataset') +
                  (autoTrack
                    ? ` (${t('lyric.yue2CaptionNearestTempo', 'nearest tempo')}: ${autoTrack.name})`
                    : ''),
              },
              ...tracks.map((track) => ({
                value: `track:${track.name}`,
                label:
                  `${t('lyric.yue2CaptionTrack', 'Track')}: ${track.name}` +
                  (yue2TrackBpm(track) ? ` · ${yue2TrackBpm(track)} BPM` : ''),
              })),
              {
                value: 'custom',
                label: t('lyric.yue2CaptionCustom', "Custom (this song's own caption)"),
              },
            ]}
            className="flex-1 min-w-0"
          />
        </div>
      )}

      {readOnly ? (
        <>
          <textarea
            key={`yue2-resolved-${gen.id}`}
            readOnly
            rows={4}
            className="w-full bg-transparent text-sm font-mono text-zinc-500 dark:text-zinc-500 focus:outline-none border-b border-transparent resize-y cursor-default"
            value={resolved.caption}
          />
          <p className="text-[10px] text-cyan-400/70 mt-1">
            {t('lyric.yue2CaptionFromTrack', 'From dataset track')}: {resolved.fromName}
          </p>
        </>
      ) : (
        <textarea
          key={`yue2-custom-${gen.id}`}
          className="w-full bg-transparent text-sm text-zinc-700 dark:text-zinc-300 focus:outline-none border-b border-transparent hover:border-white/20 focus:border-pink-500/50 transition-colors resize-none"
          rows={2}
          defaultValue={gen.caption || ''}
          onBlur={(e) => {
            if (e.target.value !== (gen.caption || '')) onSave(e.target.value);
          }}
        />
      )}
    </div>
  );
};
