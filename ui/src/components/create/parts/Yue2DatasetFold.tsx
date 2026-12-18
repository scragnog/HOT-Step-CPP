import { useTranslation } from 'react-i18next';
import { Fold } from '@/components/shared/controls/Fold';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { pickNearestBpmTrack as pickNearestYue2Track, yue2TrackBpm } from '@/utils/lyrics/yue2CaptionSource';
import type { useYue2Dataset } from '../hooks/useYue2Dataset';
import type { useYue2Caption } from '../hooks/useYue2Caption';

type Props = {
  dataset: ReturnType<typeof useYue2Dataset>;
  caption: ReturnType<typeof useYue2Caption>;
  bpm: number;
};

/** YuE2 dataset, caption source and tag chips, folded under the Style
 *  Description (ContentSection's afterStyle slot). */
export function Yue2DatasetFold({ dataset, caption, bpm }: Props) {
  const { t } = useTranslation();
  if (!dataset.blockVisible) return null;
  const {
    datasetChoice,
    setDatasetPick,
    datasetOptions,
    sourceError,
    sourcePending,
    adapterPath,
    ds,
  } = dataset;
  const {
    sourcesActive,
    resolved,
    tracks,
    captionTags,
    tagSourceName,
    setMode,
    hasCaptionTag,
    toggleCaptionTag,
    locked,
  } = caption;

  return (
    <Fold
      title={t('createPanel.yue2DatasetCaptionOptions', 'Dataset Caption Options')}
      storageKey="hs-create-fold-datasetCaption"
      defaultOpen
    >
      <div className="space-y-1">
        <ParamLabel
          label={t('createPanel.yue2Dataset', 'Dataset')}
          className="text-xs font-medium text-zinc-500 uppercase tracking-wider block"
          info={t(
            'createPanel.yue2DatasetInfo',
            "Picks which training dataset's captions the Caption source picker below offers. Defaults to the dataset the active YuE2 adapter was trained on. None turns the picker off and leaves the caption box as plain free text.",
          )}
        />
        <StyledSelect
          value={datasetChoice}
          onChange={setDatasetPick}
          accent="pink"
          size="sm"
          placeholder={t('createPanel.yue2DatasetNone', 'None')}
          options={[
            { value: '', label: t('createPanel.yue2DatasetNone', 'None') },
            ...datasetOptions.map((d) => ({
              value: d.id,
              label: d.name || d.albumName || d.slug,
              hint: d.slug,
            })),
          ]}
        />

        {!!sourceError && !sourcePending && (
          <p className="text-[11px] text-red-400">
            {t('createPanel.yue2SourceError', 'Could not load the dataset captions: {{error}}', {
              error: sourceError,
            })}
          </p>
        )}

        {!!adapterPath && !ds.datasetId && !sourcePending && !sourceError && (
          <p className="text-[11px] text-zinc-500">
            {t('createPanel.yue2NoLinkedCaptions', 'This adapter has no linked training captions.')}
          </p>
        )}

        {sourcesActive && resolved && (
          <>
            <ParamLabel
              label={t('createPanel.yue2CaptionSource', 'Caption source')}
              className="text-xs font-medium text-zinc-500 uppercase tracking-wider block pt-1"
              info={t(
                'createPanel.yue2CaptionSourceInfo',
                "Chooses which caption this song actually sends to YuE2. Custom uses the caption typed in the Style Description box above. Automatic from dataset picks the dataset track whose BPM is closest to this song's and uses that track's own caption. A named Track locks in that specific track's caption instead — every dataset caption is one the adapter actually trained on, so picking one steers towards that track rather than the album's average.",
              )}
            />
            <StyledSelect
              accent="pink"
              size="sm"
              className="w-full"
              value={
                resolved.mode === 'track' && resolved.fromName
                  ? `track:${resolved.fromName}`
                  : resolved.mode
              }
              onChange={setMode}
              options={[
                {
                  value: 'custom',
                  label: t('createPanel.yue2CaptionCustom', 'Custom (the caption above)'),
                },
                {
                  value: 'auto',
                  label: `${t('createPanel.yue2CaptionAuto', 'Automatic from dataset')}${(() => {
                    const auto = pickNearestYue2Track(tracks, bpm);
                    return auto
                      ? ` (${t('createPanel.yue2CaptionNearestTempo', 'nearest tempo')}: ${auto.name})`
                      : '';
                  })()}`,
                },
                ...tracks.map((track) => ({
                  value: `track:${track.name}`,
                  label: `${t('createPanel.yue2CaptionTrack', 'Track')}: ${track.name}${yue2TrackBpm(track) ? ` · ${yue2TrackBpm(track)} BPM` : ''}`,
                })),
              ]}
            />
            {!sourcePending && captionTags.length > 0 && (
              <div className="space-y-1.5 pt-1">
                <ParamLabel
                  label={t('createPanel.yue2TagsFrom', {
                    source: tagSourceName,
                    defaultValue: 'Tags from {{source}}',
                  })}
                  className="text-xs font-medium text-zinc-500 uppercase tracking-wider block"
                  info={t(
                    'createPanel.yue2TagsInfo',
                    'These phrases come from the selected training dataset. Click a tag to add it to your Custom caption; click it again to remove it.',
                  )}
                />
                <div className="flex flex-wrap gap-1.5 max-h-[7.75rem] overflow-y-auto pr-1">
                  {captionTags.map((phrase) => {
                    const selected = hasCaptionTag(phrase);
                    return (
                      <button
                        key={phrase.toLocaleLowerCase()}
                        type="button"
                        aria-pressed={selected}
                        onClick={() => toggleCaptionTag(phrase)}
                        className={`rounded-full border px-2.5 py-1 text-[11px] transition-colors ${
                          selected
                            ? 'border-pink-400/60 bg-pink-500/20 text-pink-200'
                            : 'border-pink-500/25 bg-pink-500/5 text-zinc-400 hover:border-pink-400/50 hover:text-pink-200'
                        }`}
                      >
                        {phrase}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
            {locked && (
              <p className="text-[10px] text-emerald-400/70">
                {t('createPanel.yue2CaptionFromTrack', 'From dataset track')}: {resolved.fromName}
              </p>
            )}
          </>
        )}
      </div>
    </Fold>
  );
}
