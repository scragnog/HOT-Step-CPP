import { useTranslation } from 'react-i18next';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { pickNearestBpmTrack } from '@/utils/lyrics/mm3CaptionSource';
import type { useMm3CaptionSource } from '../hooks/useMm3CaptionSource';

/** MM3 only, and only for a song sent here from Lyric Studio: which caption
 *  renders. Reusing a training track's own Structured Caption verbatim is what
 *  reliably lands in the artist's style and reaches a natural ending, so it is
 *  the default and this song's own caption is the opt-in. */
export function Mm3CaptionSection({
  source,
  bpm,
}: {
  source: ReturnType<typeof useMm3CaptionSource>;
  bpm: number;
}) {
  const { t } = useTranslation();
  if (!source.sourcesActive || !source.resolved) return null;
  const { resolved, sources, locked, setMode, dismiss } = source;
  return (
    <div className="pt-2 space-y-1">
      <div className="flex items-center justify-between">
        <ParamLabel
          label={t('createPanel.mm3CaptionSource', 'Caption source')}
          className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
          info={t(
            'createPanel.mm3CaptionSourceInfo',
            "Chooses which caption this song actually sends to MiniMax-Music3. Automatic from dataset picks the album track whose BPM is closest to this song's, and uses that track's own Structured Caption verbatim. A named Track locks in that specific track's caption instead. Custom uses this song's own caption, editable in the Style Description box above.",
          )}
        />
        <button
          onClick={dismiss}
          data-tooltip={t(
            'createPanel.mm3CaptionSourceDismissHint',
            'Stop using the album’s captions for this panel',
          )}
          className="text-[10px] text-zinc-500 hover:text-zinc-300 transition-colors px-1"
        >
          {t('createPanel.mm3CaptionSourceDismiss', 'Dismiss')}
        </button>
      </div>
      <StyledSelect
        accent="pink"
        size="sm"
        className="w-full"
        value={
          resolved.mode === 'track' && resolved.fromTitle
            ? `track:${resolved.fromTitle}`
            : resolved.mode
        }
        onChange={setMode}
        options={[
          {
            value: 'auto',
            label: `${t('createPanel.mm3CaptionAuto', 'Automatic from dataset')}${(() => {
              const auto = pickNearestBpmTrack(sources!.tracks, bpm);
              return auto
                ? ` (${t('createPanel.mm3CaptionNearestTempo', 'nearest tempo')}: ${auto.title})`
                : '';
            })()}`,
          },
          ...sources!.tracks.map((track) => ({
            value: `track:${track.title}`,
            label: `${t('createPanel.mm3CaptionTrack', 'Track')}: ${track.title}${track.bpm ? ` · ${track.bpm} BPM` : ''}`,
          })),
          {
            value: 'custom',
            label: t('createPanel.mm3CaptionCustom', "Custom (this song's own caption)"),
          },
        ]}
      />
      {locked && (
        <p className="text-[10px] text-cyan-400/70">
          {t('createPanel.mm3CaptionFromTrack', 'From dataset track')}: {resolved.fromTitle}
        </p>
      )}
    </div>
  );
}
