// VariantSwitch.tsx — which render is playing: unmastered, no-adapter, or
// mastered. Each segment carries its own download, so the file grabbed is the
// one on screen rather than whatever the player happens to be holding.
//
// Hidden on mobile (space-constrained) and while an A/B comparison is running.
import React from 'react';
import { useTranslation } from 'react-i18next';
import type { Song } from '@/types';
import { VariantSegment } from './VariantSegment';

type PlaybackVariant = 'noadapter' | 'original' | 'mastered';

export interface VariantSwitchProps {
  song: Song;
  abMode: boolean;
  playMastered: boolean;
  playNoAdapter: boolean;
  onSetPlaybackVariant: (variant: PlaybackVariant) => void;
  onDownloadVariant?: (variant: PlaybackVariant) => void;
}

export const VariantSwitch: React.FC<VariantSwitchProps> = ({
  song,
  abMode,
  playMastered,
  playNoAdapter,
  onSetPlaybackVariant,
  onDownloadVariant,
}) => {
  const { t } = useTranslation();
  if (abMode || (!song.masteredAudioUrl && !song.noAdapterAudioUrl)) return null;

  return (
    <div className="flex rounded-lg overflow-hidden border border-zinc-300 dark:border-white/10 flex-shrink-0 max-[1023px]:hidden">
      {song.noAdapterAudioUrl && (
        <VariantSegment
          active={playNoAdapter}
          label={t('player.variantNoAdapter')}
          hint={t('player.variantNoAdapterHint')}
          downloadHint={t('player.variantDownloadHint', {
            version: t('player.variantNoAdapter'),
            defaultValue: `Download the ${t('player.variantNoAdapter')} version`,
          })}
          activeClass="bg-purple-500/15 text-purple-400 shadow-[0_0_8px_rgba(168,85,247,0.15)]"
          idleClass="bg-white dark:bg-zinc-900 text-zinc-500 hover:text-purple-400"
          onSelect={() => onSetPlaybackVariant('noadapter')}
          onDownload={onDownloadVariant && (() => onDownloadVariant('noadapter'))}
        />
      )}
      <VariantSegment
        active={!playMastered && !playNoAdapter}
        label={t('player.variantUnmastered')}
        hint={t('player.variantUnmasteredHint')}
        downloadHint={t('player.variantDownloadHint', {
          version: t('player.variantUnmastered'),
          defaultValue: `Download the ${t('player.variantUnmastered')} version`,
        })}
        activeClass="bg-zinc-200 dark:bg-zinc-700 text-zinc-900 dark:text-white"
        idleClass="bg-white dark:bg-zinc-900 text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300"
        onSelect={() => onSetPlaybackVariant('original')}
        onDownload={onDownloadVariant && (() => onDownloadVariant('original'))}
      />
      {song.masteredAudioUrl && (
        <VariantSegment
          active={playMastered}
          label={t('player.variantMastered')}
          hint={t('player.variantMasteredHint')}
          downloadHint={t('player.variantDownloadHint', {
            version: t('player.variantMastered'),
            defaultValue: `Download the ${t('player.variantMastered')} version`,
          })}
          activeClass="bg-amber-500/15 text-amber-400 shadow-[0_0_8px_rgba(245,158,11,0.15)]"
          idleClass="bg-white dark:bg-zinc-900 text-zinc-500 hover:text-amber-400"
          onSelect={() => onSetPlaybackVariant('mastered')}
          onDownload={onDownloadVariant && (() => onDownloadVariant('mastered'))}
        />
      )}
    </div>
  );
};

