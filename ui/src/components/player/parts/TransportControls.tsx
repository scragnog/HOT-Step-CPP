// TransportControls.tsx — the centre cluster of the playbar: the playhead
// time, shuffle, previous, stop, play/pause, next, repeat, and the two
// presentation toggles (spectrum and disco).
//
// The audio element is the studio's; this cluster only asks it to do things, so
// it stays a pure set of buttons with no playback state of its own.
import React from 'react';
import {
  Activity,
  Pause,
  Play,
  Repeat,
  Repeat1,
  Shuffle,
  SkipBack,
  SkipForward,
  Square,
} from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { HintButton } from '@/components/shared/controls/HintButton';
import { formatTrackDuration } from '@/utils/format/trackDuration';
import { DiscoIcon } from '../DiscoIcon';

export interface TransportControlsProps {
  currentTime: number;
  duration: number;
  isPlaying: boolean;
  isShuffle: boolean;
  repeatMode: 'none' | 'all' | 'one';
  spectrumEnabled: boolean;
  discoMode: boolean;
  onTogglePlay: () => void;
  onStop: () => void;
  onNext: () => void;
  onPrevious: () => void;
  onToggleShuffle: () => void;
  onToggleRepeat: () => void;
  onToggleSpectrum: () => void;
  onToggleDisco: () => void;
}

export const TransportControls: React.FC<TransportControlsProps> = ({
  currentTime,
  duration,
  isPlaying,
  isShuffle,
  repeatMode,
  spectrumEnabled,
  discoMode,
  onTogglePlay,
  onStop,
  onNext,
  onPrevious,
  onToggleShuffle,
  onToggleRepeat,
  onToggleSpectrum,
  onToggleDisco,
}) => {
  const { t } = useTranslation();
  return (
    <div className="flex-1 flex items-center justify-center gap-3 min-[1024px]:max-w-[500px] min-[1024px]:mx-auto max-[1023px]:flex-1 max-[1023px]:min-w-0 max-[1023px]:gap-2">
      <span className="text-[10px] text-zinc-500 font-mono w-10 text-right flex-shrink-0">
        {formatTrackDuration(currentTime, '0:00')}
      </span>
      <HintButton
        label={t('player.shuffle')}
        info={t(
          'player.shuffleInfo',
          'Shuffles the play queue. Off: plays it in order. The queue order itself is not changed, only the order it is walked in.',
        )}
        onClick={onToggleShuffle}
        className={`p-1.5 rounded-lg transition-colors ${isShuffle ? 'text-pink-400' : 'text-zinc-500 hover:text-zinc-900 dark:hover:text-white'}`}
        ariaLabel={t('player.shuffle')}
      >
        <Shuffle size={16} />
      </HintButton>
      <HintButton
        label={t('player.previous', 'Previous track')}
        info={t(
          'player.previousInfo',
          'Plays the track before this one in the queue. At the start of the queue it goes to the last track.',
        )}
        onClick={onPrevious}
        className="p-1.5 rounded-lg text-zinc-600 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-white transition-colors"
        ariaLabel={t('player.previous', 'Previous track')}
      >
        <SkipBack size={18} />
      </HintButton>
      <HintButton
        label={t('player.stop')}
        info={t(
          'player.stopInfo',
          'Stops playback and returns the playhead to the start of the track. Pause keeps the position, this does not.',
        )}
        onClick={onStop}
        className="p-1.5 rounded-lg text-zinc-500 hover:text-red-400 hover:bg-red-500/10 transition-colors"
        ariaLabel={t('player.stop')}
      >
        <Square size={14} fill="currentColor" />
      </HintButton>
      <HintButton
        label={isPlaying ? t('player.pause', 'Pause') : t('player.play', 'Play')}
        info={
          isPlaying
            ? t(
                'player.pauseInfo',
                'Pauses where it is, so the playhead stays put. Space does the same anywhere that is not a text field.',
              )
            : t(
                'player.playInfo',
                'Plays from the playhead. Space does the same anywhere that is not a text field.',
              )
        }
        onClick={onTogglePlay}
        className="w-9 h-9 rounded-full bg-zinc-900 dark:bg-white flex items-center justify-center hover:scale-105 transition-transform shadow-md"
        ariaLabel={isPlaying ? t('player.pause', 'Pause') : t('player.play', 'Play')}
      >
        {isPlaying ? (
          <Pause size={18} className="text-white dark:text-black" fill="currentColor" />
        ) : (
          <Play size={18} className="text-white dark:text-black ml-0.5" fill="currentColor" />
        )}
      </HintButton>
      <HintButton
        label={t('player.next', 'Next track')}
        info={t(
          'player.nextInfo',
          'Plays the next track in the queue. At the end of the queue it wraps to the first track.',
        )}
        onClick={onNext}
        className="p-1.5 rounded-lg text-zinc-600 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-white transition-colors"
        ariaLabel={t('player.next', 'Next track')}
      >
        <SkipForward size={18} />
      </HintButton>
      <HintButton
        label={
          repeatMode === 'one'
            ? t('player.repeatOne')
            : repeatMode === 'all'
              ? t('player.repeatAll')
              : t('player.repeatOff')
        }
        info={t(
          'player.repeatInfo',
          'Cycles repeat off, all and one. All loops the queue; one loops the current track; off stops at the end of the queue.',
        )}
        onClick={onToggleRepeat}
        className={`p-1.5 rounded-lg transition-colors ${repeatMode !== 'none' ? 'text-pink-400' : 'text-zinc-500 hover:text-zinc-900 dark:hover:text-white'}`}
        ariaLabel={t('player.repeat', 'Repeat')}
      >
        {repeatMode === 'one' ? <Repeat1 size={16} /> : <Repeat size={16} />}
      </HintButton>
      <HintButton
        label={spectrumEnabled ? t('player.spectrumOn') : t('player.spectrumOff')}
        info={t(
          'player.spectrumInfo',
          'Draws a live frequency spectrum beside the player. It reads the same audio output, so it costs a little CPU while playing and nothing while paused.',
        )}
        onClick={onToggleSpectrum}
        className={`p-1.5 rounded-lg transition-colors max-[1023px]:hidden ${spectrumEnabled ? 'text-pink-400' : 'text-zinc-500 hover:text-zinc-900 dark:hover:text-white'}`}
        ariaLabel={t('player.spectrum', 'Spectrum')}
      >
        <Activity size={16} />
      </HintButton>
      <HintButton
        label={
          discoMode ? t('player.discoOn', 'Disco mode on') : t('player.discoOff', 'Disco mode off')
        }
        info={t(
          'player.discoInfo',
          'Tints the player with colours that follow the music. Presentation only: it changes nothing about the render or the audio.',
        )}
        onClick={onToggleDisco}
        className={`p-1.5 rounded-lg transition-colors max-[1023px]:hidden ${discoMode ? 'text-yellow-400 animate-pulse' : 'text-zinc-500 hover:text-yellow-400 hover:bg-yellow-500/5'}`}
        ariaLabel={t('player.disco', 'Disco mode')}
      >
        <DiscoIcon size={16} />
      </HintButton>
      <span className="text-[10px] text-zinc-500 font-mono w-10 flex-shrink-0">
        {formatTrackDuration(duration, '0:00')}
      </span>
    </div>
  );
};

