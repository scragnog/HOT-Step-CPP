// SelfContainedItems.tsx — the actions SongActionsMenu implements itself:
// Export Params, Word Placement, Retranscribe, .LRC, Cover Art and A/B pins.

import React from 'react';
import { useTranslation } from 'react-i18next';
import {
  Upload,
  AudioLines,
  Mic2,
  FileText,
  Image,
  ArrowLeftRight,
  Loader2,
} from 'lucide-react';
import type { Song } from '@/types';
import { songToTrack } from '@/stores/playbackStore';
import { setTrackA, setTrackB } from '@/stores/abCompareStore';
import { downloadLyricsLrc } from '@/utils/audio/downloadTrack';
import { exportParams } from './ownedActions';
import { Divider, Item } from './menuChrome';

interface SelfContainedItemsProps {
  song: Song;
  transcribing: boolean;
  hasSyncedLyrics: boolean;
  onEditWordPlacement: () => void;
  onRetranscribe: () => void;
  /** Opens the cover-art prompt; supplied by the menu so this file stays inside shared/. */
  onOpenCoverArt: () => void;
  abTrackAId: string | undefined;
  abTrackBId: string | undefined;
  act: (fn: () => void) => void;
}

export const SelfContainedItems: React.FC<SelfContainedItemsProps> = ({
  song,
  transcribing,
  hasSyncedLyrics,
  onEditWordPlacement,
  onRetranscribe,
  onOpenCoverArt,
  abTrackAId,
  abTrackBId,
  act,
}) => {
  const { t } = useTranslation();
  return (
    <>
      <Divider />
      <Item
        icon={<Upload size={14} />}
        label={t('library.exportParams')}
        onClick={() => act(() => exportParams(song))}
      />
      <Item
        icon={<AudioLines size={14} />}
        label={t('songActions.editWordPlacement', 'Edit Word Placement')}
        onClick={() => {
          onEditWordPlacement();
        }}
        title={t(
          'songActions.editWordPlacementHint',
          'Opens the lyric editor for this track: one chip per word, draggable, retypeable and checkable by ear. It starts on the track’s word timings, on its .lrc line timings split into words when it has none, or — when nothing is timed yet — on a retranscription, which keeps your lyrics and takes only the timing from the audio. Opening it also puts the track in the player, paused.',
        )}
        tone="text-indigo-400 hover:bg-indigo-500/10"
      />
      <Item
        icon={transcribing ? <Loader2 size={14} className="animate-spin" /> : <Mic2 size={14} />}
        label={
          transcribing
            ? t('songActions.retranscribing', 'Transcribing lyrics...')
            : t('songActions.retranscribe', 'Retranscribe Lyrics')
        }
        onClick={() =>
          act(() => {
            onRetranscribe();
          })
        }
        disabled={transcribing}
        title={
          transcribing
            ? 'Whisper is running on this track. The toast reports when it finishes.'
            : 'Creates the word-level timings the lyric editor needs. Enable Whisper Lyrics before a render to get them automatically, or run this on a track that already exists. Once the timings are written, Edit appears in the Lyrics strip so they can be placed by hand.'
        }
        tone="text-sky-400 hover:bg-sky-500/10"
      />
      {hasSyncedLyrics && (
        <Item
          icon={<FileText size={14} />}
          label={t('songActions.downloadLrc', 'Download .LRC')}
          onClick={() =>
            act(() => {
              void downloadLyricsLrc(song);
            })
          }
          title={t(
            'songActions.downloadLrcHint',
            'Synced lyrics with timestamps — for external players, DAWs and datasets',
          )}
          tone="text-emerald-400 hover:bg-emerald-500/10"
        />
      )}
      <Item
        icon={<Image size={14} />}
        label={
          song.coverUrl
            ? t('songActions.regenerateCoverArt', 'Regenerate Cover Art')
            : t('songActions.generateCoverArt', 'Generate Cover Art')
        }
        onClick={() => act(() => onOpenCoverArt())}
        tone="text-violet-400 hover:bg-violet-500/10"
      />

      <Divider />
      <Item
        icon={<ArrowLeftRight size={14} />}
        label={t('songActions.setTrackA', 'Set as Track A')}
        onClick={() => act(() => setTrackA(songToTrack(song)))}
        tone={
          song.id === abTrackAId
            ? 'text-blue-400 bg-blue-500/10'
            : 'text-blue-400/70 hover:bg-blue-500/10 hover:text-blue-400'
        }
      />
      <Item
        icon={<ArrowLeftRight size={14} />}
        label={t('songActions.setTrackB', 'Set as Track B')}
        onClick={() => act(() => setTrackB(songToTrack(song)))}
        tone={
          song.id === abTrackBId
            ? 'text-orange-400 bg-orange-500/10'
            : 'text-orange-400/70 hover:bg-orange-500/10 hover:text-orange-400'
        }
      />
    </>
  );
};
