/**
 * useAudioBulkQueue.ts — the "Generate Audio" mode of the Lyric Studio bulk
 * panel: the per-album count/order/filter settings, the album rows they derive,
 * and the one batch runner that captures an intent per song and submits them.
 *
 * Split out of `QueuePanel.tsx` so the panel keeps the
 * mode switch and the JSX while the audio mode owns its own state machine.
 *
 * Unlike the other modes, this one keys selection by `lyricsSetId` (the album a
 * written song renders as), not by `profile_id` — see the panel's header.
 */
import { useCallback, useMemo, useState } from 'react';
import { useGlobalParamsStore } from '@/stores/globalParamsStore';
import { captureWrittenSongIntent, refreshFailedRenders } from '@/stores/audioGenQueueStore';
import { lyricWorkflowApi } from '@/services/lyricWorkflowApi';
import { logError } from '@/utils/log';
import { plural } from '@/utils/format/plural';
import { errorMessage } from '@/utils/format/errorMessage';
import type { Artist, Generation, LyricsSet, Profile } from '@/services/lireekApi';
import {
  foldAudioAlbums,
  tracksForAlbum,
  type AudioAlbumRow,
  type AudioOrder,
  type AudioSkipMode,
} from './queueSelectionModel';

interface AudioBulkQueueOptions {
  /** Every written song the album rows are folded from. */
  gens: Generation[];
  profiles: Profile[];
  lyricsSets: LyricsSet[];
  artists: Artist[];
  /** The panel's shared selection, keyed by `lyricsSetId` in this mode. */
  selected: Set<number>;
  setSelected: React.Dispatch<React.SetStateAction<Set<number>>>;
  token?: string | null;
  showToast?: (msg: string) => void;
}

export type AudioBulkQueue = ReturnType<typeof useAudioBulkQueue>;

export function useAudioBulkQueue({
  gens,
  profiles,
  lyricsSets,
  artists,
  selected,
  setSelected,
  token,
  showToast,
}: AudioBulkQueueOptions) {
  // `allTracks` off means "take N per album", and only then does the
  // oldest/newest choice mean anything.
  const [allTracks, setAllTracks] = useState(true);
  const [count, setCount] = useState(1);
  const [order, setOrder] = useState<AudioOrder>('newest');
  const [filter, setFilter] = useState('');
  // What counts as "already done" and should be left out of a bulk run.
  // Defaults to 'generated' — the previous behaviour. 'downloaded' is the looser
  // one: it lets you re-roll songs you generated but never thought worth keeping.
  const [skip, setSkip] = useState<AudioSkipMode>('generated');
  const [enqueuing, setEnqueuing] = useState(false);
  const [progress, setProgress] = useState({ current: 0, total: 0 });

  const albums = useMemo<AudioAlbumRow[]>(
    () => foldAudioAlbums({ gens, profiles, lyricsSets, skip }),
    [gens, profiles, lyricsSets, skip],
  );

  const visible = useMemo<AudioAlbumRow[]>(() => {
    const needle = filter.toLowerCase().trim();
    if (!needle) return albums;
    return albums.filter(
      (r) => r.artistName.toLowerCase().includes(needle) || r.album.toLowerCase().includes(needle),
    );
  }, [albums, filter]);

  /** The songs this album would contribute under the current count/order settings. */
  const tracksFor = useCallback(
    (row: AudioAlbumRow): Generation[] =>
      tracksForAlbum(row, { allTracks, order, count }),
    [allTracks, order, count],
  );

  const selectedTotal = useMemo(
    () =>
      albums
        .filter((r) => selected.has(r.lyricsSetId))
        .reduce((sum, r) => sum + tracksFor(r).length, 0),
    [albums, selected, tracksFor],
  );

  const queueAudio = async () => {
    if (selected.size === 0) return;
    if (!token) {
      showToast?.('Not signed in — cannot queue audio');
      return;
    }

    const rows = albums.filter((r) => selected.has(r.lyricsSetId));
    const jobs = rows.flatMap((r) => tracksFor(r).map((gen) => ({ row: r, gen })));
    if (jobs.length === 0) {
      showToast?.('Nothing to queue for the selected albums');
      return;
    }

    setEnqueuing(true);
    setProgress({ current: 0, total: jobs.length });

    // Snapshot the params once so every song in the batch renders under identical
    // settings, even if the user changes a knob while the batch is still enqueueing.
    const paramsSnapshot = useGlobalParamsStore.getState().getGlobalParams();
    const artistMap = new Map(artists.map((a) => [a.id, a]));

    let failed = 0;
    const intents = [];
    for (let i = 0; i < jobs.length; i++) {
      const { row, gen } = jobs[i];
      try {
        intents.push(
          await captureWrittenSongIntent(
            gen,
            {
              artistId: row.artistId,
              artistName: row.artistName,
              artistImageUrl: artistMap.get(row.artistId)?.image_url || '',
              profileId: gen.profile_id,
              lyricsSetId: row.lyricsSetId,
            },
            paramsSnapshot,
          ),
        );
      } catch (err) {
        failed++;
        logError('useAudioBulkQueue', `Failed to capture generation ${gen.id}:`, err);
      }
      setProgress({ current: i + 1, total: jobs.length });
    }

    let queued = 0;
    if (intents.length) {
      try {
        const job = await lyricWorkflowApi.submitRenders(intents);
        queued = intents.length;
        void lyricWorkflowApi
          .follow(job.id, {
            onEvent: (event) => {
              if (event.type === 'item-error')
                showToast?.(
                  `Render failed: ${(event.data as { error?: string })?.error || 'Unknown error'}`,
                );
            },
          })
          .catch((err) => showToast?.(`Render status unavailable: ${errorMessage(err)}`))
          .finally(() => {
            void refreshFailedRenders();
          });
      } catch (err) {
        failed += intents.length;
        logError('useAudioBulkQueue', 'Failed to submit render batch:', err);
      }
    }

    showToast?.(
      failed === 0
        ? `${queued} ${plural(queued, 'song')} queued for audio`
        : `${queued} queued, ${failed} failed`,
    );
    setSelected(new Set());
    setEnqueuing(false);
  };

  return {
    audioAllTracks: allTracks,
    setAudioAllTracks: setAllTracks,
    audioCount: count,
    setAudioCount: setCount,
    audioOrder: order,
    setAudioOrder: setOrder,
    audioFilter: filter,
    setAudioFilter: setFilter,
    audioSkip: skip,
    setAudioSkip: setSkip,
    audioEnqueuing: enqueuing,
    audioProgress: progress,
    audioAlbums: albums,
    audioVisible: visible,
    audioTracksFor: tracksFor,
    audioSelectedTotal: selectedTotal,
    handleQueueAudio: queueAudio,
  };
}
