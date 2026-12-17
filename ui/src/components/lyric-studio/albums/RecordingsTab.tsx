/**
 * RecordingsTab.tsx — Shows generated audio recordings grouped by lyric generation.
 *
 * Data flow:
 *   1. For each Generation, fetch audio_generations from Lireek DB
 *   2. For each audio gen, check job status via generateApi
 *   3. Render playable songs grouped by generation
 *
 * Adapted for cpp engine: uses generateApi.status() per-job (no bulk history endpoint).
 */

import { recordingsOptions } from '@/queries/studios/recordings';
import { useMutation, useQuery } from '@tanstack/react-query';
import React, { useState, useEffect, useMemo, useCallback } from 'react';
import { useTranslation } from 'react-i18next';
import { Play, Trash2, Headphones, ChevronDown, ChevronRight, Loader2, Clock, X, Filter, Download, ListPlus, Check } from 'lucide-react';
import { lireekApi } from '@/services/lireekApi';
import type { Generation, AudioGeneration } from '@/services/lireekApi';
import { useAuth } from '@/context/AuthContext';
import type { Song } from '@/types';
import { downloadTrack } from '@/utils/audio/downloadTrack';
import { usePlaylist } from '@/stores/playlistStore';
import { playFromList, songToTrack } from '@/stores/playbackStore';
import { useDisguiseMode } from '@/hooks/useDisguiseMode';
import { formatClock } from '@/utils/format/format';
import { confirmAction } from '@/stores/confirmStore';
import { confirmDeleteEntity } from '@/utils/confirmations';
import { plural } from '@/utils/format/plural';
import { useLatest } from '@/hooks/useLatest';
import { EmptyState } from '@/components/shared/layout/EmptyState';
import { IconButton } from '@/components/shared/controls/IconButton';

interface RecordingsTabProps {
  generations: Generation[];
  showToast: (msg: string) => void;
  filterGenerationId?: number | null;
  onClearFilter?: () => void;
  onSongCountChange?: (count: number) => void;
  refreshKey?: number;
  artistName?: string;
  /** The album being viewed: lists only recordings rendered as it, plus songs
   *  from other albums rendered as it. */
  lyricsSetId?: number;
  onDeleteComplete?: () => void;
}

export const RecordingsTab: React.FC<RecordingsTabProps> = ({
  generations, showToast, filterGenerationId, onClearFilter, onSongCountChange, refreshKey = 0, artistName, lyricsSetId, onDeleteComplete,
}) => {
  const { token } = useAuth();
  const { t } = useTranslation();
  const { disguiseArtist } = useDisguiseMode();
  const onSongCountChangeRef = useLatest(onSongCountChange);
  const [expandedGenId, setExpandedGenId] = useState<number | null>(null);
  const [localRefreshKey, setLocalRefreshKey] = useState(0);

  const filteredGenerations = useMemo(() =>
    filterGenerationId
      ? generations.filter(g => g.id === filterGenerationId)
      : generations,
    [generations, filterGenerationId]
  );

  const { data: groups = [], isLoading: loading } = useQuery({
    ...recordingsOptions(generations, {
      filterGenerationId,
      lyricsSetId,
      refreshKey,
      localRefreshKey,
    }),
    enabled: !!token && generations.length > 0,
  });

  useEffect(() => {
    if (loading) return;
    const totalSongs = groups.reduce((n, g) => n + g.songs.length, 0);
    onSongCountChangeRef.current?.(totalSongs);
  }, [groups, loading, onSongCountChangeRef]);

  // Open the one group a filter narrowed to, once per (filter, group) pair.
  // Both inputs are known during render (a prop and fetched state), so the
  // render that first has both opens it without an effect's extra paint.
  const autoExpandKey = filterGenerationId && groups.length === 1
    ? `${filterGenerationId}:${groups[0].generation.id}` : null;
  const [autoExpandedKey, setAutoExpandedKey] = useState<string | null>(null);
  if (autoExpandKey !== autoExpandedKey) {
    setAutoExpandedKey(autoExpandKey);
    if (autoExpandKey !== null) setExpandedGenId(groups[0].generation.id);
  }

  const deleteMut = useMutation({
    mutationFn: (ag: AudioGeneration) => lireekApi.deleteAudioGeneration(ag.id),
    onSuccess: () => {
      showToast('Audio generation deleted');
      setLocalRefreshKey(k => k + 1);
      onDeleteComplete?.();
    },
  });

  const handleDeleteAudioGen = useCallback(
    (ag: AudioGeneration) => {
      void confirmAction(confirmDeleteEntity({ entity: 'audio generation' })).then((ok) => {
        if (ok) deleteMut.mutate(ag);
      });
    },
    [deleteMut],
  );

  if (loading) {
    return (
      <div className="flex h-full min-h-[240px] items-center justify-center">
        <Loader2 className="w-6 h-6 text-zinc-500 animate-spin" />
      </div>
    );
  }

  return (
    <>
      <div className="p-4 space-y-2">
        {/* Filter indicator */}
        {filterGenerationId && onClearFilter && (
          <div className="flex items-center gap-2 px-3 py-2 rounded-lg bg-pink-500/10 border border-pink-500/20 mb-2">
            <Filter className="w-3.5 h-3.5 text-pink-400" />
            <span className="text-xs text-pink-300 flex-1">
              Showing songs from: <strong>{filteredGenerations[0]?.title || 'Untitled'}</strong>
            </span>
            <button onClick={onClearFilter}
              className="flex items-center gap-1 px-2 py-0.5 rounded text-xs text-zinc-600 dark:text-zinc-400 hover:text-white hover:bg-white/10 transition-colors">
              <X className="w-3 h-3" /> Clear
            </button>
          </div>
        )}

        {groups.length === 0 ? (
          <EmptyState
            icon={Headphones}
            title={t('lyric.noGeneratedSongsYet')}
            hint={t('lyric.goToGeneratedLyrics')}
            className="px-8"
          />
        ) : (
          groups.map((group, idx) => {
            const isExpanded = expandedGenId === group.generation.id;
            return (
              <div key={group.generation.id}
                className={`rounded-xl border border-zinc-200 dark:border-white/5 hover:border-zinc-300 dark:border-white/10 overflow-hidden transition-colors ls2-card-in ls2-stagger-${Math.min(idx + 1, 11)}`}>
                <button className="w-full flex items-center gap-3 px-4 py-3 text-left hover:bg-white/[0.02] transition-colors"
                  onClick={() => setExpandedGenId(isExpanded ? null : group.generation.id)}>
                  {isExpanded
                    ? <ChevronDown className="w-4 h-4 text-zinc-500 flex-shrink-0" />
                    : <ChevronRight className="w-4 h-4 text-zinc-500 flex-shrink-0" />}
                  <div className="flex-1 min-w-0">
                    <p className="text-sm font-medium text-zinc-800 dark:text-zinc-200 truncate">
                      {group.generation.title || 'Untitled'}
                      {group.generation.lyrics_set_id && group.generation.lyrics_set_id !== lyricsSetId && group.generation.artist_name && (
                        <span className="ml-2 text-[10px] font-semibold px-1.5 py-0.5 rounded-full bg-pink-500/15 text-pink-300 align-middle">
                          {t('lyric.renderedFrom', 'from')} {disguiseArtist(group.generation.artist_name)}{group.generation.album ? ` — ${group.generation.album}` : ''}
                        </span>
                      )}
                    </p>
                    <p className="text-xs text-zinc-500 mt-0.5">
                      {group.generation.subject || group.generation.caption?.slice(0, 60) || 'No caption'}
                    </p>
                  </div>
                  <span className="text-xs text-zinc-500 flex items-center gap-1">
                    <Headphones className="w-3 h-3" />
                    {group.songs.length} {plural(group.songs.length, 'song')}
                  </span>
                </button>

                {isExpanded && (
                  <div className="border-t border-zinc-200 dark:border-white/5">
                    {group.songs.length === 0 ? (
                      <p className="px-4 py-6 text-sm text-zinc-500 text-center">
                        {t('lyric.audioPendingOrFailed')}
                      </p>
                    ) : (
                      <div className="divide-y divide-white/5">
                        {group.songs.map((song, idx) => {
                          const ag = group.audioGens[idx];
                          return (
                            <div key={song.id} className="flex items-center gap-3 px-4 py-2.5 hover:bg-white/[0.02] transition-colors">
                              <IconButton
                                label={t('common.play', 'Play')}
                                onClick={() => {
                                  playFromList(songToTrack(song), group.songs.map(songToTrack), 'lireek-recordings');
                                }}
                                className="w-8 h-8 rounded-full bg-pink-600/20 hover:bg-pink-600/30 flex items-center justify-center flex-shrink-0 transition-colors"
                              >
                                <Play className="w-3.5 h-3.5 text-pink-400 ml-0.5" />
                              </IconButton>
                              <AddToPlaylistButton song={song} artistName={artistName} />
                              <div className="flex-1 min-w-0">
                                <p className="text-sm text-zinc-700 dark:text-zinc-300 truncate">{song.title || `Song ${idx + 1}`}</p>
                                {song.duration && (
                                  <p className="text-[11px] text-zinc-500 flex items-center gap-1">
                                    <Clock className="w-3 h-3" />
                                    {formatClock(Number(song.duration))}
                                  </p>
                                )}
                              </div>
                              <IconButton
                                label={t('library.download', 'Download')}
                                onClick={() => downloadTrack(song)}
                                className="p-1.5 rounded-lg text-zinc-500 hover:text-blue-400 hover:bg-blue-500/10 transition-colors"
                              >
                                <Download className="w-3.5 h-3.5" />
                              </IconButton>
                              {ag && (
                                <IconButton
                                  label={t('common.delete', 'Delete')}
                                  onClick={() => handleDeleteAudioGen(ag)}
                                  className="p-1.5 rounded-lg text-zinc-500 hover:text-red-400 hover:bg-red-500/10 transition-colors"
                                >
                                  <Trash2 className="w-3.5 h-3.5" />
                                </IconButton>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>
                )}
              </div>
            );
          })
        )}
      </div>
    </>
  );
};

// ── Add-to-playlist helper ───────────────────────────────────────────────────

const AddToPlaylistButton: React.FC<{ song: Song; artistName?: string }> = ({ song, artistName }) => {
  const { t } = useTranslation();
  const playlist = usePlaylist();
  const inPlaylist = playlist.isIn(song.id);

  const toggle = (e: React.MouseEvent) => {
    e.stopPropagation();
    if (inPlaylist) {
      playlist.remove(song.id);
    } else {
      const dur = song.duration;
      let seconds = 0;
      if (typeof dur === 'string' && dur.includes(':')) {
        const [m, s] = dur.split(':').map(Number);
        seconds = (m || 0) * 60 + (s || 0);
      } else if (typeof dur === 'number') {
        seconds = dur;
      }
      playlist.add({
        id: song.id,
        title: song.title || 'Untitled',
        audioUrl: song.audioUrl || '',
        masteredAudioUrl: song.masteredAudioUrl || '',
        noAdapterAudioUrl: song.noAdapterAudioUrl || '',
        artistName: artistName || '',
        coverUrl: song.coverUrl || '',
        duration: seconds,
        style: song.style || '',
        generationParams: song.generationParams,
      });
    }
  };

  return (
    <IconButton
      label={inPlaylist ? t('playlist.remove', 'Remove from playlist') : t('playlist.add', 'Add to playlist')}
      onClick={toggle}
      className={`p-1 rounded-md transition-colors flex-shrink-0 ${
        inPlaylist ? 'text-pink-400 bg-pink-500/10 hover:bg-pink-500/20'
          : 'text-zinc-600 hover:text-pink-400 hover:bg-pink-500/10'
      }`}
    >
      {inPlaylist ? <Check className="w-3.5 h-3.5" /> : <ListPlus className="w-3.5 h-3.5" />}
    </IconButton>
  );
};
