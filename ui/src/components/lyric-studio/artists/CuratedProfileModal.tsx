import { useBackdropDismiss } from '@/components/shared/overlays/useBackdropDismiss';
import { openCuratedProfile } from '@/services/curatedProfileTransport';
import { useQueries } from '@tanstack/react-query';
import { changed, snapshotOptions } from '@/queries/cover-lyrics/reads';
import React, { useState, useCallback } from 'react';
import { useTranslation } from 'react-i18next';
import {
  X,
  Loader2,
  Sparkles,
  ChevronDown,
  ChevronRight,
  Check,
  Disc3,
  FileText,
  CheckSquare,
  Square,
} from 'lucide-react';
import type { LyricsSet, Profile } from '@/services/lireekApi';
import { loadSelections } from '@/components/lyric-studio/write/providerSelectorModel';
import { errorMessage } from '@/utils/format/errorMessage';
import { parseSongsColumn } from '@/utils/lyrics/songsColumn';

interface CuratedProfileModalProps {
  isOpen: boolean;
  onClose: () => void;
  artistId: number;
  artistName: string;
  albums: LyricsSet[];
  showToast: (msg: string) => void;
  onComplete: (lyricsSet: LyricsSet, profile: Profile) => void;
}

type SelectionMap = Record<number, Set<number>>;

export const CuratedProfileModal: React.FC<CuratedProfileModalProps> = ({
  isOpen,
  onClose,
  artistId,
  artistName,
  albums,
  showToast,
  onComplete,
}) => {
  const backdropDismiss = useBackdropDismiss(onClose);
  const [expandedAlbumId, setExpandedAlbumId] = useState<number | null>(null);
  const { t } = useTranslation();
  const [selections, setSelections] = useState<SelectionMap>({});
  const [building, setBuilding] = useState(false);

  // Each open starts from a blank build. Render-time, keyed on the open
  // transition, so the dialog never paints the previous artist's selections.
  const [wasOpen, setWasOpen] = useState(isOpen);
  if (isOpen !== wasOpen) {
    setWasOpen(isOpen);
    if (isOpen) {
      setSelections({});
      setExpandedAlbumId(null);
      setBuilding(false);
    }
  }

  const albumQueries = useQueries({
    queries: albums.map((album) => ({
      ...snapshotOptions<LyricsSet>('lireek', `/lireek/lyrics-sets/${album.id}`),
      enabled: isOpen,
    })),
  });
  const fullAlbums = albumQueries.flatMap((query) => (query.data ? [query.data] : []));
  const loadingAlbums = albumQueries.some((query) => query.isPending);

  const toggleSong = useCallback((albumId: number, songIdx: number) => {
    setSelections((prev) => {
      const next = { ...prev };
      const set = new Set(next[albumId] || []);
      if (set.has(songIdx)) {
        set.delete(songIdx);
      } else {
        set.add(songIdx);
      }
      next[albumId] = set;
      return next;
    });
  }, []);

  const toggleAlbum = useCallback(
    (albumId: number) => {
      const album = fullAlbums.find((a) => a.id === albumId);
      if (!album) return;
      const songs = parseSongsColumn(album.songs);
      const lyricIndices = songs.flatMap((song, index) =>
        !song.instrumental && song.lyrics?.trim() ? [index] : [],
      );
      setSelections((prev) => {
        const next = { ...prev };
        const currentSet = next[albumId] || new Set();
        next[albumId] = currentSet.size === lyricIndices.length ? new Set() : new Set(lyricIndices);
        return next;
      });
    },
    [fullAlbums],
  );

  const totalSelected = (Object.values(selections) as Set<number>[]).reduce(
    (sum, set) => sum + set.size,
    0,
  );

  const handleBuild = useCallback(async () => {
    if (totalSelected === 0) return;
    setBuilding(true);

    const selectionList = Object.entries(selections)
      .filter(([_, set]) => (set as Set<number>).size > 0)
      .map(([albumId, set]) => ({
        lyrics_set_id: Number(albumId),
        song_indices: Array.from(set as Set<number>).sort((a, b) => a - b),
      }));

    const { profiling } = loadSelections();

    try {
      const res = await openCuratedProfile(
        artistId,
        selectionList,
        profiling.provider,
        profiling.model || undefined,
      );

      if (!res.ok) {
        const err = await res.json().catch(() => ({ error: res.statusText }));
        throw new Error(err.error || `HTTP ${res.status}`);
      }

      // The build answers once, when the profile is saved: `{ lyrics_set,
      // profile }`. The modal then reselects that album through onComplete.
      const data = await res.json();
      setBuilding(false);
      showToast('Curated profile built successfully!');
      await changed('lireek');
      onComplete(data.lyrics_set, data.profile);
      onClose();
    } catch (err) {
      setBuilding(false);
      showToast(`Build failed: ${errorMessage(err)}`);
    }
  }, [totalSelected, selections, artistId, showToast, onComplete, onClose]);

  if (!isOpen) return null;

  return (
    <div
      className="fixed inset-0 bg-black/30 dark:bg-black/60 backdrop-blur-sm z-50 flex items-center justify-center p-4" {...backdropDismiss}>
      <div
        className="bg-white dark:bg-zinc-900 border border-zinc-300 dark:border-white/10 rounded-2xl shadow-2xl w-full max-w-2xl max-h-[85vh] flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between px-6 py-4 border-b border-zinc-200 dark:border-white/5 flex-shrink-0">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded-lg bg-purple-500/10 flex items-center justify-center">
              <Sparkles className="w-4 h-4 text-purple-400" />
            </div>
            <div>
              <h2 className="text-lg font-bold text-white">{t('lyric.buildCuratedProfile')}</h2>
              <p className="text-xs text-zinc-500">{artistName} — Pick songs from any album</p>
            </div>
          </div>
          <button
            onClick={onClose}
            disabled={building}
            className="p-1.5 rounded-lg hover:bg-white/5 text-zinc-600 dark:text-zinc-400 hover:text-white transition-colors disabled:opacity-50"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Album list */}
        <div className="flex-1 overflow-y-auto p-4 space-y-2">
          {loadingAlbums ? (
            <div className="flex h-full min-h-[240px] items-center justify-center">
              <Loader2 className="w-6 h-6 text-zinc-500 animate-spin" />
            </div>
          ) : fullAlbums.length === 0 ? (
            <div className="flex h-full min-h-[240px] items-center justify-center text-center text-zinc-500">{t('lyric.noAlbumsFound')}</div>
          ) : (
            fullAlbums.map((album) => {
              const songs = parseSongsColumn(album.songs);
              const isExpanded = expandedAlbumId === album.id;
              const selectedInAlbum = selections[album.id]?.size || 0;
              const lyricCount = songs.filter(
                (song) => !song.instrumental && song.lyrics?.trim(),
              ).length;
              const allSelected = selectedInAlbum === lyricCount && lyricCount > 0;

              return (
                <div
                  key={album.id}
                  className="rounded-xl border border-zinc-200 dark:border-white/5 overflow-hidden"
                >
                  <div
                    className="flex items-center gap-3 px-4 py-3 hover:bg-white/[0.02] cursor-pointer transition-colors"
                    onClick={() => setExpandedAlbumId(isExpanded ? null : album.id)}
                  >
                    {isExpanded ? (
                      <ChevronDown className="w-4 h-4 text-zinc-500" />
                    ) : (
                      <ChevronRight className="w-4 h-4 text-zinc-500" />
                    )}
                    <Disc3 className="w-4 h-4 text-zinc-600 dark:text-zinc-400" />
                    <span className="flex-1 text-sm font-medium text-zinc-800 dark:text-zinc-200 truncate">
                      {album.album || 'Top Songs'}
                    </span>
                    {selectedInAlbum > 0 && (
                      <span className="px-2 py-0.5 rounded-full text-[11px] font-bold bg-purple-500/20 text-purple-300">
                        {selectedInAlbum}/{songs.length}
                      </span>
                    )}
                    <span className="text-xs text-zinc-500">{songs.length} songs</span>
                  </div>
                  {isExpanded && (
                    <div className="border-t border-zinc-200 dark:border-white/5">
                      <button
                        className="w-full flex items-center gap-2 px-4 py-2 text-xs text-zinc-600 dark:text-zinc-400 hover:text-zinc-800 dark:hover:text-zinc-200 hover:bg-white/[0.02] transition-colors"
                        onClick={(e) => {
                          e.stopPropagation();
                          toggleAlbum(album.id);
                        }}
                      >
                        {allSelected ? (
                          <CheckSquare className="w-3.5 h-3.5 text-purple-400" />
                        ) : (
                          <Square className="w-3.5 h-3.5" />
                        )}
                        {allSelected ? t('lyric.deselectAll') : t('lyric.selectAll')}
                      </button>
                      {songs.map((song, idx) => {
                        if (song.instrumental || !song.lyrics?.trim()) return null;
                        const isSelected = selections[album.id]?.has(idx) || false;
                        return (
                          <button
                            key={idx}
                            className={`w-full flex items-center gap-3 px-4 py-2 text-left hover:bg-white/[0.02] transition-colors ${isSelected ? 'bg-purple-500/5' : ''}`}
                            onClick={() => toggleSong(album.id, idx)}
                          >
                            {isSelected ? (
                              <Check className="w-3.5 h-3.5 text-purple-400 flex-shrink-0" />
                            ) : (
                              <div className="w-3.5 h-3.5 rounded border border-white/20 flex-shrink-0" />
                            )}
                            <FileText className="w-3 h-3 text-zinc-500 flex-shrink-0" />
                            <span
                              className={`text-sm truncate ${isSelected ? 'text-white' : 'text-zinc-600 dark:text-zinc-400'}`}
                            >
                              {song.title}
                            </span>
                            <span className="text-[11px] text-zinc-600 ml-auto flex-shrink-0">
                              {(song.lyrics || '').split('\n').length} lines
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>
              );
            })
          )}

          {building && (
            <div className="rounded-xl border border-purple-500/20 bg-purple-500/5 p-4 mt-4">
              <div className="flex items-center gap-2">
                <Loader2 className="w-4 h-4 text-purple-400 animate-spin" />
                <span className="text-sm font-medium text-purple-300">{t('lyric.building')}</span>
              </div>
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="flex items-center justify-between px-6 py-4 border-t border-zinc-200 dark:border-white/5 bg-zinc-100/80 dark:bg-zinc-900/80 flex-shrink-0">
          <span className="text-sm text-zinc-600 dark:text-zinc-400">
            {totalSelected > 0 ? (
              <>
                <strong className="text-white">{totalSelected}</strong> songs selected across{' '}
                <strong className="text-white">
                  {(Object.values(selections) as Set<number>[]).filter((s) => s.size > 0).length}
                </strong>{' '}
                albums
              </>
            ) : (
              t('lyric.selectSongsToProfile')
            )}
          </span>
          <button
            onClick={handleBuild}
            disabled={totalSelected === 0 || building}
            className="flex items-center gap-2 px-5 py-2.5 rounded-xl bg-purple-600 hover:bg-purple-500 disabled:bg-zinc-200 dark:disabled:bg-zinc-200 dark:bg-zinc-700 disabled:text-zinc-500 text-white text-sm font-semibold transition-all"
          >
            {building ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" />
                {t('lyric.building')}
              </>
            ) : (
              <>
                <Sparkles className="w-4 h-4" />
                {t('lyric.buildProfile')}
              </>
            )}
          </button>
        </div>
      </div>
    </div>
  );
};
