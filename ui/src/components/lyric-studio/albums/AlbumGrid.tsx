import { artworkSrc } from '@/utils/artworkSrc';
import React, { useState, useRef } from 'react';
import { useTranslation } from 'react-i18next';
import {
  Disc3,
  Plus,
  FileText,
  MoreVertical,
  RefreshCw,
  Link2,
  Trash2,
  Search,
  PenLine,
  Sparkles,
} from 'lucide-react';
import type { LyricsSet } from '@/services/lireekApi';
import { useDisguiseMode } from '@/hooks/useDisguiseMode';
import { useClickOutside } from '@/hooks/useClickOutside';
import { EmptyState } from '@/components/shared/layout/EmptyState';
import { cardGradient } from '@/utils/coverGradient';
import { parseSongsColumn } from '@/utils/lyrics/songsColumn';
import { AddMenuButton } from '@/components/lyric-studio/shared/gridChrome';
import { askText } from '@/stores/confirmStore';
import {
  useGridMenuPosition,
  useImageErrors,
} from '@/components/lyric-studio/shared/useGridChrome';

const LOADING_CARD_IDS = ['album-1', 'album-2', 'album-3', 'album-4'];

interface AlbumGridProps {
  albums: LyricsSet[];
  loading: boolean;
  artistName: string;
  onSelectAlbum: (album: LyricsSet) => void;
  onAddAlbum: () => void;
  onAddManual: () => void;
  onDeleteAlbum: (album: LyricsSet) => void;
  onRefreshImage?: (album: LyricsSet) => void;
  onSetImage?: (album: LyricsSet, url: string) => void;
  onCuratedProfile?: () => void;
}

export const AlbumGrid: React.FC<AlbumGridProps> = ({
  albums,
  loading,
  artistName,
  onSelectAlbum,
  onAddAlbum,
  onAddManual,
  onDeleteAlbum,
  onRefreshImage,
  onSetImage,
  onCuratedProfile,
}) => {
  const { t } = useTranslation();
  const { disguiseArtist, disguiseAlbum, disguiseImageUrl } = useDisguiseMode();
  const { failed: imageErrors, markFailed } = useImageErrors();
  const [menuOpenId, setMenuOpenId] = useState<number | null>(null);
  const [addMenuOpen, setAddMenuOpen] = useState(false);
  const gridRef = useRef<HTMLDivElement>(null);
  const menuPositionRef = useGridMenuPosition(gridRef);

  // Close context menus on click outside
  useClickOutside([gridRef], () => setMenuOpenId(null), menuOpenId !== null);

  const gradient = (name: string) => cardGradient(name, 'album');

  if (loading) {
    return (
      <div className="grid grid-cols-[repeat(auto-fill,minmax(min(220px,calc(50%_-_8px)),1fr))] gap-4 p-3 sm:p-4 min-[1280px]:p-6">
        {LOADING_CARD_IDS.map((id) => (
          <div key={id} className="aspect-square rounded-2xl bg-white/5 animate-pulse" />
        ))}
      </div>
    );
  }

  return (
    <div className="p-3 sm:p-4 min-[1280px]:p-6">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-6 min-w-0">
        <div>
          <h2 className="text-xl font-bold text-zinc-900 dark:text-white">Albums</h2>
          <p className="text-sm text-zinc-600 dark:text-zinc-400 mt-0.5">
            {disguiseArtist(artistName)}
          </p>
        </div>
        <div className="flex min-w-0 max-w-full flex-wrap items-center gap-3">
          {onCuratedProfile && albums.length >= 2 && (
            <button
              onClick={onCuratedProfile}
              className="flex max-w-full min-w-0 items-center gap-2 px-4 py-2 rounded-xl bg-purple-600/80 hover:bg-purple-500 text-white text-sm font-semibold transition-all hover:scale-105 shadow-lg shadow-purple-600/20"
            >
              <Sparkles className="w-4 h-4 flex-shrink-0" />
              <span className="truncate">{t('lyric.curatedProfile', 'Curated Profile')}</span>
            </button>
          )}
          <AddMenuButton
            label="Add Album"
            open={addMenuOpen}
            onOpenChange={setAddMenuOpen}
            onFetch={onAddAlbum}
            onManual={onAddManual}
          />
        </div>
      </div>

      {albums.length === 0 ? (
        <EmptyState
          icon={Disc3}
          title="No albums yet"
          hint="Fetch lyrics for an album or add one manually."
          size="lg"
          action={
            <div className="flex items-center gap-3">
              <button
                onClick={onAddAlbum}
                className="flex items-center gap-2 px-4 py-2.5 rounded-xl bg-pink-600 hover:bg-pink-500 text-white text-sm font-semibold transition-all"
              >
                <Search className="w-4 h-4" />
                {t('lyric.fetchFromGenius', 'Fetch from Genius')}
              </button>
              <button
                onClick={onAddManual}
                className="flex items-center gap-2 px-4 py-2.5 rounded-xl bg-white/5 hover:bg-white/10 border border-zinc-300 dark:border-white/10 text-zinc-700 dark:text-zinc-300 hover:text-white text-sm font-semibold transition-all"
              >
                <PenLine className="w-4 h-4" />
                {t('lyric.addManually', 'Add Manually')}
              </button>
            </div>
          }
        />
      ) : (
        <div
          ref={gridRef}
          className="grid grid-cols-[repeat(auto-fill,minmax(min(220px,calc(50%_-_8px)),1fr))] gap-4"
        >
          {albums.map((album, idx) => {
            const songCount =
              album.total_songs ?? (album.songs ? parseSongsColumn(album.songs).length : 0);
            return (
              <div
                key={album.id}
                className={`group relative aspect-square rounded-2xl cursor-pointer transition-all duration-300 hover:scale-[1.03] hover:shadow-2xl hover:shadow-indigo-500/10 ls2-card-in ls2-stagger-${Math.min(idx + 1, 11)} ${menuOpenId === album.id ? 'z-30' : ''}`}
                onClick={() => onSelectAlbum(album)}
              >
                <div className="absolute inset-0 rounded-2xl overflow-hidden">
                  {(() => {
                    const dAlbumName = disguiseAlbum(album.album || '');
                    const dUrl = disguiseImageUrl(album.image_url, album.album || String(album.id));
                    return dUrl && !imageErrors.has(album.id) ? (
                      <img
                        src={artworkSrc(dUrl)}
                        alt={dAlbumName || 'Album'}
                        className="absolute inset-0 w-full h-full object-cover transition-transform duration-500 group-hover:scale-110"
                        onError={() => markFailed(album.id)}
                      />
                    ) : (
                      <>
                        <div
                          className="absolute inset-0"
                          style={{ background: gradient(dAlbumName || String(album.id)) }}
                        />
                        {/* Decorative vinyl record */}
                        <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-[60%] h-[60%] rounded-full border border-zinc-200 dark:border-white/5 opacity-20">
                          <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-[30%] h-[30%] rounded-full border border-zinc-300 dark:border-white/10" />
                        </div>
                      </>
                    );
                  })()}

                  {/* Overlay */}
                  <div className="absolute inset-0 bg-gradient-to-t from-black/80 via-transparent to-transparent" />

                  {/* Content */}
                  <div className="absolute inset-x-0 bottom-0 p-4">
                    <h3 className="text-sm font-bold text-white truncate mb-2 drop-shadow-lg">
                      {disguiseAlbum(album.album || '') || 'Top Songs'}
                    </h3>
                    <div className="flex items-center gap-3 text-xs text-zinc-700 dark:text-zinc-300/70">
                      <span className="flex items-center gap-1">
                        <FileText className="w-3 h-3" />
                        {songCount} songs
                      </span>
                    </div>
                  </div>

                  {/* Hover ring */}
                  <div className="absolute inset-0 rounded-2xl ring-1 ring-white/10 group-hover:ring-indigo-500/40 transition-all duration-300" />
                </div>

                {/* Context menu button */}
                <button
                  className="absolute top-2 right-2 p-1.5 rounded-lg bg-black/20 dark:bg-black/50 text-white/60 hover:text-white hover:bg-black/20 dark:bg-black/40 dark:bg-black/70 opacity-0 group-hover:opacity-100 transition-all z-10"
                  onClick={(e) => {
                    e.stopPropagation();
                    setMenuOpenId(menuOpenId === album.id ? null : album.id);
                  }}
                >
                  <MoreVertical className="w-4 h-4" />
                </button>

                {/* Context menu */}
                {menuOpenId === album.id && (
                  <div
                    ref={menuPositionRef}
                    className="absolute top-10 z-20 min-w-[160px] rounded-xl bg-white dark:bg-zinc-900 border border-zinc-300 dark:border-white/10 shadow-2xl py-1 animate-in fade-in slide-in-from-top-1"
                    onClick={(e) => e.stopPropagation()}
                  >
                    {onRefreshImage && (
                      <button
                        className="w-full flex items-center gap-2 px-3 py-2 text-sm text-zinc-700 dark:text-zinc-300 hover:bg-white/5 hover:text-white transition-colors"
                        onClick={() => {
                          onRefreshImage(album);
                          setMenuOpenId(null);
                        }}
                      >
                        <RefreshCw className="w-3.5 h-3.5" />
                        Re-fetch from Genius
                      </button>
                    )}
                    {onSetImage && (
                      <button
                        className="w-full flex items-center gap-2 px-3 py-2 text-sm text-zinc-700 dark:text-zinc-300 hover:bg-white/5 hover:text-white transition-colors"
                        onClick={async () => {
                          setMenuOpenId(null);
                          const url = await askText({
                            title: `Set a custom image for "${album.album || 'Album'}"`,
                            label: 'Image URL',
                            defaultValue: album.image_url || '',
                            confirmLabel: 'Use image',
                            allowEmpty: true,
                          });
                          if (url && url.trim()) onSetImage(album, url.trim());
                        }}
                      >
                        <Link2 className="w-3.5 h-3.5" />
                        Set Custom Image
                      </button>
                    )}
                    <div className="border-t border-zinc-200 dark:border-white/5 my-1" />
                    <button
                      className="w-full flex items-center gap-2 px-3 py-2 text-sm text-red-400 hover:bg-red-500/10 hover:text-red-300 transition-colors"
                      onClick={() => {
                        onDeleteAlbum(album);
                        setMenuOpenId(null);
                      }}
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                      Delete Album
                    </button>
                  </div>
                )}
              </div>
            );
          })}

          {/* Add new album card â€” dropdown */}
          <div
            className="relative aspect-square rounded-2xl border-2 border-dashed border-zinc-300 dark:border-white/10 hover:border-pink-500/30 flex flex-col items-center justify-center cursor-pointer transition-all duration-300 hover:bg-white/[0.02] group"
            onClick={() => setAddMenuOpen(!addMenuOpen)}
          >
            <div className="w-10 h-10 rounded-full bg-white/5 group-hover:bg-pink-500/10 flex items-center justify-center mb-2 transition-colors">
              <Plus className="w-5 h-5 text-zinc-500 group-hover:text-pink-400 transition-colors" />
            </div>
            <span className="text-xs text-zinc-500 group-hover:text-zinc-700 dark:text-zinc-300 font-medium transition-colors">
              Add Album
            </span>
          </div>
        </div>
      )}
    </div>
  );
};
