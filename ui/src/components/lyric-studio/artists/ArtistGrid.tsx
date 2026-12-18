import { artworkSrc } from '@/utils/artworkSrc';
import React, { useState, useRef } from 'react';
import { useTranslation } from 'react-i18next';
import { Music, Plus, RefreshCw, Trash2, MoreVertical, Link2, Search, PenLine } from 'lucide-react';
import type { Artist } from '@/services/lireekApi';
import { useDisguiseMode } from '@/hooks/useDisguiseMode';
import { useClickOutside } from '@/hooks/useClickOutside';
import { EmptyState } from '@/components/shared/layout/EmptyState';
import { plural } from '@/utils/format/plural';
import { cardGradient } from '@/utils/coverGradient';
import { AddMenuButton } from '@/components/lyric-studio/shared/gridChrome';
import { askText } from '@/stores/confirmStore';
import {
  useGridMenuPosition,
  useImageErrors,
} from '@/components/lyric-studio/shared/useGridChrome';

const LOADING_CARD_IDS = ['artist-1', 'artist-2', 'artist-3', 'artist-4', 'artist-5', 'artist-6', 'artist-7', 'artist-8'];

interface ArtistGridProps {
  artists: Artist[];
  loading: boolean;
  onSelectArtist: (artist: Artist) => void;
  onAddNew: () => void;
  onAddManual: () => void;
  onDelete: (artist: Artist) => void;
  onRefreshImage: (artist: Artist) => void;
  onSetImage?: (artist: Artist, url: string) => void;
}

export const ArtistGrid: React.FC<ArtistGridProps> = ({
  artists,
  loading,
  onSelectArtist,
  onAddNew,
  onAddManual,
  onDelete,
  onRefreshImage,
  onSetImage,
}) => {
  const { t } = useTranslation();
  const { disguiseArtist, disguiseImageUrl } = useDisguiseMode();
  const [menuOpenId, setMenuOpenId] = useState<number | null>(null);
  const { failed: imageErrors, markFailed } = useImageErrors();
  const [addMenuOpen, setAddMenuOpen] = useState(false);
  const gridRef = useRef<HTMLDivElement>(null);
  const menuPositionRef = useGridMenuPosition(gridRef);

  // Close context menus on click outside
  useClickOutside([gridRef], () => setMenuOpenId(null), menuOpenId !== null);

  const gradient = (name: string) => cardGradient(name, 'artist');

  if (loading) {
    return (
      <div className="grid grid-cols-[repeat(auto-fill,minmax(min(180px,calc(50%_-_8px)),1fr))] gap-4 p-3 sm:p-4 min-[1280px]:p-6">
        {LOADING_CARD_IDS.map((id) => (
          <div key={id} className="aspect-[3/4] rounded-2xl bg-white/5 animate-pulse" />
        ))}
      </div>
    );
  }

  return (
    <div className="p-3 sm:p-4 min-[1280px]:p-6">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-6 min-w-0">
        <h1 className="text-2xl font-bold text-white flex min-w-0 items-center gap-3">
          <Music className="w-7 h-7 flex-shrink-0 text-pink-400" />
          <span className="truncate">{t('lyric.lyricStudio', 'Lyric Studio')}</span>
        </h1>
        <AddMenuButton
          label="Add Artist"
          open={addMenuOpen}
          onOpenChange={setAddMenuOpen}
          onFetch={onAddNew}
          onManual={onAddManual}
          className="py-2.5"
        />
      </div>

      {artists.length === 0 ? (
        <EmptyState
          icon={Music}
          title="No artists yet"
          hint="Start by fetching lyrics from Genius or adding an artist manually."
          size="xl"
          className="max-w-full min-w-0"
          action={
            <div className="flex max-w-full min-w-0 flex-wrap items-center justify-center gap-3">
              <button
                onClick={onAddNew}
                className="flex max-w-full min-w-0 items-center gap-2 px-5 py-3 rounded-xl bg-pink-600 hover:bg-pink-500 text-white text-sm font-semibold transition-all"
              >
                <Search className="w-4 h-4 flex-shrink-0" />
                <span className="truncate">{t('lyric.fetchFromGenius', 'Fetch from Genius')}</span>
              </button>
              <button
                onClick={onAddManual}
                className="flex max-w-full min-w-0 items-center gap-2 px-5 py-3 rounded-xl bg-white/5 hover:bg-white/10 border border-zinc-300 dark:border-white/10 text-zinc-700 dark:text-zinc-300 hover:text-white text-sm font-semibold transition-all"
              >
                <PenLine className="w-4 h-4 flex-shrink-0" />
                <span className="truncate">{t('lyric.addManually', 'Add Manually')}</span>
              </button>
            </div>
          }
        />
      ) : (
        <div
          ref={gridRef}
          className="grid grid-cols-[repeat(auto-fill,minmax(min(180px,calc(50%_-_8px)),1fr))] gap-4"
        >
          {artists.map((artist, idx) => (
            <div
              key={artist.id}
              className={`group relative aspect-[3/4] rounded-2xl cursor-pointer transition-all duration-300 hover:scale-[1.03] hover:shadow-2xl hover:shadow-pink-500/10 ls2-card-in ls2-stagger-${Math.min(idx + 1, 11)} ${menuOpenId === artist.id ? 'z-30' : ''}`}
              onClick={() => onSelectArtist(artist)}
            >
              {/* Image clip wrapper — overflow-hidden here so the context menu can extend beyond the card */}
              <div className="absolute inset-0 rounded-2xl overflow-hidden">
                {/* Background image or gradient */}
                {(() => {
                  const dUrl = disguiseImageUrl(artist.image_url, artist.name);
                  const dName = disguiseArtist(artist.name);
                  return dUrl && !imageErrors.has(artist.id) ? (
                    <img
                      src={artworkSrc(dUrl)}
                      alt={dName}
                      className="absolute inset-0 w-full h-full object-cover transition-transform duration-500 group-hover:scale-110"
                      onError={() => markFailed(artist.id)}
                    />
                  ) : (
                    <div
                      className="absolute inset-0 flex items-center justify-center"
                      style={{ background: gradient(dName) }}
                    >
                      <span className="text-5xl font-black text-white/20 select-none">
                        {dName.charAt(0).toUpperCase()}
                      </span>
                    </div>
                  );
                })()}

                {/* Dark overlay gradient */}
                <div className="absolute inset-0 bg-gradient-to-t from-black/90 via-black/30 to-transparent" />
              </div>

              {/* Content */}
              <div className="absolute inset-x-0 bottom-0 p-4">
                <h3 className="text-base font-bold text-white truncate mb-1 drop-shadow-lg">
                  {disguiseArtist(artist.name)}
                </h3>
                <p className="text-xs text-zinc-700 dark:text-zinc-300/80">
                  {artist.lyrics_set_count ?? 0} {plural(artist.lyrics_set_count ?? 0, 'album')}
                </p>
              </div>

              {/* Hover glow ring */}
              <div className="absolute inset-0 rounded-2xl ring-1 ring-white/10 group-hover:ring-pink-500/40 transition-all duration-300" />

              {/* Context menu button */}
              <button
                className="absolute top-2 right-2 p-1.5 rounded-lg bg-black/20 dark:bg-black/50 text-white/60 hover:text-white hover:bg-black/20 dark:bg-black/40 dark:bg-black/70 opacity-0 group-hover:opacity-100 transition-all z-10"
                onClick={(e) => {
                  e.stopPropagation();
                  setMenuOpenId(menuOpenId === artist.id ? null : artist.id);
                }}
              >
                <MoreVertical className="w-4 h-4" />
              </button>

              {/* Context menu */}
              {menuOpenId === artist.id && (
                <div
                  ref={menuPositionRef}
                  className="absolute top-10 z-20 min-w-[160px] rounded-xl bg-white dark:bg-zinc-900 border border-zinc-300 dark:border-white/10 shadow-2xl py-1 animate-in fade-in slide-in-from-top-1"
                  onClick={(e) => e.stopPropagation()}
                >
                  <button
                    className="w-full flex items-center gap-2 px-3 py-2 text-sm text-zinc-700 dark:text-zinc-300 hover:bg-white/5 hover:text-white transition-colors"
                    onClick={() => {
                      onRefreshImage(artist);
                      setMenuOpenId(null);
                    }}
                  >
                    <RefreshCw className="w-3.5 h-3.5" />
                    Re-fetch from Genius
                  </button>
                  {onSetImage && (
                    <button
                      className="w-full flex items-center gap-2 px-3 py-2 text-sm text-zinc-700 dark:text-zinc-300 hover:bg-white/5 hover:text-white transition-colors"
                      onClick={async () => {
                        setMenuOpenId(null);
                        const url = await askText({
                          title: `Set a custom image for ${artist.name}`,
                          label: 'Image URL',
                          defaultValue: artist.image_url || '',
                          confirmLabel: 'Use image',
                          allowEmpty: true,
                        });
                        if (url && url.trim()) onSetImage(artist, url.trim());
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
                      onDelete(artist);
                      setMenuOpenId(null);
                    }}
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                    Delete Artist
                  </button>
                </div>
              )}
            </div>
          ))}

          {/* Add new card — dropdown */}
          <div
            className="relative aspect-[3/4] rounded-2xl border-2 border-dashed border-zinc-300 dark:border-white/10 hover:border-pink-500/30 flex flex-col items-center justify-center cursor-pointer transition-all duration-300 hover:bg-white/[0.02] group"
            onClick={() => setAddMenuOpen(!addMenuOpen)}
          >
            <div className="w-12 h-12 rounded-full bg-white/5 group-hover:bg-pink-500/10 flex items-center justify-center mb-3 transition-colors">
              <Plus className="w-6 h-6 text-zinc-500 group-hover:text-pink-400 transition-colors" />
            </div>
            <span className="text-sm text-zinc-500 group-hover:text-zinc-700 dark:text-zinc-300 font-medium transition-colors">
              Add Artist
            </span>
          </div>
        </div>
      )}
    </div>
  );
};
