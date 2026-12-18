/**
 * LyricStudioV2.tsx — Main container for the Lyric Studio interface.
 *
 * Three navigation levels:
 *   1. Artist Grid with settings sidebar
 *   2. Album Grid for selected artist
 *   3. Album Detail with tabbed content (Source Lyrics, Profiles, Written Songs)
 *
 * State management: Query owns server snapshots; URL restore consumes the
 * artists observer once, with popstate support for browser back/forward.
 */

import React, { useEffect, useMemo } from 'react';
import { notify } from '@/components/shared/feedback/Toast';
import { useTranslation } from 'react-i18next';
import { useGlobalEvent } from '@/hooks/useGlobalEvent';
import { useDisguiseMode } from '@/hooks/useDisguiseMode';
import { cacheMm3SourceTracks, collectMm3SourceTracks } from '@/utils/lyrics/mm3CaptionSource';
import { parseSongsColumn } from '@/utils/lyrics/songsColumn';
import { useLyricStudioState } from './hooks/useLyricStudioState';
import { useLyricStudioMutations } from './hooks/useLyricStudioMutations';
import { useLyricStudioActions } from './hooks/useLyricStudioActions';
import { LyricArtistsView } from './parts/LyricArtistsView';
import { LyricAlbumsView } from './parts/LyricAlbumsView';
import { LyricAlbumDetailView } from './parts/LyricAlbumDetailView';
import { LyricStudioModals } from './parts/LyricStudioModals';

// ── Main Component ──────────────────────────────────────────────────────────

export const LyricStudioV2: React.FC = () => {
  const { t } = useTranslation();
  const { disguiseArtist } = useDisguiseMode();
  const showToast = notify;

  const studio = useLyricStudioState();
  const mutations = useLyricStudioMutations({ studio, showToast });
  const actions = useLyricStudioActions({ studio, showToast, disguiseArtist });

  // ── Keyboard shortcuts ──
  useGlobalEvent('keydown', (e) => {
    if (e.key !== 'Escape') return;
    if (studio.fetchModalOpen) studio.setFetchModalOpen(false);
    else if (studio.nav.level === 'album-detail') studio.handleBackToAlbums();
    else if (studio.nav.level === 'albums') studio.handleBackToArtists();
  });

  // ── MM3 caption sources ──
  // The album's own source tracks that carry an MM3 Structured Caption. A
  // written song renders under ONE of these by default (nearest tempo), which
  // is what reliably lands in the band's style and reaches a natural ending.
  // Cached to localStorage because the two render paths — the audio queue and
  // Send-to-Create — are plain modules with no access to this component's data.
  const mm3SourceTracks = useMemo(
    () =>
      studio.nav.selectedAlbum
        ? collectMm3SourceTracks(parseSongsColumn(studio.nav.selectedAlbum.songs))
        : [],
    [studio.nav.selectedAlbum],
  );
  useEffect(() => {
    if (studio.nav.selectedAlbum)
      cacheMm3SourceTracks(studio.nav.selectedAlbum.id, mm3SourceTracks);
  }, [mm3SourceTracks, studio.nav.selectedAlbum]);

  return (
    <div className="h-full w-full flex flex-col relative bg-white dark:bg-zinc-950">
      {/* Fetch-lyrics indicator */}
      {mutations.fetchingLyrics && (
        <div className="absolute top-14 left-1/2 -translate-x-1/2 z-50 flex items-center gap-3 px-5 py-2.5 rounded-xl bg-pink-950/80 backdrop-blur-sm border border-pink-500/20 text-sm text-pink-200 shadow-2xl ls2-slide-up">
          <svg className="w-4 h-4 animate-spin flex-shrink-0" viewBox="0 0 24 24" fill="none">
            <circle
              className="opacity-25"
              cx="12"
              cy="12"
              r="10"
              stroke="currentColor"
              strokeWidth="3"
            />
            <path
              className="opacity-75"
              fill="currentColor"
              d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z"
            />
          </svg>
          <span>
            {t('lyric.fetchingLyrics')} <strong className="text-white">{mutations.fetchingLabel}</strong>…
          </span>
        </div>
      )}

      {/* Main content */}
      <div className="flex-1 overflow-hidden">
        {studio.nav.level === 'artists' && (
          <LyricArtistsView studio={studio} mutations={mutations} />
        )}
        {studio.nav.level === 'albums' && studio.nav.selectedArtist && (
          <LyricAlbumsView studio={studio} mutations={mutations} />
        )}
        {studio.nav.level === 'album-detail' &&
          studio.nav.selectedArtist &&
          studio.nav.selectedAlbum && (
            <LyricAlbumDetailView
              studio={studio}
              mutations={mutations}
              actions={actions}
              showToast={showToast}
              mm3SourceTracks={mm3SourceTracks}
            />
          )}
      </div>

      <LyricStudioModals
        studio={studio}
        mutations={mutations}
        actions={actions}
        showToast={showToast}
      />
    </div>
  );
};
