/**
 * ProfileList.tsx — the "Build Profiles" mode's album list.
 *
 * Split out of `QueuePanel.tsx`. It shows only the albums
 * that have no profile yet, because that is the whole set this mode can build;
 * the panel owns the selection.
 */

import React from 'react';
import { useTranslation } from 'react-i18next';
import { Toggle } from '@/components/shared/controls/Toggle';
import { useDisguiseMode } from '@/hooks/useDisguiseMode';
import type { LyricsSet, Profile } from '@/services/lireekApi';

export interface ProfileListProps {
  lyricsSets: LyricsSet[];
  profiles: Profile[];
  selected: Set<number>;
  onToggle: (id: number) => void;
}

export const ProfileList: React.FC<ProfileListProps> = ({
  lyricsSets,
  profiles,
  selected,
  onToggle,
}) => {
  const { t } = useTranslation();
  const { disguiseArtist, disguiseAlbum } = useDisguiseMode();
  const profiledSetIds = new Set(profiles.map((p) => p.lyrics_set_id));
  const unprofiled = lyricsSets.filter((ls) => !profiledSetIds.has(ls.id));

  if (unprofiled.length === 0) {
    return (
      <p className="text-zinc-500 text-sm text-center py-4">
        {lyricsSets.length === 0 ? 'No albums available' : 'All albums already have profiles ✓'}
      </p>
    );
  }

  return (
    <>
      {unprofiled.map((ls) => (
        <label
          key={ls.id}
          className={`flex items-center gap-3 px-3 py-2 rounded-lg cursor-pointer transition-colors ${selected.has(ls.id) ? 'bg-amber-500/10 border border-amber-500/20' : 'bg-white/5 border border-transparent hover:bg-white/10'}`}
        >
          <Toggle
            size="sm"
            accent="pink"
            checked={selected.has(ls.id)}
            onChange={() => onToggle(ls.id)}
            aria-label={t('lyric.selectAlbum')}
          />
          <div className="flex-1 min-w-0">
            <span className="text-sm text-white truncate block">
              {disguiseAlbum(ls.album || '') || 'Unknown Album'}
            </span>
            <span className="text-[10px] text-zinc-500">
              {disguiseArtist(ls.artist_name || '')}
            </span>
          </div>
        </label>
      ))}
    </>
  );
};
