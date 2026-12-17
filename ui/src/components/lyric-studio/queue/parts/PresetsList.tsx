/**
 * PresetsList.tsx — the "Assign Presets" mode's album list.
 *
 * Split out of `QueuePanel.tsx`. Albums are filtered by
 * artist/album and sorted the same way in the config strip and here, so the
 * order the list shows is the order a run applies them. `usePresetBulkAssign`
 * owns the form; the panel owns the selection.
 */

import React from 'react';
import { Loader2 } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { Toggle } from '@/components/shared/controls/Toggle';
import { useDisguiseMode } from '@/hooks/useDisguiseMode';
import type { AlbumPreset, LyricsSet } from '@/services/lireekApi';
import { PRESET_BADGE, getPresetStatus } from '../queueSelectionModel';

export interface PresetsListProps {
  loading: boolean;
  lyricsSets: LyricsSet[];
  /** Presets by `lyrics_set_id`; a missing entry means no preset yet. */
  presets: Map<number, AlbumPreset>;
  filter: string;
  selected: Set<number>;
  onToggle: (lyricsSetId: number) => void;
}

export const PresetsList: React.FC<PresetsListProps> = ({
  loading,
  lyricsSets,
  presets,
  filter,
  selected,
  onToggle,
}) => {
  const { t } = useTranslation();
  const { disguiseArtist, disguiseAlbum } = useDisguiseMode();

  if (loading) {
    return (
      <div className="flex min-h-[160px] items-center justify-center">
        <Loader2 className="w-5 h-5 text-zinc-500 animate-spin" />
      </div>
    );
  }
  if (lyricsSets.length === 0) {
    return <p className="flex min-h-[160px] items-center justify-center text-center text-sm text-zinc-500">{t('lyric.noAlbumsAvailable')}</p>;
  }

  const needle = filter.toLowerCase().trim();
  const filtered = lyricsSets
    .filter(
      (ls) =>
        !needle ||
        (ls.artist_name || '').toLowerCase().includes(needle) ||
        (ls.album || '').toLowerCase().includes(needle),
    )
    .sort((a, b) => {
      const cmp = (a.artist_name || '').localeCompare(b.artist_name || '', undefined, {
        sensitivity: 'base',
      });
      return cmp !== 0
        ? cmp
        : (a.album || '').localeCompare(b.album || '', undefined, { sensitivity: 'base' });
    });

  if (filtered.length === 0) {
    return (
      <p className="text-zinc-500 text-sm text-center py-4">
        {t('lyric.noAlbumsMatch', { filter })}
      </p>
    );
  }

  return (
    <>
      {filtered.map((ls) => {
        const preset = presets.get(ls.id);
        const badge = PRESET_BADGE[getPresetStatus(preset)];
        return (
          <label
            key={ls.id}
            className={`flex items-center gap-3 px-3 py-2 rounded-lg cursor-pointer transition-colors ${selected.has(ls.id) ? 'bg-pink-500/10 border border-pink-500/20' : 'bg-white/5 border border-transparent hover:bg-white/10'}`}
          >
            <Toggle
              size="sm"
              accent="pink"
              checked={selected.has(ls.id)}
              onChange={() => onToggle(ls.id)}
              aria-label={t('lyric.selectAlbum')}
            />
            <div className="flex-1 min-w-0">
              <div className="flex items-center gap-2">
                <span className="text-sm text-white truncate">
                  {disguiseArtist(ls.artist_name || '')}
                </span>
                <span className="text-[10px] text-zinc-600">—</span>
                <span className="text-sm text-zinc-700 dark:text-zinc-300 truncate">
                  {disguiseAlbum(ls.album || '') || 'Top Songs'}
                </span>
                <span
                  className={`text-[9px] font-bold px-1.5 py-0.5 rounded flex-shrink-0 ${badge.color}`}
                >
                  {badge.icon} {badge.label}
                </span>
              </div>
              <div className="flex items-center gap-2 mt-0.5">
                {preset?.adapter_path && (
                  <span
                    className="text-[9px] text-zinc-600 truncate max-w-[120px]"
                    data-tooltip={preset.adapter_path}
                  >
                    🔌 {preset.adapter_path.split(/[\\/]/).pop()}
                  </span>
                )}
                {preset?.reference_track_path && (
                  <span
                    className="text-[9px] text-zinc-600 truncate max-w-[120px]"
                    data-tooltip={preset.reference_track_path}
                  >
                    🎵 {preset.reference_track_path.split(/[\\/]/).pop()}
                  </span>
                )}
              </div>
            </div>
          </label>
        );
      })}
    </>
  );
};
