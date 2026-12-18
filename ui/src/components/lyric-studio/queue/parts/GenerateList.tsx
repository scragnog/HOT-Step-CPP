/**
 * GenerateList.tsx — the "Generate Lyrics" mode's profile list.
 *
 * Split out of `QueuePanel.tsx`. One row per profile, with
 * its existing generation count and, in fill mode, how many songs the run
 * would add. The threshold filter is passed in already parsed.
 */

import React from 'react';
import { useTranslation } from 'react-i18next';
import { Toggle } from '@/components/shared/controls/Toggle';
import { useDisguiseMode } from '@/hooks/useDisguiseMode';
import { formatDay } from '@/utils/format/dateUtils';
import { plural } from '@/utils/format/plural';
import type { LyricsSet, Profile } from '@/services/lireekApi';

export interface GenerateListProps {
  profiles: Profile[];
  lyricsSets: LyricsSet[];
  selected: Set<number>;
  onToggle: (id: number) => void;
  /** Generations per profile id. */
  genCounts: Map<number, number>;
  fillMode: boolean;
  fillTarget: number;
  /** `parseThreshold` of the mode's filter box; null means no filter. */
  threshold: number | null;
}

export const GenerateList: React.FC<GenerateListProps> = ({
  profiles,
  lyricsSets,
  selected,
  onToggle,
  genCounts,
  fillMode,
  fillTarget,
  threshold,
}) => {
  const { t } = useTranslation();
  const { disguiseArtist, disguiseAlbum } = useDisguiseMode();

  if (profiles.length === 0) {
    return <p className="text-zinc-500 text-sm text-center py-4">{t('lyric.noProfilesAvailable')}</p>;
  }

  const filtered = profiles.filter(
    (profile) => threshold == null || (genCounts.get(profile.id) || 0) < threshold,
  );

  if (filtered.length === 0) {
    return (
      <p className="text-zinc-500 text-sm text-center py-4">
        {threshold != null
          ? `All ${profiles.length} profiles have ≥ ${threshold} ${plural(threshold, 'generation')} — try a higher threshold`
          : 'No profiles match'}
      </p>
    );
  }

  return (
    <>
      {filtered.map((profile) => {
        const ls = lyricsSets.find((l) => l.id === profile.lyrics_set_id);
        const genCt = genCounts.get(profile.id) || 0;
        return (
          <label
            key={profile.id}
            className={`flex items-center gap-3 px-3 py-2 rounded-lg cursor-pointer transition-colors ${selected.has(profile.id) ? 'bg-green-500/10 border border-green-500/20' : 'bg-white/5 border border-transparent hover:bg-white/10'}`}
          >
            <Toggle
              size="sm"
              accent="pink"
              checked={selected.has(profile.id)}
              onChange={() => onToggle(profile.id)}
              aria-label={t('lyric.selectProfile')}
            />
            <div className="flex-1 min-w-0">
              <div className="flex items-center gap-2">
                <span className="text-sm text-white truncate">
                  {disguiseAlbum(ls?.album || '') || 'Unknown Album'} —{' '}
                  {disguiseArtist(ls?.artist_name || '?')}
                </span>
                <span
                  className={`text-[9px] font-bold px-1.5 py-0.5 rounded flex-shrink-0 ${genCt === 0 ? 'bg-red-900/30 text-red-400' : genCt < 3 ? 'bg-amber-900/30 text-amber-400' : 'bg-green-900/30 text-green-400'}`}
                >
                  {genCt} {plural(genCt, 'gen')}
                </span>
                {fillMode &&
                  selected.has(profile.id) &&
                  (() => {
                    const need = Math.max(0, fillTarget - genCt);
                    return need > 0 ? (
                      <span className="text-[9px] font-bold px-1.5 py-0.5 rounded bg-green-900/30 text-green-400 flex-shrink-0">
                        +{need}
                      </span>
                    ) : (
                      <span className="text-[9px] font-bold px-1.5 py-0.5 rounded bg-zinc-100 dark:bg-zinc-800 text-zinc-500 flex-shrink-0">
                        ✓ full
                      </span>
                    );
                  })()}
              </div>
              <span className="text-[10px] text-zinc-500">
                {profile.provider}/{profile.model} · {formatDay(profile.created_at)}
              </span>
            </div>
          </label>
        );
      })}
    </>
  );
};
