// GenerationStatusBadge.tsx — whether these lyrics have produced a track, and
// whether one was kept.
//
// "Kept" is the one that matters: a version was downloaded, so generating again
// only adds another good take to choose between. "Generated" means a track was
// made but nothing was kept — worth another roll. Both markers survive the audio
// being deleted, which is what normally happens once a track has been kept.

import React from 'react';
import { useTranslation } from 'react-i18next';
import { Download, Music2 } from 'lucide-react';
import type { Generation } from '@/services/lireekApi';
import { formatDay } from '@/utils/format/dateUtils';

export const GenerationStatusBadge: React.FC<{ gen: Generation }> = ({ gen }) => {
  const { t } = useTranslation();
  const kept = gen.download_count ?? 0;
  const made = gen.audio_generated_count ?? 0;

  if (kept > 0) {
    const first = gen.first_downloaded_at
      ? ` ${t('lyric.badgeFirstOn', { date: formatDay(gen.first_downloaded_at) })}`
      : '';
    return (
      <span
        data-tooltip={t('lyric.badgeKeptHint', { count: kept }) + first}
        className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-emerald-500/25 text-emerald-300 ring-1 ring-emerald-400/30 flex items-center gap-1"
      >
        <Download className="w-2.5 h-2.5" />
        {t('lyric.badgeKept')}
        {kept > 1 ? ` ×${kept}` : ''}
      </span>
    );
  }

  if (made > 0) {
    return (
      <span
        data-tooltip={t('lyric.badgeGeneratedHint', { count: made })}
        className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-amber-500/15 text-amber-300/90 flex items-center gap-1"
      >
        <Music2 className="w-2.5 h-2.5" />
        {t('lyric.badgeGenerated')}
        {made > 1 ? ` ×${made}` : ''}
      </span>
    );
  }

  return null;
};
