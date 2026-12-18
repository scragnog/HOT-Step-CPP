// MobileBar.tsx — the compact bar below 1024px: drawer, logo, playlist, settings.
//
// The desktop section row is hidden at this width; this is the whole bar. Moved
// out of GlobalParamBar.
import React from 'react';
import { useTranslation } from 'react-i18next';
import { ListMusic, Menu, Settings } from 'lucide-react';

export interface MobileBarProps {
  onOpenNav?: () => void;
  onOpenPlaylist?: () => void;
  playlistCount: number;
  onOpenSettings: () => void;
}

export const MobileBar: React.FC<MobileBarProps> = ({
  onOpenNav,
  onOpenPlaylist,
  playlistCount,
  onOpenSettings,
}) => {
  const { t } = useTranslation();

  return (
    <div className="hidden max-[1023px]:flex portrait:flex items-center gap-3 px-3 py-2">
      <button
        onClick={onOpenNav}
        className="p-2 rounded-lg hover:bg-zinc-100 dark:hover:bg-white/10 text-zinc-600 dark:text-zinc-400 transition-colors"
        aria-label={t('app.openNav')}
        data-tooltip={t('app.openNav')}
      >
        <Menu size={20} />
      </button>
      <img
        src="/logo.webp"
        alt="HOT-Step"
        style={{ height: '28px' }}
        className="w-auto object-contain"
        draggable={false}
      />
      <div className="flex-1" />
      <button
        onClick={onOpenPlaylist}
        className="relative p-2 rounded-lg bg-zinc-200 dark:bg-white/5 hover:bg-zinc-300 dark:hover:bg-white/10 text-zinc-600 dark:text-zinc-400 transition-colors"
        aria-label={t('playlist.title')}
        data-tooltip={t('playlist.title')}
      >
        <ListMusic size={20} />
        {playlistCount > 0 && (
          <span className="absolute -top-1 -right-1 min-w-[14px] h-[14px] px-0.5 flex items-center justify-center rounded-full bg-pink-500 text-white text-[8px] font-bold">
            {playlistCount}
          </span>
        )}
      </button>
      <button
        onClick={onOpenSettings}
        className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-zinc-100 dark:bg-white/10 hover:bg-zinc-200 dark:hover:bg-white/15 text-zinc-600 dark:text-zinc-400 transition-colors text-[12px] font-semibold"
        aria-label={t('globalBar.mobileSettingsTitle')}
      >
        <Settings size={14} />
        {t('globalBar.mobileSettingsTitle')}
      </button>
    </div>
  );
};
