// SidebarNav.tsx — navigation items and availability rules for the sidebar.

import React from 'react';
import {
  Disc,
  Library,
  Mic,
  Guitar,
  Paintbrush,
  Scissors,
  Layers,
  Blocks,
  Settings,
  Power,
  RotateCcw,
  Sun,
  Moon,
  Sparkles,
  Wand2,
  Zap,
  Piano,
  GraduationCap,
  GitCompare,
} from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { useJobBadge } from '@/hooks/useJobProgress';
import { HintButton } from '@/components/shared/controls/HintButton';
import { useStudioAvailable } from './sidebarNavModel';

export interface SidebarNavProps {
  activeView: string;
  isExpanded: boolean;
  onNav: (view: string) => void;
  onQuit: () => void;
  onRestart?: () => void;
  theme: 'dark' | 'light';
  onToggleTheme?: () => void;
  showAssistant: boolean;
  onToggleAssistant?: () => void;
}

export const SidebarNav: React.FC<SidebarNavProps> = ({
  activeView,
  isExpanded,
  onNav,
  onQuit,
  onRestart,
  theme,
  onToggleTheme,
  showAssistant,
  onToggleAssistant,
}) => {
  const { t } = useTranslation();
  const jobBadge = useJobBadge();
  const available = useStudioAvailable();
  return (
    <nav className="flex-1 flex flex-col min-h-0 w-full min-w-0">
      {/* Items scroll on short screens; the account/actions footer below stays
          pinned so Theme/Assistant/Restart/Quit are always reachable. */}
      <div className="flex-1 min-h-0 overflow-y-auto sidebar-scroll flex flex-col gap-2 short:gap-1 w-full min-w-0 px-3 pb-2">
        {/* ── Create section — framed by pink bars ── */}
        {isExpanded && <div className="h-[3px] flex-shrink-0 bg-pink-500/40 mx-1 mt-1" />}
        {isExpanded && (
          <div className="text-center -mb-1 flex-shrink-0">
            <span className="text-[1.2rem] font-bold text-pink-600 dark:text-pink-400 tracking-wide">
              {t('sidebar.createSection')}
            </span>
          </div>
        )}
        <NavItem
          icon={<Wand2 size={20} />}
          label={t('sidebar.instaGen')}
          info={t(
            'sidebar.instaGenInfo',
            'Pick genres and let Auto-Gen write the style, lyrics and metadata, then queue the song.',
          )}
          active={activeView === 'insta-gen'}
          onClick={() => onNav('insta-gen')}
          isExpanded={isExpanded}
        />
        <NavItem
          icon={<Disc size={20} />}
          label={t('sidebar.create')}
          info={t(
            'sidebar.createInfo',
            'Full manual generation: write the style and lyrics, set music parameters by hand and queue the render.',
          )}
          active={activeView === 'create'}
          onClick={() => onNav('create')}
          isExpanded={isExpanded}
          badge={jobBadge}
        />
        {isExpanded && <div className="h-[3px] flex-shrink-0 bg-pink-500/40 mx-1" />}
        {!isExpanded && <div className="h-px flex-shrink-0 bg-white/5 mx-2" />}
        <div className={`flex-shrink-0 ${isExpanded ? 'mb-1' : 'mb-0'}`} />
        <NavItem
          icon={<Library size={20} />}
          label={t('sidebar.library')}
          info={t(
            'sidebar.libraryInfo',
            'Every generated or imported song, with playback, search, publishing and cleanup tools.',
          )}
          active={activeView === 'library'}
          onClick={() => onNav('library')}
          isExpanded={isExpanded}
        />
        <NavItem
          icon={<Mic size={20} />}
          label={t('sidebar.lyricStudio')}
          info={t(
            'sidebar.lyricStudioInfo',
            'Write lyrics with an LLM, manage artists and albums, and send lyrics to Custom-Gen.',
          )}
          active={activeView === 'lyric-studio'}
          onClick={() => onNav('lyric-studio')}
          isExpanded={isExpanded}
        />

        {available('cover-studio') && (
          <NavItem
            icon={<Guitar size={20} />}
            label={t('sidebar.coverStudio')}
            info={t(
              'sidebar.coverStudioInfo',
              'Make a cover, audio transform or repaint from a source recording.',
            )}
            active={activeView === 'cover-studio'}
            onClick={() => onNav('cover-studio')}
            isExpanded={isExpanded}
          />
        )}

        {available('repaint') && (
          <NavItem
            icon={<Paintbrush size={20} />}
            label={t('sidebar.repaint')}
            info={t(
              'sidebar.repaintInfo',
              'Regenerate a chosen time region of a track and keep the rest untouched.',
            )}
            active={activeView === 'repaint'}
            onClick={() => onNav('repaint')}
            isExpanded={isExpanded}
          />
        )}

        <NavItem
          icon={<Scissors size={20} />}
          label={t('sidebar.stemStudio')}
          info={t(
            'sidebar.stemStudioInfo',
            'Split a track into vocals, drums, bass and other stems, and preview the mix.',
          )}
          active={activeView === 'stem-studio'}
          onClick={() => onNav('stem-studio')}
          isExpanded={isExpanded}
        />

        <NavItem
          icon={<GitCompare size={20} />}
          label={t('sidebar.compare')}
          info={t(
            'sidebar.compareInfo',
            'Play two or more takes against one playhead, flip between them and score them.',
          )}
          active={activeView === 'compare-studio'}
          onClick={() => onNav('compare-studio')}
          isExpanded={isExpanded}
        />

        {available('stem-builder') && (
          <NavItem
            icon={<Layers size={20} />}
            label={t('sidebar.stemBuilder')}
            info={t(
              'sidebar.stemBuilderInfo',
              'Generate a new instrument stem over an existing backing track.',
            )}
            active={activeView === 'stem-builder'}
            onClick={() => onNav('stem-builder')}
            isExpanded={isExpanded}
          />
        )}

        {available('song-builder') && (
          <NavItem
            icon={<Blocks size={20} />}
            label={t('sidebar.songBuilder')}
            info={t(
              'sidebar.songBuilderInfo',
              'Build a song one section at a time, choosing the best take for each section.',
            )}
            active={activeView === 'song-builder'}
            onClick={() => onNav('song-builder')}
            isExpanded={isExpanded}
          />
        )}

        {available('storm') && (
          <NavItem
            icon={<Zap size={20} />}
            label={t('sidebar.storm')}
            info={t(
              'sidebar.stormInfo',
              'Stream music live in back-to-back slots, changing the settings for the next slot.',
            )}
            active={activeView === 'storm'}
            onClick={() => onNav('storm')}
            isExpanded={isExpanded}
          />
        )}

        <NavItem
          icon={<Piano size={20} />}
          label={t('sidebar.midiStudio')}
          info={t(
            'sidebar.midiStudioInfo',
            'Transcribe a track into multi-instrument MIDI, or play and export MIDI files.',
          )}
          active={activeView === 'midi-studio'}
          onClick={() => onNav('midi-studio')}
          isExpanded={isExpanded}
        />

        {available('training-studio') && (
          <NavItem
            icon={<GraduationCap size={20} />}
            label={t('sidebar.trainingStudio')}
            info={t(
              'sidebar.trainingStudioInfo',
              'Label a dataset and train a style adapter on your own GPU.',
            )}
            active={activeView === 'training-studio'}
            onClick={() => onNav('training-studio')}
            isExpanded={isExpanded}
          />
        )}

        <NavItem
          icon={<Settings size={20} />}
          label={t('sidebar.settings')}
          info={t(
            'sidebar.settingsInfo',
            'Configure the engine, models, storage, AI services and other app options.',
          )}
          active={activeView === 'settings'}
          onClick={() => onNav('settings')}
          isExpanded={isExpanded}
        />
      </div>

      {/* Pinned footer — always on screen, even when the nav list scrolls. */}
      <div
        className={`flex-shrink-0 w-full min-w-0 px-3 pt-2 border-t border-zinc-200/70 dark:border-white/5 flex flex-col gap-2 ${isExpanded ? 'short:grid short:grid-cols-4 short:gap-1' : 'short:grid short:grid-cols-2 short:gap-1'}`}
      >
        {onToggleTheme && (
          <HintButton
            label={
              theme === 'dark' ? t('sidebar.theme.switchToLight') : t('sidebar.theme.switchToDark')
            }
            info={t('sidebar.theme.toggleInfo', 'Switches the whole app between light and dark colours.')}
            ariaLabel={
              theme === 'dark' ? t('sidebar.theme.switchToLight') : t('sidebar.theme.switchToDark')
            }
            onClick={onToggleTheme}
            rootClassName="w-full flex-shrink-0"
            className={`w-full flex-shrink-0 rounded-xl flex items-center gap-3 transition-all duration-200
              ${isExpanded ? 'px-3 py-2.5 short:py-1.5 justify-start short:justify-center short:px-0' : 'aspect-square justify-center'}
              text-zinc-500 hover:text-black dark:hover:text-white hover:bg-zinc-100 dark:hover:bg-white/5`}
          >
            <div className="flex-shrink-0">
              {theme === 'dark' ? <Sun size={20} /> : <Moon size={20} />}
            </div>
            {isExpanded && (
              <span className="text-sm font-medium truncate min-w-0 short:hidden">
                {theme === 'dark' ? t('sidebar.theme.lightMode') : t('sidebar.theme.darkMode')}
              </span>
            )}
          </HintButton>
        )}

        {/* Assistant toggle */}
        {onToggleAssistant && (
          <HintButton
            label={showAssistant ? t('sidebar.assistant.hide') : t('sidebar.assistant.show')}
            info={t(
              'sidebar.assistant.info',
              'Opens or closes the Assistant chat panel on the right side of the window.',
            )}
            ariaLabel={showAssistant ? t('sidebar.assistant.hide') : t('sidebar.assistant.show')}
            onClick={onToggleAssistant}
            rootClassName="w-full flex-shrink-0"
            className={`
              w-full flex-shrink-0 rounded-xl flex items-center gap-3 transition-all duration-200
              ${isExpanded ? 'px-3 py-2.5 short:py-1.5 justify-start short:justify-center short:px-0' : 'aspect-square justify-center'}
              ${
                showAssistant
                  ? 'bg-pink-500/10 text-pink-400 hover:bg-pink-500/15'
                  : 'text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300 hover:bg-white/5'
              }
            `}
          >
            <div className="flex-shrink-0">
              <Sparkles size={20} />
            </div>
            {isExpanded && (
              <span className="text-sm font-medium truncate min-w-0 short:hidden">
                {t('sidebar.assistant.label')}
              </span>
            )}
          </HintButton>
        )}

        {/* Restart */}
        {onRestart && (
          <HintButton
            label={t('sidebar.restartTitle')}
            info={t(
              'sidebar.restartInfo',
              'Restarts the server and engine. The app reconnects when the server is back.',
            )}
            ariaLabel={t('sidebar.restartTitle')}
            onClick={onRestart}
            rootClassName="w-full flex-shrink-0"
            className={`
              w-full flex-shrink-0 rounded-xl flex items-center gap-3 transition-all duration-200 text-amber-400 hover:text-amber-300 hover:bg-amber-500/10
              ${isExpanded ? 'px-3 py-2.5 short:py-1.5 justify-start short:justify-center short:px-0' : 'aspect-square justify-center'}
            `}
          >
            <div className="flex-shrink-0">
              <RotateCcw size={20} />
            </div>
            {isExpanded && (
              <span className="text-sm font-medium truncate min-w-0 short:hidden">
                {t('sidebar.restart')}
              </span>
            )}
          </HintButton>
        )}

        {/* Quit / Shutdown */}
        <HintButton
          label={t('sidebar.quitTitle')}
          info={t('sidebar.quitInfo', 'Stops the engine and all servers, and closes the app.')}
          ariaLabel={t('sidebar.quitTitle')}
          onClick={onQuit}
          rootClassName="w-full flex-shrink-0"
          className={`
            w-full flex-shrink-0 rounded-xl flex items-center gap-3 transition-all duration-200 text-red-400 hover:text-red-300 hover:bg-red-500/10
            ${isExpanded ? 'px-3 py-2.5 short:py-1.5 justify-start short:justify-center short:px-0' : 'aspect-square justify-center'}
          `}
        >
          <div className="flex-shrink-0">
            <Power size={20} />
          </div>
          {isExpanded && (
            <span className="text-sm font-medium truncate min-w-0 short:hidden">
              {t('sidebar.quit')}
            </span>
          )}
        </HintButton>
      </div>
    </nav>
  );
};

interface NavItemProps {
  icon: React.ReactNode;
  label: string;
  /** The hover card's explanation of what the studio does. */
  info: string;
  active?: boolean;
  onClick: () => void;
  isExpanded?: boolean;
  /** Live job badge, e.g. "2 · 43%". */
  badge?: string | null;
}

const NavItem: React.FC<NavItemProps> = ({ icon, label, info, active, onClick, isExpanded, badge }) => (
  <HintButton
    label={label}
    info={info}
    ariaLabel={label}
    onClick={onClick}
    rootClassName="w-full flex-shrink-0"
    className={`
      w-full flex-shrink-0 rounded-xl flex items-center gap-3 transition-all duration-200 group relative overflow-hidden
      ${isExpanded ? 'px-3 py-2.5 short:py-1.5 justify-start' : 'aspect-square justify-center'}
      ${active ? 'bg-zinc-100 dark:bg-white/10 text-black dark:text-white' : 'text-zinc-500 hover:text-black dark:hover:text-white hover:bg-zinc-100 dark:hover:bg-white/5'}
    `}
  >
    {active && (
      <div className="absolute left-0 top-1/2 -translate-y-1/2 h-8 w-1 bg-pink-500 rounded-r-full"></div>
    )}
    <div className="flex-shrink-0">{icon}</div>
    {isExpanded && <span className="text-sm font-medium truncate min-w-0">{label}</span>}
    {badge &&
      (isExpanded ? (
        <span className="ml-auto flex-shrink-0 px-1.5 py-0.5 rounded-full bg-pink-500 text-white text-[10px] font-semibold tabular-nums whitespace-nowrap">
          {badge}
        </span>
      ) : (
        <span
          className="absolute top-1 right-1 w-2.5 h-2.5 rounded-full bg-pink-500 animate-pulse"
          aria-hidden="true"
        />
      ))}
  </HintButton>
);
