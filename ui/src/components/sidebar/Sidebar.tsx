// Sidebar.tsx — Left navigation sidebar
// Ported from hot-step-9000, simplified for current cpp feature set.

import React, { useEffect, useRef } from 'react';
import { createPortal } from 'react-dom';
import { LANDSCAPE_DESKTOP_QUERY } from '@/hooks/useMediaQuery';
import { useSheetFocus } from '@/hooks/useSheetFocus';
import { useLatest } from '@/hooks/useLatest';
import { X } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { usePersistedState } from '@/hooks/usePersistedState';
import { BackendToggle } from '@/components/global-bar/BackendToggle';
import { HintButton } from '@/components/shared/controls/HintButton';
import { SidebarNav } from './SidebarNav';
import { useStudioAvailable } from './sidebarNavModel';

interface SidebarProps {
  activeView: string;
  onViewChange: (view: string) => void;
  onQuit: () => void;
  onRestart?: () => void;
  theme?: 'dark' | 'light';
  onToggleTheme?: () => void;
  showAssistant?: boolean;
  onToggleAssistant?: () => void;
  /** Mobile drawer: controlled open state (ignored on desktop >= 1024px) */
  mobileOpen?: boolean;
  /** Called when the mobile drawer should close (backdrop tap, nav item tap, X button) */
  onMobileClose?: () => void;
}

// ── Main Sidebar component ──────────────────────────────────────────────────

export const Sidebar: React.FC<SidebarProps> = ({
  activeView,
  onViewChange,
  onQuit,
  onRestart,
  theme = 'dark',
  onToggleTheme,
  showAssistant = false,
  onToggleAssistant,
  mobileOpen = false,
  onMobileClose,
}) => {
  const { t } = useTranslation();
  const [isOpen, setIsOpen] = usePersistedState('hs-sidebar-open', true);

  // Switching to an engine that does not list the open studio moves to Custom-Gen.
  const available = useStudioAvailable();
  const activeAvailable = available(activeView);
  const onViewChangeRef = useLatest(onViewChange);
  useEffect(() => {
    if (!activeAvailable) onViewChangeRef.current('create');
  }, [activeAvailable, onViewChangeRef]);

  // Nav handler for mobile overlay: navigate then close the drawer
  const handleMobileNav = (view: string) => {
    onViewChange(view);
    onMobileClose?.();
  };

  const drawerRef = useRef<HTMLDivElement>(null);
  const onMobileCloseRef = useLatest(onMobileClose);

  // Drawer a11y: focus in on open, Escape closes, focus returns to the opener on close.
  useSheetFocus(mobileOpen, drawerRef, () => onMobileCloseRef.current?.());

  // Reset the drawer when the viewport crosses into the desktop layout (where it is hidden).
  useEffect(() => {
    const mq = window.matchMedia(LANDSCAPE_DESKTOP_QUERY);
    const onChange = (e: MediaQueryListEvent) => {
      if (e.matches) onMobileCloseRef.current?.();
    };
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
    // The ref is stable; its value is read only when the query changes.
  }, [onMobileCloseRef]);

  return (
    <>
      {/* ── Mobile overlay backdrop — shown behind drawer at narrow widths ── */}
      {/* Portaled to body: the disco wrapper around the sidebar sets will-change: transform,
          which makes position: fixed relative to that (hidden) wrapper instead of the viewport. */}
      {mobileOpen &&
        createPortal(
          <>
            <div
              className="fixed inset-0 bg-black/60 z-40 min-[1024px]:landscape:hidden"
              onClick={onMobileClose}
              aria-hidden="true"
            />
            {/* ── Mobile overlay drawer — slides in from the left ── */}
            <div
              ref={drawerRef}
              tabIndex={-1}
              role="dialog"
              aria-modal="true"
              aria-label="Navigation"
              data-hovercard-boundary
              className="outline-none fixed inset-y-0 left-0 z-50 min-[1024px]:landscape:hidden flex flex-col w-[240px] h-full bg-white dark:bg-suno-sidebar border-r border-zinc-200 dark:border-white/5 py-4 overflow-hidden hide-scrollbar"
            >
              {/* Close button */}
              <div className="mb-6 flex flex-shrink-0 items-center justify-between px-3">
                <span className="text-sm font-semibold text-zinc-500 dark:text-zinc-400 uppercase tracking-wider">
                  Menu
                </span>
                <button
                  className="w-8 h-8 rounded-lg bg-zinc-200 dark:bg-white/5 hover:bg-zinc-300 dark:hover:bg-white/10 flex items-center justify-center transition-all flex-shrink-0"
                  onClick={onMobileClose}
                  aria-label="Close navigation"
                >
                  <X size={16} className="text-zinc-600 dark:text-zinc-400" />
                </button>
              </div>
              <div className="px-3 mb-4 flex-shrink-0">
                <BackendToggle />
              </div>
              <SidebarNav
                activeView={activeView}
                isExpanded={true}
                onNav={handleMobileNav}
                onQuit={onQuit}
                onRestart={onRestart}
                theme={theme}
                onToggleTheme={onToggleTheme}
                showAssistant={showAssistant}
                onToggleAssistant={onToggleAssistant}
              />
            </div>
          </>,
          document.body,
        )}

      {/* ── Desktop sidebar — hidden at narrow widths ── */}
      <div
        data-hovercard-boundary
        className={[
          'flex flex-col h-full bg-white dark:bg-suno-sidebar border-r border-zinc-200 dark:border-white/5 flex-shrink-0 py-4 overflow-hidden hide-scrollbar transition-all duration-300',
          'max-[1023px]:hidden portrait:hidden',
          isOpen ? 'w-[200px]' : 'w-[72px]',
        ].join(' ')}
      >
        {/* Generation engine — directly under the logo (GlobalParamBar) */}
        <div className="px-3 mb-3 flex-shrink-0">
          <BackendToggle collapsed={!isOpen} />
        </div>

        {/* Collapse / Expand toggle */}
        <div
          className={`mb-6 flex flex-shrink-0 items-center ${isOpen ? 'px-3' : 'justify-center'}`}
        >
          <HintButton
            label={isOpen ? t('sidebar.collapse') : t('sidebar.expand')}
            info={t(
              'sidebar.collapseInfo',
              'Collapse the sidebar to icons only, or expand it to show names. The choice is saved in this browser.',
            )}
            ariaLabel={isOpen ? t('sidebar.collapse') : t('sidebar.expand')}
            onClick={() => setIsOpen(!isOpen)}
            rootClassName="flex-shrink-0"
            className="w-8 h-8 rounded-lg bg-zinc-200 dark:bg-white/5 hover:bg-zinc-300 dark:hover:bg-white/10 flex items-center justify-center transition-all flex-shrink-0"
          >
            <svg
              className={`w-4 h-4 text-zinc-600 dark:text-zinc-400 transition-transform duration-300 ${isOpen ? 'rotate-180' : ''}`}
              fill="none"
              stroke="currentColor"
              viewBox="0 0 24 24"
            >
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5l7 7-7 7" />
            </svg>
          </HintButton>
        </div>

        <SidebarNav
          activeView={activeView}
          isExpanded={isOpen}
          onNav={onViewChange}
          onQuit={onQuit}
          onRestart={onRestart}
          theme={theme}
          onToggleTheme={onToggleTheme}
          showAssistant={showAssistant}
          onToggleAssistant={onToggleAssistant}
        />
      </div>
    </>
  );
};
