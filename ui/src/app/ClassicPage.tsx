// ClassicPage.tsx — a classic page inside a shell's own frame, for the pages a shell has not
// built yet. Lazy: the page's code downloads only when the shell renders it. Only pages that
// take no props are listed; Library, Create, Cover Studio, Storm, Insta-Gen and Settings
// need App.tsx handlers, so a shell uses openInStudio() or a reload into classic for those.

import React, { Suspense, lazy } from 'react';
import { I18nextProvider } from 'react-i18next';
import hostI18n from '../i18n';
import { ErrorBoundary } from '@/components/shared/feedback/ErrorBoundary';

const PAGES = {
  'training-studio': lazy(() =>
    import('../components/training-studio/TrainingStudio').then((m) => ({
      default: m.TrainingStudio,
    })),
  ),
  'lyric-studio': lazy(() =>
    import('../components/lyric-studio/LyricStudioV2').then((m) => ({
      default: m.LyricStudioV2,
    })),
  ),
  'stem-studio': lazy(() =>
    import('../components/stem-studio/StemStudio').then((m) => ({ default: m.StemStudio })),
  ),
  'stem-builder': lazy(() =>
    import('../components/stem-builder/StemBuilder').then((m) => ({ default: m.StemBuilder })),
  ),
  'midi-studio': lazy(() =>
    import('../components/midi-studio/MidiStudio').then((m) => ({ default: m.MidiStudio })),
  ),
  'compare-studio': lazy(() =>
    import('../components/compare-studio/CompareStudio').then((m) => ({
      default: m.CompareStudio,
    })),
  ),
  repaint: lazy(() =>
    import('../components/repaint-studio/RepaintStudio').then((m) => ({
      default: m.RepaintStudio,
    })),
  ),
  'song-builder': lazy(() =>
    import('../components/song-builder/SongBuilder').then((m) => ({ default: m.SongBuilder })),
  ),
} satisfies Record<string, React.ComponentType>;

export type ClassicPageView = keyof typeof PAGES;

export const ClassicPage: React.FC<{ view: ClassicPageView; className?: string }> = ({
  view,
  className,
}) => {
  const Page = PAGES[view];
  // Classic pages style themselves with Tailwind classes and `dark:`, which follow <html>.
  // `contain` keeps their absolutely positioned bits inside this box.
  return (
    <div
      className={`classic-page relative flex flex-col overflow-hidden bg-white dark:bg-black text-zinc-900 dark:text-zinc-100 ${className ?? ''}`}
      style={{ contain: 'layout paint' }}
    >
      {/* the host's instance: a shell may init its own over react-i18next's default */}
      <I18nextProvider i18n={hostI18n}>
        <ErrorBoundary>
          <Suspense fallback={null}>
            <Page />
          </Suspense>
        </ErrorBoundary>
      </I18nextProvider>
    </div>
  );
};
