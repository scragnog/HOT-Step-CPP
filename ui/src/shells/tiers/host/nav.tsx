import { useLayoutEffect, type MouseEvent, type ReactNode } from 'react';
import { ClassicPage, openInStudio } from '../../../skin-api';
import { useScreen } from '../app/shell/screens.ts';

/** Keep the Tiers header above the classic training page, outside the scoped page CSS. */
export function TiersNav({ children }: { children: ReactNode }) {
  const screen = useScreen(s => s.name);
  const training = screen === 'Training';
  useLayoutEffect(() => {
    const page = document.querySelector<HTMLElement>('[data-shell="tiers"] .tiers-page');
    const other = page?.querySelector<HTMLElement>('#other');
    if (!page || !other) return;
    const height = page.style.height, minHeight = page.style.minHeight, overflow = page.style.overflow;
    if (training) { page.style.height = 'auto'; page.style.minHeight = '0'; page.style.overflow = 'visible'; other.hidden = true; }
    return () => { page.style.height = height; page.style.minHeight = minHeight; page.style.overflow = overflow; };
  }, [training]);

  const navigate = (event: MouseEvent<HTMLDivElement>) => {
    const target = event.target;
    if (!(target instanceof Element)) return;
    const button = target.closest<HTMLElement>('[data-goto], .top [data-nav]');
    const name = button?.dataset.goto ?? button?.dataset.nav;
    if (name === 'Training' && training) { event.stopPropagation(); return; }
    if (name === 'Library' || name === 'Studios' || name === 'Settings') {
      event.stopPropagation();
      openInStudio(name === 'Library' ? 'library' : name === 'Settings' ? 'settings' : 'stem', '');
    }
  };
  return (
    <div onClickCapture={navigate} style={training ? { display: 'flex', flexDirection: 'column', height: '100dvh' } : undefined}>
      {children}
      {training && <ClassicPage view="training-studio" className="flex-1 min-h-0" />}
    </div>
  );
}
