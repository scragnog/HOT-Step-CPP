// The theme switch, on the host's theme (skin-api useTheme). It replaces the concept's shell/Theme.tsx, which kept its
// own choice in storage and set data-theme on <html>: in the app the host owns the mode and puts .dark on <html>, and
// the imported tokens follow that (IMPORT.md). Same markup, words and keys as the concept's.

import type { KeyboardEvent, ReactNode } from 'react';
import { useTheme } from '../../../skin-api';
import { ui, useSay } from '../app/i18n/index.ts';
import { tiersPage } from './page.ts';

const THEMES = ['system', 'light', 'dark'] as const;
type Mode = (typeof THEMES)[number];
const ICON: Record<Mode, ReactNode> = {
  system: <><rect x="3" y="4" width="18" height="12" rx="2" /><path d="M8 20h8M12 16v4" /></>,
  light: <><circle cx="12" cy="12" r="4" /><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" /></>,
  dark: <path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z" />,
};

export function Theme() {
  const say = useSay(), { mode, setMode } = useTheme();
  const choose = (n: Mode) => {
    if (n === mode) return;
    /* no colour transitions while the theme changes (10-topbar.css .theme-switching) */
    const page = tiersPage(); page.classList.add('theme-switching');
    setMode(n);
    requestAnimationFrame(() => requestAnimationFrame(() => page.classList.remove('theme-switching')));
  };
  const key = (e: KeyboardEvent<HTMLDivElement>) => {
    const i = THEMES.indexOf(mode), j = ({ ArrowRight: i + 1, ArrowDown: i + 1, ArrowLeft: i - 1, ArrowUp: i - 1, Home: 0, End: 2 } as Record<string, number>)[e.key];
    if (j === undefined) return; e.preventDefault();
    const n = THEMES[(j + 3) % 3]; choose(n); document.querySelector<HTMLElement>(`#themeSeg [data-themeset="${n}"]`)?.focus();
  };
  return (
    <div className="theme-seg" id="themeSeg" role="radiogroup" aria-label={say(ui('theme'))} onKeyDown={key}>
      {THEMES.map(n => (
        <button key={n} type="button" role="radio" data-themeset={n} aria-checked={n === mode} tabIndex={n === mode ? 0 : -1}
          aria-label={say(ui(n === 'system' ? 'theme.system.label' : `theme.${n}`))} title={say(n === 'system' ? ui('theme.system.title') : ui('theme.title', { name: ui(`theme.${n}`) }))} onClick={() => choose(n)}>
          <svg className="ico" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{ICON[n]}</svg>
        </button>
      ))}
    </div>
  );
}
