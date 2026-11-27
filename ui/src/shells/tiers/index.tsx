// The Tiers shell: the Create page from ui-next/, imported by scripts/import-tiers.mjs (IMPORT.md). app/, definitions/,
// derive/ and derive.ts are that import and are never edited here; host/ and this file are the hand-written layer.
// The root draws the concept's document skeleton (ui-next/index.html) inside .tiers-page, then mounts the page in
// #app once the skeleton is in the document, because the page portals into it by id. The page scrolls itself
// (host/page.css), and its features' listeners are attached only while it is mounted (host/events.ts).

import { useEffect, useState } from 'react';
import './host/reset.css';
import './app/styles/index.ts';
import './app/i18n/index.ts';
import './host/page.css';
import { mountListeners } from './host/events.ts';
import { App } from './app/App.tsx';
import { Bridge } from './host/bridge.tsx';
import { TiersLanguage } from './host/language.tsx';
import { TiersNav } from './host/nav.tsx';

// Vite hoists eager glob imports. Register services before loading the features and parts.
import.meta.glob('./host/services/index.ts', { eager: true });
// Skip startup subscribers for the unavailable build, recording and reference services.
import.meta.glob([
  './app/features/*.{ts,tsx}',
  '!./app/features/instruments-3c.ts',
  '!./app/features/references.ts',
], { eager: true });
import.meta.glob('./app/parts/*.tsx', { eager: true });

export default function TiersShell() {
  const [page, setPage] = useState<HTMLDivElement | null>(null);
  /* the features' document and window listeners hear the page only while it is mounted (host/events.ts) */
  useEffect(() => { mountListeners(true); return () => mountListeners(false); }, []);
  return (
    <TiersNav>
    <TiersLanguage />
    <div className="tiers-page" ref={setPage}>
      <Bridge />
      <a className="skip" href="#prompt"></a>
      <header className="top"></header>
      <div className="app" id="app">{page ? <App /> : null}</div>
      <section className="other" id="other" hidden></section>
      <div className="drawer-scrim" id="drawerScrim" hidden></div>
      <div className="fl" id="pickerWrap" hidden role="dialog" aria-modal="true"></div>
      <div id="menu" className="menu" hidden role="menu"></div>
      <div id="pop" className="pop" hidden></div>
      <div className="score-modal" id="scoreModal" hidden></div>
      <div className="eng-panel" id="engPanel" role="dialog" hidden></div>
      <div className="logs" id="logs" hidden role="region"></div>
      <div className="player" id="player" hidden></div>
      <div className="toast" id="toast" hidden></div>
      <div className="sr-only" id="say" aria-live="polite"></div>
      <div id="dd" hidden role="listbox"></div>
    </div>
    </TiersNav>
  );
}
