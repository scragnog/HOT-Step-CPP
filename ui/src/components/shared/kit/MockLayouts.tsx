// MockLayouts.tsx — clickable 1920x1080 mocks of the two UI Refresh layout
// options: A "Console" (icon rail, right Inspector, bottom dock) and B "Guided"
// (labelled grouped nav, Source / Shape / Render columns, Advanced drawer,
// Activity column). Kit parts and fake data only; nothing here reads the app.
// Nav, tabs, folds, drawer, dock and song menu really open and close; most
// fields are inert. Shared settings live in one state object so A and B show
// the same values. Test page only (see KitGallery).
//
// This file is the host: it owns the state and mounts one of the two shells
// from `mockLayouts/`.

import React, { useEffect, useRef, useState } from 'react';
import {
  X,
} from 'lucide-react';
import { Button } from './Button';
import { Tabs } from './Tabs';
import { type Song, SONGS, dur } from './mockLayouts/data';
import { type Settings, type Mock, Ctx } from './mockLayouts/state';
import { SongMenu } from './mockLayouts/blocks';
import { ConsoleLayout } from './mockLayouts/ShellConsole';
import { GuidedLayout } from './mockLayouts/ShellGuided';
import { useTheme } from '@/hooks/useTheme';
import { useEscapeKey } from '@/hooks/useEscapeKey';
import { Z } from '@/constants/zLayers';

// ---------- host ----------

export const MockLayouts: React.FC = () => {
  const [layout, setLayout] = useState<'A' | 'B'>('A');
  const [page, go] = useState('create');
  const [settings, setSettings] = useState<Settings>({
    model: 'xl',
    adapter: 'none',
    adapterScale: 1,
    seed: '',
    steps: 8,
    cfg: 7,
    sampler: 'euler',
    lm: true,
    lmModel: '1.7',
    denoise: false,
    normalise: true,
    format: 'wav',
  });
  const [songs, setSongs] = useState(SONGS);
  const [coverSong, setCoverSong] = useState<Song | null>(null);
  const [compare, setCompare] = useState<Song[]>([]);
  const [generating, setGenerating] = useState(false);
  const [playing, play] = useState<Song | null>(null);
  const [menu, setMenu] = useState<Mock['menu']>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(
    () => () => {
      if (timer.current) clearTimeout(timer.current);
    },
    [],
  );

  const mock: Mock = {
    page,
    go,
    settings,
    set: (p) => setSettings((s) => ({ ...s, ...p })),
    songs,
    coverSong,
    compare,
    generating,
    playing,
    play,
    menu,
    sendToCover: (s) => setCoverSong(s),
    addCompare: (s) => setCompare((c) => (c.some((x) => x.id === s.id) ? c : [...c, s].slice(-2))),
    generate: () => {
      setGenerating(true);
      timer.current = setTimeout(() => {
        setGenerating(false);
        setSongs((s) => [
          {
            id: Date.now(),
            title: `Take ${s.length + 1}`,
            meta: `${settings.steps} steps, seed ${settings.seed || 'random'}`,
            duration: dur(180),
          },
          ...s,
        ]);
      }, 3000);
    },
    openMenu: (s, el) => {
      const r = el.getBoundingClientRect();
      setMenu({
        song: s,
        x: Math.min(r.right - 208, window.innerWidth - 220),
        y: Math.min(r.bottom + 4, window.innerHeight - 260),
      });
    },
    closeMenu: () => setMenu(null),
    menuSend: (to, s) => {
      setMenu(null);
      if (to === 'cover') setCoverSong(s);
      go(to);
    },
  };

  const [full, setFull] = useState(false);
  const { theme, toggleTheme } = useTheme();
  useEscapeKey(() => setFull(false), full);
  const layoutTabs = (
    <Tabs
      aria-label="Layout option"
      value={layout}
      onChange={setLayout}
      items={[
        { value: 'A', label: 'A: Console' },
        { value: 'B', label: 'B: Guided' },
      ]}
    />
  );

  return (
    <Ctx.Provider value={mock}>
      <div className="mb-3 flex items-center gap-3 text-xs text-ink-muted">
        Layout {layoutTabs}
        <Button size="sm" variant="primary" onClick={() => setFull(true)}>
          Open at 1920x1080
        </Button>
        <span>
          Fake data only. The full-screen view is a fixed 1920x1080 canvas; Esc closes it.
        </span>
      </div>
      {!full && (
        <div className="kit-well flex h-24 items-center justify-center rounded-panel text-sm text-ink-muted">
          Open the mock full-screen to try it.
        </div>
      )}
      {full && (
        <div
          id="layout-mock"
          className={`fixed left-0 top-0 ${Z.overlay} h-[1080px] w-[1920px] overflow-hidden bg-surface-chassis text-ink`}
        >
          {layout === 'A' ? <ConsoleLayout /> : <GuidedLayout />}
          <div className={`fixed left-1/2 top-1.5 ${Z.notice} flex -translate-x-1/2 items-center gap-3 rounded-panel bg-surface-chassis/90 px-2 py-1 text-xs text-ink-muted`}>
            {layoutTabs}
            <Tabs
              aria-label="Theme"
              value={theme}
              onChange={(v) => v !== theme && toggleTheme()}
              items={[
                { value: 'dark', label: 'Dark' },
                { value: 'light', label: 'Light' },
              ]}
            />
            <Button size="sm" variant="secondary" onClick={() => setFull(false)}>
              <X size={14} /> Exit
            </Button>
          </div>
        </div>
      )}
      <SongMenu />
    </Ctx.Provider>
  );
};
