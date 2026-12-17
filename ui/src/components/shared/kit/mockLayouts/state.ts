// state.ts — the one state object both shells read, and the two well/input class
// recipes the mocks' fields use. The context type is the mock's whole surface:
// settings, selection, playback and the song menu.

import { createContext, useContext } from 'react';
import {
  Settings,
} from 'lucide-react';
import { type Song } from './data';


export interface Settings {
  model: string;
  adapter: string;
  adapterScale: number;
  seed: string;
  steps: number;
  cfg: number;
  sampler: string;
  lm: boolean;
  lmModel: string;
  denoise: boolean;
  normalise: boolean;
  format: string;
}
export interface Mock {
  page: string;
  go: (p: string) => void;
  settings: Settings;
  set: (p: Partial<Settings>) => void;
  songs: Song[];
  coverSong: Song | null;
  sendToCover: (s: Song) => void;
  compare: Song[];
  addCompare: (s: Song) => void;
  generating: boolean;
  generate: () => void;
  playing: Song | null;
  play: (s: Song | null) => void;
  menu: { song: Song; x: number; y: number } | null;
  openMenu: (s: Song, el: HTMLElement) => void;
  closeMenu: () => void;
  menuSend: (to: string, s: Song) => void;
}
export const Ctx = createContext<Mock | null>(null);
export const useMock = (): Mock => {
  const mock = useContext(Ctx);
  if (!mock) throw new Error('useMock must be used inside Ctx.Provider');
  return mock;
};

export const field =
  'kit-well kit-mono w-full resize-none rounded-ctl p-3 text-sm text-ink outline-none placeholder:text-ink-muted/60 focus-visible:border-tint/60';
export const input =
  'kit-well kit-mono w-full rounded-ctl px-3 py-2 text-sm text-ink outline-none placeholder:text-ink-muted/60 focus-visible:border-tint/60';
