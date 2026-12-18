// paletteViews.ts — the views the command palette can jump to.
// Split out of CommandPalette.tsx so that file exports components only
// (react-refresh/only-export-components).

/** Views from the sidebar, with their i18n label keys. */
export const PALETTE_VIEWS: ReadonlyArray<{ view: string; labelKey: string }> = [
  { view: 'insta-gen', labelKey: 'sidebar.instaGen' },
  { view: 'create', labelKey: 'sidebar.create' },
  { view: 'library', labelKey: 'sidebar.library' },
  { view: 'lyric-studio', labelKey: 'sidebar.lyricStudio' },
  { view: 'cover-studio', labelKey: 'sidebar.coverStudio' },
  { view: 'repaint', labelKey: 'sidebar.repaint' },
  { view: 'stem-studio', labelKey: 'sidebar.stemStudio' },
  { view: 'compare-studio', labelKey: 'sidebar.compare' },
  { view: 'stem-builder', labelKey: 'sidebar.stemBuilder' },
  { view: 'song-builder', labelKey: 'sidebar.songBuilder' },
  { view: 'storm', labelKey: 'sidebar.storm' },
  { view: 'midi-studio', labelKey: 'sidebar.midiStudio' },
  { view: 'training-studio', labelKey: 'sidebar.trainingStudio' },
  { view: 'settings', labelKey: 'sidebar.settings' },
];
