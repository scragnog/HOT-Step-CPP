import type { Song } from '@/types';

// Inlined: the file could not be fetched from a server that has just died.
// Which recent-songs feed the activity column shows, per view. Views that are
// not listed — library, settings, training — show every source.
export const ACTIVITY_SOURCE: Record<string, string | undefined> = {
  create: 'create',
  'insta-gen': 'insta-gen',
  'lyric-studio': 'lyric-studio',
  'cover-studio': 'cover-studio',
  repaint: 'repaint',
};

/** A stable empty library, so memo and callback deps don't churn before load. */
export const NO_SONGS: Song[] = [];

// Disco hue assignments per panel (0-360)
export const DISCO = {
  sidebar: 120, // green
  createPanel: 330, // hot pink
  songGrid: 195, // deep sky blue
  activity: 270, // purple
  playlist: 20, // orange
  assistant: 175, // cyan
  terminal: 135, // green
  player: 45, // gold
  rightSidebar: 300, // magenta
  storm: 210, // electric blue
  trainingStudio: 60, // amber
};

/** Layout shared by every studio whose content fills the centre column. */
export const STUDIO_CONTENT = 'flex-1 overflow-hidden';
