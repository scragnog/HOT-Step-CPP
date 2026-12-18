// trackListStyles.ts — the category palettes and chip styles for the track grid.
//
// Kept beside `TrackCategoryGroup.tsx` but in its own module: a component file
// may only export components or Vite's fast refresh drops the whole file (the
// same reason `chartPrimitives.ts` exists). The two modules are imported
// together by `TrackSelector`.

import type React from 'react';

/** Category dot colours — one palette for the label and nothing else. */
export const CATEGORY_COLORS: Record<string, string> = {
  vocals: '#e879f9',
  instruments: '#60a5fa',
  drums: '#f97316',
  other: '#a3a3a3',
};

/** The kit's accent names, one per category. */
export const CATEGORY_ACCENTS: Record<string, 'pink' | 'emerald' | 'sky' | 'purple' | 'amber'> = {
  vocals: 'pink',
  instruments: 'sky',
  drums: 'amber',
  other: 'purple',
};

export const trackListStyles: Record<string, React.CSSProperties> = {
  categoryGroup: {
    display: 'flex',
    flexDirection: 'column',
    gap: 4,
  },
  categoryTracks: {
    display: 'flex',
    flexWrap: 'wrap',
    gap: 4,
  },
  categoryLabel: {
    fontSize: 10,
    fontWeight: 700,
    textTransform: 'uppercase',
    letterSpacing: '0.08em',
    padding: '2px 0',
    display: 'flex',
    alignItems: 'center',
    gap: 4,
  },
  trackItem: {
    display: 'flex',
    alignItems: 'center',
    gap: 8,
    padding: '4px 8px',
    borderRadius: 6,
    cursor: 'pointer',
    transition: 'background 0.1s ease',
  },
};
