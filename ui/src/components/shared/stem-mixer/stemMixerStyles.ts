// stemMixerStyles.ts — the mixer's inline style objects.
//
// Moved out of `StemMixer.tsx` when the component was cut into parts: both
// strips need the same recipes, and a part cannot import from the component that
// renders it. The dark-only palette and the inline styles themselves are
// unchanged — they convert with the light-mode pass, not here.
//
// These stay `CSSProperties` objects rather than classes because the mixer's
// colours are per-category values computed at render, which Tailwind cannot
// express.

import type React from 'react';

export const styles: Record<string, React.CSSProperties> = {
  container: {
    background: 'rgba(0,0,0,0.3)',
    borderRadius: 12,
    padding: 16,
    border: '1px solid rgba(255,255,255,0.1)',
  },
  header: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: 16,
  },
  title: {
    margin: 0,
    fontSize: 16,
    fontWeight: 600,
    color: '#e5e5e5',
  },
  headerButtons: {
    display: 'flex',
    gap: 8,
  },
  button: {
    padding: '6px 14px',
    borderRadius: 8,
    border: '1px solid rgba(255,255,255,0.15)',
    background: 'rgba(255,255,255,0.08)',
    color: '#e5e5e5',
    cursor: 'pointer',
    fontSize: 13,
    fontWeight: 500,
    transition: 'all 0.15s ease',
  },
  buttonActive: {
    background: '#ef4444',
    borderColor: '#ef4444',
    color: '#fff',
  },
  buttonPrimary: {
    background: 'linear-gradient(135deg, #8b5cf6, #6366f1)',
    borderColor: '#8b5cf6',
    color: '#fff',
  },
  stemList: {
    display: 'flex',
    flexDirection: 'column' as const,
    gap: 12,
  },
  categoryGroup: {
    display: 'flex',
    flexDirection: 'column' as const,
    gap: 4,
  },
  categoryLabel: {
    fontSize: 11,
    fontWeight: 700,
    textTransform: 'uppercase' as const,
    letterSpacing: '0.08em',
    color: '#a3a3a3',
    padding: '4px 0',
    borderBottom: '1px solid',
  },
  stemCount: {
    fontWeight: 400,
    color: '#666',
    marginLeft: 4,
  },
  stemRow: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    padding: '6px 8px',
    borderRadius: 8,
    background: 'rgba(255,255,255,0.03)',
    transition: 'opacity 0.15s ease',
  },
  stemInfo: {
    display: 'flex',
    alignItems: 'center',
    gap: 8,
    minWidth: 140,
  },
  stemName: {
    fontSize: 13,
    color: '#d4d4d4',
    fontWeight: 500,
  },
  stageBadge: {
    fontSize: 10,
    padding: '1px 5px',
    borderRadius: 4,
    background: 'rgba(255,255,255,0.08)',
    color: '#888',
    fontWeight: 600,
  },
  stemControls: {
    display: 'flex',
    alignItems: 'center',
    gap: 6,
  },
  tinyButton: {
    width: 24,
    height: 24,
    borderRadius: 4,
    border: 'none',
    color: '#fff',
    fontSize: 10,
    fontWeight: 700,
    cursor: 'pointer',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    transition: 'background 0.1s ease',
  },
  slider: {
    width: 120,
    height: 4,
    cursor: 'pointer',
    accentColor: '#8b5cf6',
  },
  volumeLabel: {
    fontSize: 11,
    color: '#888',
    width: 38,
    textAlign: 'right' as const,
    fontFamily: 'monospace',
  },
};
