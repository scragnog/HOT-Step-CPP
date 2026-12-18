/**
 * SectionList.tsx — the scrolling list frame every queue mode section shares.
 *
 * Split out of `QueuePanel.tsx`. The five sections had the
 * same wrapper five times over; the only difference is the height, because the
 * presets and audio modes spend 50px on a taller settings strip.
 */

import React from 'react';

export interface SectionListProps {
  narrow?: boolean;
  children: React.ReactNode;
}

export const SectionList: React.FC<SectionListProps> = ({ narrow, children }) => (
  <div
    className={`flex-1 overflow-y-auto px-6 py-3 space-y-1 scrollbar-hide ${narrow ? 'max-h-[250px]' : 'max-h-[300px]'}`}
  >
    {children}
  </div>
);
