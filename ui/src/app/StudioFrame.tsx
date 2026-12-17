// StudioFrame.tsx — the one wrapper every studio view renders inside.
//
// Split out of `App.tsx`. Ten views repeated the same three
// lines: disco border, Suspense, `StudioLoading` fallback. They differ only in
// the wrapper's hue and layout, so the frame is shared and `App.tsx` keeps a
// table of `{ hue, className, frame }` rows.

import React, { Suspense } from 'react';
import { DiscoPulseWrapper } from '@/components/shared/DiscoPulseWrapper';
import { StudioLoading } from './views';

type StudioFrameProps = {
  /** Disco-mode glow hue for this studio's panel (0-360). */
  hue: number;
  /** Layout classes for the content area (usually `flex-1 overflow-hidden`). */
  className?: string;
  children: React.ReactNode;
};

export const StudioFrame: React.FC<StudioFrameProps> = ({ hue, className, children }) => (
  <DiscoPulseWrapper hue={hue} className={className}>
    <Suspense fallback={<StudioLoading />}>{children}</Suspense>
  </DiscoPulseWrapper>
);
