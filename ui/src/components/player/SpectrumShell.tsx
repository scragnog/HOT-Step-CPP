// SpectrumShell.tsx — the box an audioMotion instance is mounted in.
//
// Both spectrum views hide/show by animating this box's height rather than by
// unmounting the analyser (destroying an audioMotion instance disconnects its
// audio graph), so the geometry and transition belong in one place.

import { forwardRef } from 'react';

export interface SpectrumShellProps {
  visible: boolean;
  /** Bottom hairline colour; the two views use their own accent. */
  borderColor: string;
}

export const SpectrumShell = forwardRef<HTMLDivElement, SpectrumShellProps>(
  ({ visible, borderColor }, ref) => (
    <div
      ref={ref}
      className="w-full flex-shrink-0 bg-white dark:bg-zinc-950"
      style={{
        height: visible ? 75 : 0,
        marginBottom: visible ? 15 : 0,
        overflow: 'hidden',
        transition: 'height 0.2s ease-in-out, margin-bottom 0.2s ease-in-out',
        borderBottom: visible ? `1px solid ${borderColor}` : 'none',
      }}
    />
  ),
);

SpectrumShell.displayName = 'SpectrumShell';
