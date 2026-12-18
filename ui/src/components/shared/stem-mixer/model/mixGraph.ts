// mixGraph.ts — the mixer's pure rules: how stems group, and what each one's
// gain actually is once mute and solo are taken into account.
//
// Split out of `StemMixer.tsx`, where the same "muted, or soloed-out" expression
// appeared in the render, in the gain-node effect and in both playback starts.
// One function means a channel's row opacity and its gain node cannot disagree.

import type { MixerStemInfo, StemControl } from '../types';

/** A category's dot and group rule. */
export const CATEGORY_COLORS: Record<string, string> = {
  vocals: '#e879f9', // fuchsia
  instruments: '#60a5fa', // blue
  drums: '#f97316', // orange
  other: '#a3a3a3', // gray
};

/** The order categories appear in, whatever order the stems arrive in. */
const CATEGORY_ORDER = ['vocals', 'instruments', 'drums', 'other'];

/** Stems grouped by category, empty categories dropped, in CATEGORY_ORDER. */
export function groupStemsByCategory(
  stems: MixerStemInfo[],
): Array<{ category: string; stems: MixerStemInfo[] }> {
  const groups: Record<string, MixerStemInfo[]> = {};
  for (const s of stems) {
    const cat = s.category || 'other';
    if (!groups[cat]) groups[cat] = [];
    groups[cat].push(s);
  }
  return CATEGORY_ORDER.filter((c) => groups[c]).map((c) => ({ category: c, stems: groups[c] }));
}

/** Audible at all: not muted, and not soloed out by another channel. */
export function isStemMuted(
  ctrl: StemControl | undefined,
  soloed: Set<number>,
  index: number,
): boolean {
  return !!ctrl?.muted || (soloed.size > 0 && !soloed.has(index));
}

/** The gain a channel's node should carry: 0 when inaudible, else its volume. */
export function stemGain(
  ctrl: StemControl | undefined,
  soloed: Set<number>,
  index: number,
): number {
  return isStemMuted(ctrl, soloed, index) ? 0 : (ctrl?.volume ?? 1.0);
}
