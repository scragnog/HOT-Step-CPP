/**
 * useGenerateBulkQueue.ts — the "Generate Lyrics" mode's settings.
 *
 * Split out of `QueuePanel.tsx`, the last mode to get its own
 * hook. Count-per-profile, the fill-to-target pair, the no-think switch and the
 * "hide profiles with ≥ N generations" box are one mode's form; the panel only
 * reads the values when it builds the run.
 */

import { useState } from 'react';
import { parseThreshold } from './queueSelectionModel';

export interface GenerateBulkQueueState {
  count: number;
  setCount: (value: number) => void;
  fillMode: boolean;
  setFillMode: (value: boolean) => void;
  fillTarget: number;
  setFillTarget: (value: number) => void;
  noThink: boolean;
  setNoThink: (value: boolean) => void;
  /** The raw text in the filter box, so the box stays controlled. */
  threshold: string;
  setThreshold: (value: string) => void;
  /** `threshold` parsed once, for the list filter and select-all. */
  thresholdValue: number | null;
}

export function useGenerateBulkQueue(): GenerateBulkQueueState {
  const [count, setCount] = useState(4);
  const [fillMode, setFillMode] = useState(false);
  const [fillTarget, setFillTarget] = useState(10);
  const [noThink, setNoThink] = useState(false);
  const [threshold, setThreshold] = useState('');

  return {
    count,
    setCount,
    fillMode,
    setFillMode,
    fillTarget,
    setFillTarget,
    noThink,
    setNoThink,
    threshold,
    setThreshold,
    thresholdValue: parseThreshold(threshold),
  };
}
