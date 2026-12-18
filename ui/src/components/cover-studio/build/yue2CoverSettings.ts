// yue2CoverSettings.ts — Cover Studio's own AR strength and the "Follow source"
// guide settings: the shared defaults, the clamp, and the reason the guide is
// unavailable. Split out of Yue2CoverPanel.tsx so that file exports components
// only (react-refresh/only-export-components).

import { clamp } from '@/utils/format/clamp';

/** Cover Studio's own AR strength, 0 to 10. It replaces the adapter picker's
 *  AR scale in every Cover request; the same control sits on Prepare and Build. */
export const COVER_AR_DEFAULT = 0.6;

export const clampCoverAr = (v: number) =>
  Number.isFinite(v) ? clamp(v, 0, 10) : COVER_AR_DEFAULT;

/** Follow source settings. `on` is UI state; the rest travels as yue2Cover.guide. */
export interface CoverGuideState {
  on: boolean;
  scale: number;
  k: number;
  restrict: boolean;
  schedule: 'flat' | 'up' | 'down' | 'sin' | 'inv_sin';
  lfo: 'off' | 'sine' | 'triangle' | 'saw' | 'square';
  lfoPeriodSec: number;
  lfoDepth: number;
}

export const COVER_GUIDE_DEFAULT: CoverGuideState = {
  on: false,
  scale: 0.5,
  k: 32,
  restrict: false,
  schedule: 'flat',
  lfo: 'off',
  lfoPeriodSec: 8,
  lfoDepth: 0.5,
};

/** Why Follow source cannot apply with these settings, or ''. Mirrors the server's check. */
export const coverGuideBlock = (keyShift: number, tempoMode: string) =>
  keyShift !== 0
    ? 'Off while the pitch is shifted: the guide would pull the render back to the source key.'
    : tempoMode === 'set'
      ? "Off while a BPM is set: the guide follows the source's own timing."
      : '';
