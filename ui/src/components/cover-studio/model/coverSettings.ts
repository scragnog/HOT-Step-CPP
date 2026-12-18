// coverSettings.ts — pure score-key and build-settings maths for Cover Studio.
//
// Split out of CoverStudio.tsx: the studio keeps the state and the
// JSX, this module reads a build's settings back out of its params and turns a
// score key into the encoder choice a render carries. No React, no I/O.

import { transposeKey } from '../source/coverStudioUtils';
import type { BuildSettings } from '../build/yue2BuildModel';
import { COVER_AR_DEFAULT } from '../build/yue2CoverSettings';

// ABC mode suffixes SheetSage2-Refined's key_mode writes (K:Ddor, K:Gmix, ...).
const KEY_MODES: Record<string, string> = {
  dor: 'dorian',
  phr: 'phrygian',
  lyd: 'lydian',
  mix: 'mixolydian',
  loc: 'locrian',
};

export function coverScoreKeyLabel(abc: string): string {
  const key = abc.match(
    /^K:\s*([A-Ga-g][#b]?)(mix|dor|phr|lyd|loc|m)?(?:\s+(minor|major|maj))?(?=\s|$)/m,
  );
  if (!key) return '';
  if (key[2] && KEY_MODES[key[2]]) return `${key[1]} ${KEY_MODES[key[2]]}`;
  return `${key[1]} ${key[2] || key[3]?.toLowerCase() === 'minor' ? 'minor' : 'major'}`;
}

/** The score choices params.yue2Cover carries for `s`, its key moved from score `abc`'s. */
export function coverChoicesFor(abc: string, s: Omit<BuildSettings, 'arStrength'>) {
  const sourceKey = coverScoreKeyLabel(abc);
  const movedKey = s.keyShift && sourceKey ? transposeKey(sourceKey, s.keyShift) : '';
  const abcMode = (label: string) =>
    Object.entries(KEY_MODES).reduce(
      (text, [suffix, name]) => text.replace(new RegExp(` ${name}$`), suffix),
      label,
    );
  const key = movedKey
    ? abcMode(movedKey.replace(/ major$/, '').replace(/ minor$/, 'm'))
    : 'source';
  return {
    voices: s.voices,
    tempo: s.tempo,
    key,
    ...(movedKey ? { keyShift: s.keyShift } : {}),
    cfgScale: s.cfgScale,
  };
}

/** A build's settings, read back from its params. */
export function buildSettingsOf(params: Record<string, unknown>): BuildSettings {
  const cover = (params.yue2Cover ?? {}) as Record<string, unknown>;
  const ar = Number((params.yue2Pick as Record<string, unknown> | undefined)?.lmAdapterArScale);
  return {
    voices: cover.voices === 'vocal' ? 'vocal' : 'both',
    tempo: typeof cover.tempo === 'number' || cover.tempo === 'source' ? cover.tempo : 'free',
    keyShift: Number(cover.keyShift ?? 0),
    cfgScale: Number(params.yue2CfgScale ?? cover.cfgScale ?? 1),
    arStrength: Number.isFinite(ar) ? ar : COVER_AR_DEFAULT,
  };
}
