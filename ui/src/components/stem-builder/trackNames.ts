// trackNames.ts — the twelve ACE-Step track names and their union type.
// Split out of TrackPicker.tsx so that file exports components only
// (react-refresh/only-export-components).

/** Standard ACE-Step track names (matches C++ TRACK_NAMES constant) */
export const TRACK_NAMES = [
  'vocals',
  'backing_vocals',
  'drums',
  'bass',
  'guitar',
  'keyboard',
  'percussion',
  'strings',
  'synth',
  'fx',
  'brass',
  'woodwinds',
] as const;

export type TrackName = (typeof TRACK_NAMES)[number];
