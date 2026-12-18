// The take wave's fixed colours. An SVG `fill`/`stroke` takes no Tailwind
// class, so the values live here rather than inline: the trimmed-away part, the
// crop's two ends, and the shade over what the crop leaves out. The played
// part uses the caller's `colour`.
export const PLAYED_DIM = '#a1a1aa';
export const CROP_SHADE = '#000';
export const CROP_IN = '#22c55e';
export const CROP_OUT = '#ef4444';
/** Fallbacks when the take's source section has no palette colour. */
export const PREVIOUS_WAVE_COLOUR = '#06b6d4';
export const TAKE_WAVE_COLOUR = '#ec4899';
