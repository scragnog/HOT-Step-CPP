/**
 * coverGradient.ts — the hashed placeholder behind artwork that is missing.
 *
 * The hash is what makes one album's placeholder look the same every visit
 * without storing a colour. Three components computed it independently: two
 * with the exact same banner stops, and the two grids with their own card
 * stops — so the halo around an artist could disagree with the one around the
 * same artist's album. The tones below are the values each surface already
 * shipped, kept as a closed pair rather than open knobs.
 */

/** Stable hue (0–359) for a name. Empty names land on 0. */
function hue(name: string): number {
  const hash = name.split('').reduce((a, c) => ((a << 5) - a + c.charCodeAt(0)) | 0, 0);
  return Math.abs(hash) % 360;
}

/** The full-width banner behind an album or artist header with no artwork. */
export function headerGradient(name: string): string {
  const h1 = hue(name);
  const h2 = (h1 + 40) % 360;
  return `linear-gradient(180deg, hsl(${h1}, 50%, 20%) 0%, hsl(${h2}, 40%, 12%) 100%)`;
}

const CARD = {
  album: { spread: 30, sat: 50, light: 25, endSat: 40, endLight: 18 },
  artist: { spread: 40, sat: 70, light: 35, endSat: 60, endLight: 25 },
} as const;

/** The square album card / portrait artist card placeholder. */
export function cardGradient(name: string, tone: keyof typeof CARD): string {
  const t = CARD[tone];
  const h1 = hue(name);
  const h2 = (h1 + t.spread) % 360;
  return `linear-gradient(135deg, hsl(${h1}, ${t.sat}%, ${t.light}%), hsl(${h2}, ${t.endSat}%, ${t.endLight}%))`;
}
