// constants.ts — the option tables the Song Builder forms render.
//
// Kept out of the component files so the project list and the composer both
// read the same lists without one importing the other. The key list is the
// canonical one from `utils/abc/keyScale.ts`, the same table the create form
// and the Lyric Studio sends use; the composer adds 5/4 on top, which the
// create form has never offered.

export { KEY_SIGNATURES } from '@/utils/abc/keyScale';

export const SECTION_PRESETS = [
  'Intro',
  'Verse',
  'Pre-Chorus',
  'Chorus',
  'Bridge',
  'Outro',
  'Solo',
  'Instrumental',
];

/** `''` is Auto. The core set both forms offer, plus 5/4 for a section. */
export const TIME_SIGNATURES = ['', '4/4', '3/4', '6/8', '2/4', '5/4'];
