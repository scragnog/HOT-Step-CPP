// MusicXML result shapes and the one error type.

export interface MusicXmlPart {
  id: string;
  name: string;
  staves: number;
  voices: number;
  hasLyrics: boolean;
  verses: string[];
}
/** `chords`: where the score's chord symbols came from: its own <harmony>, inferred
 *  from the accompaniment, or none. */
export interface MusicXmlResult {
  abc: string;
  title: string;
  lyrics: string;
  chords: 'score' | 'inferred' | null;
  parts: MusicXmlPart[];
  partId: string | null;
  warnings: string[];
}
export class MusicXmlImportError extends Error {}
