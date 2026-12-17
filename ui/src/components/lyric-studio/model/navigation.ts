import type { Artist, LyricsSet } from '../../../services/lireekApi';

type NavLevel = 'artists' | 'albums' | 'album-detail';

export interface NavState {
  level: NavLevel;
  selectedArtist: Artist | null;
  selectedAlbum: LyricsSet | null;
}
