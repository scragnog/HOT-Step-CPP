import { lireekApi } from '../../../services/lireekApi';
import { delay } from '@/utils/async/delay';

/** One attempt per item per page load: an artist with no artwork upstream is
 *  asked about once, not on every open. */
const attemptedArtwork = new Set<string>();

/** Fetch the artwork an artist or album is missing, one item at a time. */
export async function fillMissingArtwork(
  items: Array<{ id: number; image_url?: string }>,
  kind: 'artist' | 'album',
) {
  for (const item of items) {
    const key = `${kind}:${item.id}`;
    if (item.image_url || attemptedArtwork.has(key)) continue;
    attemptedArtwork.add(key);
    try {
      if (kind === 'artist') await lireekApi.refreshArtistImage(item.id);
      else await lireekApi.refreshAlbumImage(item.id);
    } catch {
      /* Artwork is advisory; explicit refresh remains available. */
    }
    await delay(500);
  }
}
