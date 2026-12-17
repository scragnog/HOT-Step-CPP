// mm3.ts — MiniMax-Music3 caption-catalogue reads for Cover Studio.
//
// The panel builds the catalogue per album, so the key carries the joined ids:
// two album sets answer differently and must not share an entry.

import { queryOptions } from '@tanstack/react-query';
import { serverKey } from '@/queries/keys';
import { ensureMm3SourceTracks } from '@/utils/lyrics/mm3CaptionSource';

/** The coverable tracks of every album that has an MM3-capable preset. A
 *  signal-checked fan-out: cancelling the read stops the album walk. */
export const mm3CaptionCatalogOptions = (albumIds: number[]) =>
  queryOptions({
    queryKey: serverKey('cover-lyrics/cover', {
      auth: true,
      id: 'mm3-caption-catalog',
      filters: { albums: albumIds.join(',') },
    }),
    queryFn: async ({ signal }) =>
      Promise.all(
        albumIds.map(async (id) => {
          signal.throwIfAborted();
          return { id, tracks: await ensureMm3SourceTracks(id) };
        }),
      ),
  });
