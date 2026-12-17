// useMm3RefinerAvailability.ts — whether the complete MM3 refiner pack is
// installed. Pending packs are deliberately absent from the registry response,
// so availability is never inferred from the shared DAV files alone.
import { useQuery } from '@tanstack/react-query';
import { registryOptions } from '@/queries/global-models/options';

export function useMm3RefinerAvailability() {
  const modelRegistry = useQuery(registryOptions());
  const refinerPack = modelRegistry.data?.packs.find((pack) => pack.id === 'mm3-latent-refiner');
  const refinerAvailable =
    !!refinerPack?.fileIds.length &&
    refinerPack.fileIds.every((id) =>
      modelRegistry.data?.files.some((file) => file.id === id && file.installed && !file.outdated),
    );
  return { modelRegistry, refinerPack, refinerAvailable };
}
