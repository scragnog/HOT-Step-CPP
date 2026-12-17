import type { ListSeedsResponse, ToggleFavoriteResponse } from '../../../server/src/contracts/seeds';
import { queryClient } from '../queries/client';
import { queryManager } from '../queries/invalidation';
import { profileApi } from '../services/api';
import { apiClient } from '../services/httpClient';

const options = { silent: true };

// The one invalidation owner: a skin write dirties the cache through
// queryManager, exactly as a component mutation does. Invalidating here directly
// would be a second owner, and the drawer's read and the skin's write could
// disagree about which list is current.
const refreshSeeds = () => void queryManager.seeds.list(queryClient);
const refreshProfiles = (backend: string) => void queryManager.profiles.backend(queryClient, backend);

export const savedSeeds = {
  list: () => apiClient.get<ListSeedsResponse>('/seeds', options),
  async save(seed: { name: string; seed: number; description: string; tags: string[] }) {
    await apiClient.post('/seeds', seed, options);
    refreshSeeds();
  },
  async remove(name: string) {
    await apiClient.delete(`/seeds/${encodeURIComponent(name)}`, options);
    refreshSeeds();
  },
  async toggleFavorite(name: string) {
    const result = await apiClient.post<ToggleFavoriteResponse>(`/seeds/${encodeURIComponent(name)}/favorite`, undefined, options);
    refreshSeeds();
    return result.favorite;
  },
};

export const savedProfiles = {
  list: profileApi.list,
  async save(backend: string, name: string, data: Record<string, unknown>) {
    await profileApi.save(backend, name, data);
    refreshProfiles(backend);
  },
  async rename(backend: string, name: string, newName: string) {
    await profileApi.rename(backend, name, newName);
    refreshProfiles(backend);
  },
  async remove(backend: string, name: string) {
    await profileApi.remove(backend, name);
    refreshProfiles(backend);
  },
};
