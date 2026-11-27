import type { ListSeedsResponse, ToggleFavoriteResponse } from '../../../server/src/contracts/seeds';
import { queryClient } from '../queries/client';
import { seedsOptions } from '../queries/shell-queue/queue';
import { profilesOptions } from '../queries/shell-queue/settings';
import { profileApi } from '../services/api';
import { apiClient } from '../services/httpClient';

const options = { silent: true };

const refreshSeeds = () => void queryClient.invalidateQueries({ queryKey: seedsOptions().queryKey });
const refreshProfiles = (backend: string) => void queryClient.invalidateQueries({ queryKey: profilesOptions(backend).queryKey });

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
