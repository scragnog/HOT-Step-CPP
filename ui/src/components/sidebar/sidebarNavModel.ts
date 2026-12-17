// sidebarNavModel.ts — studio availability rules shared by Sidebar and SidebarNav.

import { useCapabilities } from '@/hooks/useCapabilities';
import { useBackendStore, type BackendCapabilities } from '@/stores/backendStore';

const STUDIO_NEEDS: Record<string, (caps: BackendCapabilities, backendId: string) => boolean> = {
  'cover-studio': (caps) => caps.features.cover,
  repaint: (caps) => caps.features.repaint,
  'stem-builder': (caps) => caps.features.stems,
  // Section regeneration is repaint outpainting.
  'song-builder': (caps) => caps.features.repaint,
  storm: (caps) => caps.features.streaming,
};

/** Which views the active engine supports. */
export function useStudioAvailable(): (view: string) => boolean {
  const { capabilities } = useCapabilities();
  const backendId = useBackendStore((s) => s.activeBackendId);
  return (view: string) => {
    const needs = STUDIO_NEEDS[view];
    if (!needs || !capabilities || !capabilities.up) return true;
    return needs(capabilities, backendId);
  };
}
