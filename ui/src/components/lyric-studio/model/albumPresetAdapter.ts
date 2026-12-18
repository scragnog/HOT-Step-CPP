import type { AlbumPreset } from '../../../services/lireekApi';
import { MM3_BACKEND_ID } from '../../../utils/lyrics/captionForBackend';
import { YUE2_BACKEND_ID } from '../../../utils/lyrics/yue2CaptionSource';

export const ADAPTER_FILTER_KEY = 'ls-artist-sidebar-adapter-filter';

/** The adapter an album preset assigns to this engine, if any. MM3 and YuE2
 *  keep their own columns; every other engine renders with `adapter_path`, the
 *  field the preset modal shows for it. */
export function presetAdapterFor(p: AlbumPreset, backendId: string): string | undefined {
  if (backendId === MM3_BACKEND_ID) return p.mm3_adapter_path;
  if (backendId === YUE2_BACKEND_ID) return p.yue2_ar_adapter_path || p.yue2_nar_adapter_path;
  return p.adapter_path;
}
