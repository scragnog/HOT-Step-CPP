import { emit } from '@/utils/appEvents';

/** Open the import modal from anywhere in the tree. */
export function openImportTracks(): void {
  emit('open-import-tracks');
}
