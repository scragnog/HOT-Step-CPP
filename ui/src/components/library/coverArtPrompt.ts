import type { Song } from '@/types';
import { emit } from '@/utils/appEvents';

/** Open the prompt modal for a song from anywhere in the tree. */
export function openCoverArtPrompt(song: Song): void {
  emit('open-cover-art-prompt', { song });
}
