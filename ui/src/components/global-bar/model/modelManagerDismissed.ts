// modelManagerDismissed.ts — the "do not auto-open Model Manager again this
// browser session" flag shared by GlobalParamBar and ModelsDropdown.

import { readSessionString, writeSessionString } from '@/utils/storage/sessionStorage';

const KEY = 'mm-auto-dismissed';

/** True once the user has closed the auto-opened Model Manager this session. */
export function wasModelManagerDismissed(): boolean {
  return readSessionString(KEY) === '1';
}

/** Remember that the auto-open should not run again in this browser session. */
export function dismissModelManagerAutoOpen(): void {
  writeSessionString(KEY, '1');
}
