// downloadFeedback.ts — the one place that turns a download result into words.
//
// The playlist sidebar and the library bulk bar each grew their own copy of this
// wording, and both ended up shouting it through window.alert(). Same job, same
// voice, one implementation: a bulk run reports what failed and how many, and a
// thrown error reports the reason.

import { toastError } from '@/utils/toast';

/** Report a finished bulk download. Silent when everything succeeded. */
export function reportDownloadFailures(failures: string[], total?: number): void {
  if (failures.length === 0) return;
  const failed =
    failures.length === 1 ? '1 download failed' : `${failures.length} downloads failed`;
  const scope = total !== undefined && total > failures.length ? ` of ${total}` : '';
  toastError(`${failed}${scope}: ${failures.join('; ')}`);
}

/** Report a download that threw, in the same voice as a partial failure. */
export function reportDownloadError(message: string): void {
  toastError(`Download failed: ${message}`);
}
