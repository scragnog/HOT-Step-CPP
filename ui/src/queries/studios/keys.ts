// keys.ts — studio resource keys a command path needs (not a read).
//
// The read factories live beside their transports in `resources.ts`. A command
// that invalidates or polls one of those resources still needs the same key, so
// it names it here rather than building a parallel tuple.

import { getAuthToken } from '@/services/axiosClient';
import { resourceKey, serverKey } from '@/queries/keys';

export const studioKeys = {
  /** Every extraction job list: a finished extraction adds a row to it. */
  extractions: () => resourceKey('studios/extractions'),
  /** One inspire job's snapshot, polled by `waitForSnapshot`. The key's auth
   *  scope follows the same accessor the transport uses. */
  inspireJob: (jobId: string) =>
    serverKey('studios/inspire-job', { auth: getAuthToken() !== null, id: jobId }),
};
