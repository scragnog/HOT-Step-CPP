// runLabel.ts — how a refinement run names itself in the two pickers.
//
// Both dropdowns show the same one-line summary, and the finished-run list and
// the ladder list must agree on it: the same run picked in one and shown in
// the other has to read as the same run. Pure functions, so this is testable
// without a query client.
import type { Yue2AitkRunRecord } from '@/services/trainingApi';
import { formatNumericDayTime } from '@/utils/format/dateUtils';
import { formatDecimal } from '@/utils/format/format';
import { byNumber } from '@/utils/sort';

/** The last checkpoint a resume could start from, newest first. */
export const lastResumable = (r: Yue2AitkRunRecord) =>
  r.checkpoints.filter((c) => !!c.optimizerPath).sort(byNumber((x) => x.step, 'desc'))[0];

/** One line per run, short enough to survive the picker's middle-ellipsis
 *  (about 40 chars at the panel's width). */
export const runLabel = (r: Yue2AitkRunRecord): string => {
  const last = lastResumable(r);
  const when = formatNumericDayTime(r.createdAt);
  return `${when} · s${last?.step ?? '?'}${last?.kl !== undefined ? ` KL${formatDecimal(last.kl, 2)}` : ''} · ${r.checkpoints.length}ck · ${r.live ? 'running' : r.status}${r.origin ? ` · ${r.origin.worker}` : ''}`;
};
