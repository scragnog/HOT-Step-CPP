import type { AudioQueueItem } from '@/stores/audioGenQueueStore';
import { formatDecimal } from '@/utils/format/format';

/** Audio seconds per second of generation, the number that says how fast
 *  a render really was. Absent until both sides are known. */
export function fmtRatio(audioSec: number, elapsedSec: number): string {
  return audioSec > 0 && elapsedSec > 0 ? `${formatDecimal(audioSec / elapsedSec, 1)}×` : '';
}

export type QueueRow =
  | { kind: 'item'; item: AudioQueueItem }
  | { kind: 'batch'; id: string; items: AudioQueueItem[] };

/** Items that rendered in one server batch (YuE2 queue coalescing), or were
 *  planned in one ACE LM pass, sit in one box, in list order; a batch that
 *  only has one item here is a row. */
export function groupBatches(list: AudioQueueItem[]): QueueRow[] {
  const rows: QueueRow[] = [];
  const boxes = new Map<string, { kind: 'batch'; id: string; items: AudioQueueItem[] }>();
  for (const item of list) {
    if (!item.batchId) {
      rows.push({ kind: 'item', item });
      continue;
    }
    let box = boxes.get(item.batchId);
    if (!box) {
      box = { kind: 'batch', id: item.batchId, items: [] };
      boxes.set(item.batchId, box);
      rows.push(box);
    }
    box.items.push(item);
  }
  return rows.map((r) =>
    r.kind === 'batch' && r.items.length === 1 ? { kind: 'item', item: r.items[0] } : r,
  );
}
