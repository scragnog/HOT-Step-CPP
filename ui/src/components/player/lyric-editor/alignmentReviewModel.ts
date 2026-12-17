import type { TFunction } from 'i18next';

/** The repair classes, in the words the editor uses. Exported for the timeline
 *  marker's tooltip, so the two never describe a repair differently. */
export const REPAIR_REASON: Record<string, string> = {
  repeat: 'reused from the earlier repeat',
  stats: 'matched same word and sound',
  monotonic: 'out of order',
  'cut-back': 'cut back',
  snap: 'snapped to onset',
  note: 'snapped to score note',
};

/**
 * The "what moves" part of the summary. Word times and line starts are counted
 * apart: a song with line starts and no word times has wordsMoved 0 while its
 * lines still change, so rows are the fallback. Once applied the rows are
 * written, so the wording is past tense.
 */
export function moveSummary(
  wordsMoved: number,
  changedRowCount: number,
  applied: boolean,
  t: TFunction,
): string {
  if (wordsMoved > 0) {
    return applied
      ? t('lyrics.editor.reviewMovedApplied', '{{count}} moved', { count: wordsMoved })
      : t('lyrics.editor.reviewMoved', '{{count}} would move', { count: wordsMoved });
  }
  if (changedRowCount > 0) {
    return applied
      ? t('lyrics.editor.reviewLinesMovedApplied', '{{count}} lines moved', {
          count: changedRowCount,
        })
      : t('lyrics.editor.reviewLinesMoved', '{{count}} lines would move', {
          count: changedRowCount,
        });
  }
  return applied
    ? t('lyrics.editor.reviewNothingMovedApplied', 'nothing moved')
    : t('lyrics.editor.reviewNothingMoved', 'nothing would move');
}
