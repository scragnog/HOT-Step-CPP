// studioChrome.ts — the compare studio's shared chrome strings.
//
// Split out of CompareStudio so the file reads as the two panels; the status
// dot, the page size and the input class are used by both.

import type { CompareStatus } from '@/services/compareApi';

export const DOT: Record<CompareStatus, string> = {
  scored: 'bg-emerald-400',
  partial: 'bg-amber-400',
  unscored: 'bg-zinc-400',
};

export const PAGE = 25;
export const inputCls =
  'w-full h-10 px-3 rounded-lg text-sm bg-white dark:bg-zinc-800 border border-zinc-300 dark:border-white/10 text-zinc-900 dark:text-zinc-100';
