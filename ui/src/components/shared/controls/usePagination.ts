// usePagination.ts — Page size (persisted) and the slice of rows on screen.
//
// Shared by the Library and MIDI Studio transcription lists. The page number
// needs no effect: it is clamped at read time, so a list or filter that removes
// pages can never leave the user staring at page 4 of 2, and the caller resets
// it explicitly when the filter itself changes.

import { useCallback, useMemo, useState } from 'react';
import { readString, writeString } from '@/utils/storage/storageJson';

export type PageSize = number | 'all';

export const PAGE_SIZE_OPTIONS: readonly PageSize[] = [20, 40, 60, 80, 100, 'all'];

export interface PaginationOptions {
  /** localStorage key storing the chosen page size. */
  storageKey: string;
  /** Choices offered by the control. */
  pageSizeOptions: readonly PageSize[];
  defaultPageSize: PageSize;
}

/** Props for <PaginationControls>, rendered both above and below a list. */
export interface PaginationControlsProps {
  pageSize: PageSize;
  pageSizeOptions?: readonly PageSize[];
  page: number;
  totalPages: number;
  onChangePageSize: (v: PageSize) => void;
  onPage: (updater: (p: number) => number) => void;
}

function loadPageSize(
  storageKey: string,
  pageSizeOptions: readonly PageSize[],
  defaultPageSize: PageSize,
): PageSize {
  const v = readString(storageKey);
  if (v === 'all') return pageSizeOptions.includes('all') ? 'all' : defaultPageSize;
  const n = v ? parseInt(v, 10) : NaN;
  if ((pageSizeOptions as readonly (number | string)[]).includes(n)) return n;
  return defaultPageSize;
}

export function usePagination<T>(
  rows: T[],
  { storageKey, pageSizeOptions, defaultPageSize }: PaginationOptions,
) {
  const [pageSize, setPageSizeState] = useState<PageSize>(() =>
    loadPageSize(storageKey, pageSizeOptions, defaultPageSize),
  );
  const [rawPage, setPage] = useState(1);

  const changePageSize = useCallback(
    (v: PageSize) => {
      if (!pageSizeOptions.includes(v)) return;
      setPageSizeState(v);
      writeString(storageKey, String(v));
      setPage(1);
    },
    [pageSizeOptions, storageKey],
  );

  const totalPages = pageSize === 'all' ? 1 : Math.max(1, Math.ceil(rows.length / pageSize));
  // Clamped on read: the list shrinking under a later page lands on the last
  // page instead of an empty one, without a state write during render.
  const page = Math.min(rawPage, totalPages);

  /** Call when the filter changes: a new filter starts at its first page. */
  const reset = useCallback(() => setPage(1), []);

  /** A page change acts on the page the user can see, not on the raw stored
   *  number: after deletions (or any list that shrank) the raw value can still
   *  point past the end, and stepping from there clamps straight back to the
   *  same page — a Previous button that does nothing. The displayed page goes
   *  through the updater instead, and the result is bounded on both sides. */
  const goToPage = useCallback(
    (updater: (p: number) => number) => {
      setPage((prev) => {
        const next = updater(Math.min(prev, totalPages));
        return Math.min(Math.max(1, next), totalPages);
      });
    },
    [totalPages],
  );

  const pageRows = useMemo(() => {
    if (pageSize === 'all') return rows;
    const start = (page - 1) * pageSize;
    return rows.slice(start, start + pageSize);
  }, [rows, page, pageSize]);

  const controls: PaginationControlsProps = {
    pageSize,
    pageSizeOptions,
    page,
    totalPages,
    onChangePageSize: changePageSize,
    onPage: goToPage,
  };

  return { pageSize, page, totalPages, pageRows, controls, reset };
}
