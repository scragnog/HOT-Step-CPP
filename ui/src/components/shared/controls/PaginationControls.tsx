// PaginationControls.tsx — Per-page dropdown and the page stepper.
//
// Shared by the Library and MIDI Studio. Page size sits on the left and the
// page navigation sits on the right of the same row.

import React from 'react';
import { useTranslation } from 'react-i18next';
import { ChevronLeft, ChevronRight } from 'lucide-react';
import { PageSizeSelect } from './PageSizeSelect';
import type { SelectAccent } from './StyledSelect';
import { PAGE_SIZE_OPTIONS, type PaginationControlsProps } from './usePagination';

export interface PaginationControlProps extends PaginationControlsProps {
  accent?: SelectAccent;
}

export const PaginationControls: React.FC<PaginationControlProps> = ({
  pageSize,
  pageSizeOptions = PAGE_SIZE_OPTIONS,
  page,
  totalPages,
  onChangePageSize,
  onPage,
  accent = 'pink',
}) => {
  const { t } = useTranslation();
  return (
    <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 text-xs min-w-0 max-w-full">
      <div className="flex items-center gap-1.5 min-w-0">
        <span className="text-zinc-500 whitespace-nowrap">
          {t('pagination.perPage', 'Per page')}
        </span>
        <PageSizeSelect
          value={pageSize}
          options={pageSizeOptions}
          onChange={onChangePageSize}
          accent={accent}
        />
      </div>
      {pageSize !== 'all' && totalPages > 1 && (
        <div className="flex items-center gap-2 text-zinc-500 ml-auto">
          <button
            onClick={() => onPage((p) => Math.max(1, p - 1))}
            disabled={page <= 1}
            className="p-1 rounded hover:text-zinc-300 hover:bg-white/5 disabled:opacity-30 disabled:cursor-not-allowed transition-colors"
            aria-label={t('pagination.previousPage', 'Previous page')}
            data-tooltip={t('pagination.previousPage', 'Previous page')}
          >
            <ChevronLeft size={16} />
          </button>
          <span className="tabular-nums whitespace-nowrap">
            {t('pagination.pageOf', { page, total: totalPages })}
          </span>
          <button
            onClick={() => onPage((p) => Math.min(totalPages, p + 1))}
            disabled={page >= totalPages}
            className="p-1 rounded hover:text-zinc-300 hover:bg-white/5 disabled:opacity-30 disabled:cursor-not-allowed transition-colors"
            aria-label={t('pagination.nextPage', 'Next page')}
            data-tooltip={t('pagination.nextPage', 'Next page')}
          >
            <ChevronRight size={16} />
          </button>
        </div>
      )}
    </div>
  );
};
