// PageSizeSelect.tsx — The per-page dropdown used by list pagination controls.

import { useTranslation } from 'react-i18next';
import { StyledSelect, type SelectAccent, type SelectOption } from './StyledSelect';
import type { PageSize } from './usePagination';

export interface PageSizeSelectProps {
  /** Current rows per page. */
  value: PageSize;
  /** Choices offered in the menu. */
  options: readonly PageSize[];
  onChange: (value: PageSize) => void;
  accent?: SelectAccent;
  className?: string;
}

export function PageSizeSelect({
  value,
  options,
  onChange,
  accent = 'pink',
  className = 'w-20 shrink-0',
}: PageSizeSelectProps) {
  const { t } = useTranslation();
  const selectOptions: Array<SelectOption<PageSize>> = options.map((opt) => ({
    value: opt,
    label: opt === 'all' ? t('pagination.all', 'All') : String(opt),
  }));

  return (
    <div className={className}>
      <StyledSelect
        size="sm"
        accent={accent}
        value={value}
        onChange={onChange}
        options={selectOptions}
        searchable={false}
        aria-label={t('pagination.perPage', 'Per page')}
      />
    </div>
  );
}
