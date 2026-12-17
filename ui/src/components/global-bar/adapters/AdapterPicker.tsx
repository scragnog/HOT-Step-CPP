// AdapterPicker.tsx — the one adapter list behind every LM-adapter panel.
//
// Three panels ask the same question ("which adapter file?") and had three
// copies of the answer: a None entry, each file's label with its tags appended,
// and a special row for a pick whose file has since been deleted or renamed —
// silently showing blank for a value that is very much selected reads as
// "nothing chosen". This component owns those three rules; callers own what the
// tags mean.
import React from 'react';
import { StyledSelect, type SelectAccent } from '@/components/shared/controls/StyledSelect';

export interface AdapterPickerEntry {
  path: string;
  label: string;
  /** Appended to the label, joined with " · ". Empty strings are dropped. */
  tags?: string[];
}

export interface AdapterPickerProps {
  selected: string;
  entries: AdapterPickerEntry[];
  /** The empty-value row, e.g. "None — base model". */
  noneLabel: string;
  /** Suffix for a selected path that is no longer in `entries`, e.g. "(file not found)". */
  missingLabel: string;
  /** Label for a missing file; defaults to its last path segment. */
  labelForMissing?: (path: string) => string;
  onChange: (path: string) => void;
  disabled?: boolean;
  accent?: SelectAccent;
  placeholder?: string;
  className?: string;
}

export const AdapterPicker: React.FC<AdapterPickerProps> = ({
  selected,
  entries,
  noneLabel,
  missingLabel,
  labelForMissing,
  onChange,
  disabled,
  accent = 'emerald',
  placeholder,
  className = 'w-full',
}) => {
  const missing = !!selected && !entries.some((e) => e.path === selected);

  return (
    <StyledSelect
      accent={accent}
      className={className}
      value={selected}
      disabled={disabled}
      placeholder={placeholder}
      options={[
        { value: '', label: noneLabel },
        ...entries.map((entry) => {
          const tags = (entry.tags ?? []).filter(Boolean);
          return {
            value: entry.path,
            label: tags.length ? [entry.label, ...tags].join(' · ') : entry.label,
          };
        }),
        // A pick whose file has since moved or been deleted still has to be
        // visible: silently showing blank for a value that is not among the
        // options reads as "nothing is selected" when something very much is.
        ...(missing
          ? [
              {
                value: selected,
                label: `${labelForMissing ? labelForMissing(selected) : selected} ${missingLabel}`,
              },
            ]
          : []),
      ]}
      onChange={onChange}
    />
  );
};
