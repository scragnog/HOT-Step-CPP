// VariantSegment.tsx — one segment of the playbar's variant switch: a label
// that selects the variant, plus an inline download icon that grabs that exact
// render.
//
// Two sibling buttons rather than a nested one — a button inside a button is
// invalid HTML and swallows the inner click in some browsers.
import React from 'react';
import { Download } from 'lucide-react';
import { HintButton } from '@/components/shared/controls/HintButton';

export interface VariantSegmentProps {
  active: boolean;
  label: string;
  hint: string;
  downloadHint: string;
  activeClass: string;
  idleClass: string;
  onSelect: () => void;
  onDownload?: () => void;
}

export const VariantSegment: React.FC<VariantSegmentProps> = ({
  active,
  label,
  hint,
  downloadHint,
  activeClass,
  idleClass,
  onSelect,
  onDownload,
}) => (
  <div className={`flex items-center transition-colors ${active ? activeClass : idleClass}`}>
    <HintButton
      label={label}
      info={hint}
      className="pl-2 py-1 text-[10px] font-medium"
      onClick={onSelect}
      ariaLabel={label}
    >
      {label}
    </HintButton>
    {onDownload ? (
      <HintButton
        label={label}
        info={downloadHint}
        onClick={(e) => {
          e.stopPropagation();
          onDownload();
        }}
        className="pl-1 pr-2 py-1 opacity-50 hover:opacity-100 transition-opacity"
        ariaLabel={downloadHint}
      >
        <Download size={10} />
      </HintButton>
    ) : (
      <span className="pr-2" />
    )}
  </div>
);

