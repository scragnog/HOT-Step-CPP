// ParamSlider.tsx — one slider row built from a param descriptor.
//
// Everything the row states (label, help, bounds, step, reset value) comes from
// `descriptors.ts`; the value and the write come from the store through
// `useNumericParam`, so no component names the field's setter. A section that
// needs a different label for the same knob (DCW's two band scalers) overrides
// only the label.
//

import React from 'react';
import { Slider } from '@/components/shared/controls/Slider';
import type { NumericParamDescriptor } from './descriptors';
import { useNumericParam } from './useNumericParam';

export interface ParamSliderProps {
  descriptor: NumericParamDescriptor;
  /** Shown instead of the descriptor's label when the knob renames per mode. */
  label?: string;
  disabled?: boolean;
}

export const ParamSlider: React.FC<ParamSliderProps> = ({ descriptor, label, disabled }) => {
  const { value, set } = useNumericParam(descriptor.key);
  const scale = descriptor.scale ?? 1;

  return (
    <Slider
      label={label ?? descriptor.label}
      value={value / scale}
      onChange={(next) => set(scale === 1 ? next : Math.round(next * scale))}
      min={descriptor.min}
      max={descriptor.max}
      step={descriptor.step}
      showInput={descriptor.showInput !== false}
      defaultValue={descriptor.defaultValue}
      infoMeta={descriptor.infoMeta}
      info={descriptor.info}
      disabled={disabled}
    />
  );
};
