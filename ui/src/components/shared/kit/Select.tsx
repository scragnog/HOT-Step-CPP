// kit/Select.tsx — the kit's token-styled export of THE dropdown.
//
// The body lives in `shared/controls/StyledSelect.tsx` and exists once —
// portal measurement, flip, filter box, keyboard nav. This file only picks the
// kit chrome (`look="kit"`: tint highlight, `rounded-ctl`, kit surfaces) and
// carries no second copy of the behaviour. `kit/Slider` and `kit/Toggle` are
// the same arrangement.
//
// The kit look has no per-call `accent`: the tint is the colour, and a second
// highlight system beside it is the divergence the shared body exists to stop.

import { StyledSelect, type SelectProps } from '@/components/shared/controls/StyledSelect';

export type KitSelectProps<T extends string | number> = Omit<SelectProps<T>, 'look' | 'accent'>;

export function Select<T extends string | number>(props: KitSelectProps<T>) {
  return <StyledSelect {...props} look="kit" />;
}

export default Select;
