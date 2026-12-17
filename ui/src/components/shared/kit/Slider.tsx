// kit/Slider.tsx — the kit's token-styled export of THE slider.
//
// The body lives in `shared/controls/Slider.tsx` and exists once — label
// row, number box, reset icon, commit hooks, `--pct` fill. This file only picks
// the kit chrome (`look="kit"`). Same arrangement as `kit/Select`.

import React from 'react';
import { Slider, type SliderProps } from '@/components/shared/controls/Slider';

export type KitSliderProps = Omit<SliderProps, 'look'>;

export const KitSlider: React.FC<KitSliderProps> = (props) => <Slider {...props} look="kit" />;
