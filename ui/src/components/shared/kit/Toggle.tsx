// kit/Toggle.tsx — the kit's token-styled export of THE toggle.
//
// The body lives in `shared/controls/Toggle.tsx` and exists once — the
// switch role, the click guard, the reset icon, the sizes. This file only picks
// the kit chrome (`look="kit"`: tint when on, `bg-ink` thumb, `kit-focus`).
// Same arrangement as `kit/Select` and `kit/Slider`.

import React from 'react';
import { Toggle, type ToggleProps } from '@/components/shared/controls/Toggle';

export type KitToggleProps = Omit<ToggleProps, 'look' | 'accent'>;

export const KitToggle: React.FC<KitToggleProps> = (props) => <Toggle {...props} look="kit" />;
