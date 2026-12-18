// mm3RecipeOrder.ts — the order the Mm3 recipe cards render in.
//
// One owner: `Mm3TrainCard` derives the active recipe from it and
// `Mm3RecipeForm` renders the cards in it. Fast is first since 2026-11-07, after
// it won the blind listen; the order is not the server's preset table order.

import type { Mm3PresetName } from '@/services/training/mm3-types';

export const MM3_PRESET_ORDER: Mm3PresetName[] = ['fast', 'balanced', 'thorough'];
