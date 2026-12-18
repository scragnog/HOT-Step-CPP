import type { ModuleDef } from '../types.ts';

import { samplerParamsCore } from './samplerParamsCore.ts';
import { samplerParamsYue } from './samplerParamsYue.ts';

export const samplerParams: NonNullable<ModuleDef['params']> = [
  ...samplerParamsCore,
  ...samplerParamsYue,
];
