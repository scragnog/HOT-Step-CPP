// useNumericParam.ts — read, write and reset one numeric global param by key.
//
// The dropdowns used to name both halves of every knob at the call site
// (`gp.batchSize`, `gp.setBatchSize`), so a control and its field had to agree
// twice. A generic control over a descriptor knows only the key, and this hook
// is the one place that turns a key into the getter and the generated setter.
//
// The write goes through `paramSet` (the store's setter-name map), so adding a
// field to the store keeps working without adding a case here.

import { paramSet, useGlobalParamsSlice } from '@/stores/globalParamsStore';
import type { NumericParamKey } from './descriptors';

export interface NumericParam {
  value: number;
  set: (value: number) => void;
}

export function useNumericParam(key: NumericParamKey): NumericParam {
  const value = useGlobalParamsSlice([key])[key];
  const set = (next: number) => paramSet(key, next);
  // The slice subscription covers this one field, so the control re-renders
  // exactly when its own value moves.
  return { value, set };
}
