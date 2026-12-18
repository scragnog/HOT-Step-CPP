import { createContext, useContext, type ReactNode } from 'react';
import type { TFunction } from 'i18next';
import type { LmSize } from '@/services/trainingApi';
import type { NumericFieldProps } from '../../shared/NumericField';
import type { readNumeric } from '../../lib/numericInput';
import type { LmMethod, Props, TrainLmFormState } from './model';
import type { TrainLmStage } from '@/services/trainingApi';

export interface LmFormApi {
  value: TrainLmFormState;
  onChange: Props['onChange'];
  lock: boolean;
  D: TrainLmFormState;
  t: TFunction;
  num: typeof readNumeric;
  onReset: <K extends keyof TrainLmFormState>(key: K) => (() => void) | undefined;
  toggleStage: (stage: TrainLmStage, on: boolean) => void;
  pickMethod: (m: LmMethod) => void;
  method: LmMethod;
  adapterNameOk: boolean;
  sizes: LmSize[];
  defaultForSize: string;
  lmModels: string[];
  modelsUnknown: boolean;
  noLmForSize: boolean;
  vram: Props['vram'];
  P: (key: string, meta?: string, opts?: { className?: string; onReset?: () => void }) => ReactNode;
  N: (key: string, props: Omit<NumericFieldProps, 'label' | 'info'>) => ReactNode;
}

export const LmFormContext = createContext<LmFormApi | null>(null);

export function useLmForm(): LmFormApi {
  const api = useContext(LmFormContext);
  if (!api) throw new Error('useLmForm must be used inside TrainLmForm');
  return api;
}
