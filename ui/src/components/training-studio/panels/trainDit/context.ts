import type { ReactNode } from 'react';
import type { useTranslation } from 'react-i18next';
import type { NumericFieldProps } from '../../shared/NumericField';
import type { DitAdapterType, TrainDitStage } from '@/services/trainingApi';
import type { CropMode, DitMethod, DitQuality, TrainDitFormState } from './model';

export type DitSchedule = {
  steps: number;
  effectiveBatch: number;
  warmup: number;
} | null;

export type DitFormContext = {
  value: TrainDitFormState;
  onChange: (patch: Partial<TrainDitFormState>) => void;
  lock: boolean;
  t: ReturnType<typeof useTranslation>['t'];
  P: (
    key: string,
    meta?: string,
    opts?: { className?: string; onReset?: () => void },
  ) => ReactNode;
  N: (key: string, props: Omit<NumericFieldProps, 'label' | 'info'>) => ReactNode;
  onReset: <K extends keyof TrainDitFormState>(key: K) => (() => void) | undefined;
  D: TrainDitFormState;
  isLokr: boolean;
  method: DitMethod;
  cropMode: CropMode;
  cropShown: number;
  pickCropMode: (mode: CropMode) => void;
  setCropValue: (raw: string) => void;
  pickQuality: (q: DitQuality) => void;
  pickType: (ty: DitAdapterType) => void;
  pickMethod: (m: DitMethod) => void;
  toggleStage: (stage: TrainDitStage, on: boolean) => void;
  num: (raw: string, fallback: number) => number;
  trimmed: string;
  adapterNameOk: boolean;
  cropRangeOk: boolean;
  tWindowOk: boolean;
  lokrFactorOk: boolean;
  cropOk: boolean;
  lrOk: boolean;
  seedOk: boolean;
  schedule: DitSchedule;
  ditModel: string;
};
