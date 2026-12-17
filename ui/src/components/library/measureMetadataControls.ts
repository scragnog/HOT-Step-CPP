// measureMetadataControls.ts — the measurement defaults and device options.
//
// Split out of the dialog so the sheet stays about the measurement itself, and
// so the settings page and the sheet read one copy of the persisted defaults.

import { useTranslation } from 'react-i18next';
import type { MetadataMeasurementBackends, MetadataMeasurementDevice } from '../../../../server/src/contracts/preferences';
import { usePersistedState } from '@/hooks/usePersistedState';

export const DEFAULT_METADATA_BACKENDS: MetadataMeasurementBackends = {
  bpmBackend: 'beat-this',
  keyBackend: 'sheetsage2',
  device: 'auto',
};

export const backendNames = { 'beat-this': 'Beat This!', sheetsage2: 'SheetSage2', essentia: 'Essentia' };
export const BPM_BACKEND_OPTIONS = (['beat-this', 'essentia'] as const).map((value) => ({
  value,
  label: backendNames[value],
}));
export const KEY_BACKEND_OPTIONS = (['sheetsage2', 'essentia'] as const).map((value) => ({
  value,
  label: backendNames[value],
}));

export function useMeasurementDeviceControl() {
  const { t } = useTranslation();
  const options: { value: MetadataMeasurementDevice; label: string }[] = [
    { value: 'auto', label: t('metadata.measureDeviceAuto', 'Auto') },
    { value: 'gpu', label: t('metadata.measureDeviceGpu', 'GPU') },
    { value: 'cpu', label: t('metadata.measureDeviceCpu', 'CPU') },
  ];
  return {
    label: t('metadata.measureDevice', 'Detector device'),
    description: t(
      'metadata.measureDeviceDesc',
      'For Beat This! and SheetSage2. Auto uses the GPU when its queue is free and the CPU when it is busy. GPU waits its turn. CPU skips the GPU queue.',
    ),
    options,
  };
}

export function useMetadataMeasurementDefaults() {
  return usePersistedState(
    'hs-metadata-measurement-backends',
    DEFAULT_METADATA_BACKENDS,
    (stored) => ({
      bpmBackend:
        stored?.bpmBackend === 'essentia' ? 'essentia' : DEFAULT_METADATA_BACKENDS.bpmBackend,
      keyBackend:
        stored?.keyBackend === 'essentia' ? 'essentia' : DEFAULT_METADATA_BACKENDS.keyBackend,
      device:
        stored?.device === 'cpu' || stored?.device === 'gpu'
          ? stored.device
          : DEFAULT_METADATA_BACKENDS.device,
    }),
  );
}

