import type { MidiModel } from '@/services/midiStudioApi';

/** The transcription models the picker offers, with their parameter counts. */
export const MODEL_INFO: Array<{ id: MidiModel; params: string }> = [
  { id: 'small', params: '103M' },
  { id: 'medium', params: '307M' },
  { id: 'large', params: '1.4B' },
  { id: 'dettato', params: '28M' },
];
