// types.ts — the shapes the shared stem mixer and its consumers exchange.
//
// Split out of `StemMixer.tsx` so an importer that only needs the shapes (the
// cover studio's stem store) does not pull the component and its audio engine
// into its module graph. `StemMixer.tsx` re-exports both, so every existing
// `from '@/components/shared/StemMixer'` import keeps working.

export interface MixerStemInfo {
  name: string;
  category: 'vocals' | 'instruments' | 'drums' | 'other';
  audioUrl: string; // direct URL to WAV/audio file
  index: number;
  stage?: number; // optional — used by SuperSep stems
}

export interface StemControl {
  index: number;
  volume: number;
  muted: boolean;
}
