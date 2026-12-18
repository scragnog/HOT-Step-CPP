import { useBackendStore } from '@/stores/backendStore';
import { expandWildcards, hasWildcards, randomWildcardSeed } from '@/utils/wildcardUtils';
import { createContentParams } from './createContent';
import type { GenerationParams } from '@/types';
import type { Yue2Continuation } from '../../../../server/src/contracts/yue2Continuation';

/** The content params a render would send, as Generate assembles them. */
export function assembleCreateParams(opts: {
  compose: { autoExpand: boolean; loraTrigger: string; beatIntro: boolean; introBars: number };
  effectiveCaption: string;
  lyrics: string;
  negativePrompt: string;
  instrumental: boolean;
  title: string;
  artist: string;
  subject: string;
  bpm: number;
  keyScale: string;
  timeSignature: string;
  duration: number;
  vocalLanguage: string;
  sourceLatentUrl: string;
  continuation: Yue2Continuation | undefined;
  mm3Mode: boolean;
  activeBackendId: string;
  gpRandomSeed: boolean;
  gpSeed: GenerationParams['seed'];
}): Partial<GenerationParams> {
  const {
    compose,
    effectiveCaption,
    lyrics,
    negativePrompt,
    instrumental,
    title,
    artist,
    subject,
    bpm,
    keyScale,
    timeSignature,
    duration,
    vocalLanguage,
    sourceLatentUrl,
    continuation,
    mm3Mode,
    activeBackendId,
    gpRandomSeed,
    gpSeed,
  } = opts;
  // Wildcard auto-expand: reproducible from the DiT seed when it's locked,
  // fresh randomness when the seed is random anyway
  const wcSeed = gpRandomSeed ? randomWildcardSeed() : Number(gpSeed);
  const resolvedCaption =
    compose.autoExpand && hasWildcards(effectiveCaption)
      ? expandWildcards(effectiveCaption, wcSeed, 0)
      : effectiveCaption;
  const resolvedLyrics =
    compose.autoExpand && hasWildcards(lyrics) ? expandWildcards(lyrics, wcSeed, 0) : lyrics;

  return createContentParams(
    {
      caption: effectiveCaption,
      lyrics,
      negativePrompt,
      instrumental,
      loraTrigger: compose.loraTrigger,
      beatIntro: compose.beatIntro,
      introBars: compose.introBars,
      title,
      artist,
      subject,
      bpm,
      keyScale,
      timeSignature,
      duration,
      vocalLanguage,
      sourceLatentUrl,
      yue2Continuation: continuation,
    },
    {
      mm3Mode,
      yue2Active: activeBackendId === 'yue2',
      durationMax: useBackendStore.getState().capabilities[activeBackendId]?.core.duration.max,
      resolvedCaption,
      resolvedLyrics,
    },
  );
}
