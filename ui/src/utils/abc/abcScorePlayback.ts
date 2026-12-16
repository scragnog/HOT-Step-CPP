import abcjs, { type SynthOptions, type TuneObject } from 'abcjs';
import { toast } from 'react-toastify';
import i18n from '@/i18n';
import { errorMessage } from '@/utils/format/errorMessage';

export const scoreSynthOptions = {
  soundFontUrl: '/soundfonts/fluidr3-gm-cbd6b6f/',
  // abcjs uses this gain for FluidR3_GM only when its CDN URL matches exactly.
  soundFontVolumeMultiplier: 3,
} satisfies SynthOptions;

/** The preview has piano, choir and percussion. Map other programs to piano for playback. */
export function withBundledScorePrograms(tune: TuneObject): TuneObject {
  const setUpAudio = tune.setUpAudio.bind(tune);
  tune.setUpAudio = options => {
    const audio = setUpAudio(options);
    for (const track of audio.tracks) {
      for (const event of track) {
        if (event.cmd !== 'text' && event.instrument !== undefined
          && event.instrument !== 52 && event.instrument !== 128) {
          event.instrument = 0;
        }
      }
    }
    return audio;
  };
  return tune;
}

export function reportScorePlaybackError(error: unknown): void {
  toast.error(i18n.t('scorePlayback.failed', 'Could not play the lead sheet. {{detail}}', {
    detail: errorMessage(error),
  }), { toastId: 'score-playback-error' });
}

type Controller = InstanceType<typeof abcjs.synth.SynthController>;

// abcjs 6.7 leaves isLoading set if priming rejects. Its transport only removes
// the spinner after a fulfilled play promise. Play and scrub both go through
// runWhenReady, which is present at runtime but omitted from abcjs's types.
export function createScoreController(): Controller {
  const controller = new abcjs.synth.SynthController() as Controller & {
    isLoading: boolean;
    runWhenReady(action: (arg: unknown) => unknown, arg: unknown): Promise<unknown>;
  };
  const runWhenReady = controller.runWhenReady;
  controller.runWhenReady = async (action, arg) => {
    try {
      return await runWhenReady(action, arg);
    } catch (error) {
      controller.isLoading = false;
      reportScorePlaybackError(error);
    }
  };
  return controller;
}
