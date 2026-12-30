import abcjs, { type SynthOptions, type TuneObject } from 'abcjs';
import { toast } from 'react-toastify';
import i18n from '@/i18n';
import { emit } from '@/utils/appEvents';
import { errorMessage } from '@/utils/format/errorMessage';

// Several transports can be mounted. Only signal the first start and last stop.
const playingScores = new Set<object>();

export function setScorePlaying(owner: object, playing: boolean): void {
  const wasPlaying = playingScores.size > 0;
  if (playing) playingScores.add(owner);
  else playingScores.delete(owner);
  const isPlaying = playingScores.size > 0;
  if (wasPlaying !== isPlaying) emit('score-playback-change', isPlaying);
}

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
export function createScoreController() {
  const controller = new abcjs.synth.SynthController() as Controller & {
    isLoading: boolean;
    isStarted: boolean;
    runWhenReady(action: (arg: unknown) => unknown, arg: unknown): Promise<unknown>;
  };
  // abcjs calls onFinished at the natural end, but uses pause() for
  // transport clicks, range stops and disposal. Loops stay active.
  const { load, pause } = controller;
  controller.load = (host, cursor, options) => load(host, {
    ...cursor,
    onStart() {
      setScorePlaying(controller, true);
      cursor?.onStart?.();
    },
    onFinished() {
      setScorePlaying(controller, false);
      cursor?.onFinished?.();
    },
  }, options);
  controller.pause = () => {
    pause();
    setScorePlaying(controller, false);
  };
  let playbackVersion = 0;
  const runWhenReady = controller.runWhenReady;
  controller.runWhenReady = async (action, arg) => {
    const version = playbackVersion;
    try {
      return await runWhenReady(value => {
        if (version === playbackVersion) return action(value);
      }, arg);
    } catch (error) {
      controller.isLoading = false;
      setScorePlaying(controller, false);
      reportScorePlaybackError(error);
    }
  };
  // abcjs pause() leaves isStarted set, so its next Play click would pause again.
  return Object.assign(controller, {
    pausePlayback() {
      playbackVersion++; // Cancel a Play that is still waiting for the SoundFont.
      controller.pause();
      controller.isStarted = false;
    },
  });
}
