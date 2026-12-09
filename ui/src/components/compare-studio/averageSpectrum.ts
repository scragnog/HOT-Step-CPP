// The player spectra use audioMotion's Web Audio analyser with an 8192-sample
// FFT. Sample the same native FFT offline so both sources can be compared
// before playback and independent of the audition gains.
const FFT_SIZE = 8192;
const MAX_FRAMES = 96;
const RENDER_QUANTUM = 128;
// Web Audio's Blackman window has a gain of 0.42. A full-scale sinusoid
// contributes half its amplitude to each side of the FFT.
export const FULL_SCALE_POWER = (0.42 / 2) ** 2;

export interface AverageSpectrum {
  binHz: number;
  averageDb: Float32Array;
  peakDb: Float32Array;
}

const cache = new WeakMap<AudioBuffer, AverageSpectrum>();

export async function averageSpectrum(audio: AudioBuffer, signal: AbortSignal): Promise<AverageSpectrum> {
  signal.throwIfAborted();
  const cached = cache.get(audio);
  if (cached) return cached;

  const channels = audio.numberOfChannels;
  const frames = Math.min(MAX_FRAMES, Math.ceil(audio.length / FFT_SIZE));
  const length = frames * FFT_SIZE + RENDER_QUANTUM;
  const { sampleRate } = audio;
  const context = new OfflineAudioContext(channels, length, sampleRate);
  const excerpts = context.createBuffer(channels, length, sampleRate);
  const lastStart = Math.max(0, audio.length - FFT_SIZE);
  for (let channel = 0; channel < channels; channel++) {
    const samples = audio.getChannelData(channel);
    const output = excerpts.getChannelData(channel);
    for (let frame = 0; frame < frames; frame++) {
      const offset = Math.round(lastStart * frame / Math.max(1, frames - 1));
      output.set(samples.subarray(offset, offset + FFT_SIZE), frame * FFT_SIZE);
    }
  }

  const source = context.createBufferSource();
  const splitter = context.createChannelSplitter(channels);
  const merger = context.createChannelMerger(channels);
  source.buffer = excerpts;
  source.connect(splitter);
  merger.connect(context.destination);
  const analysers = Array.from({ length: channels }, (_, channel) => {
    const analyser = context.createAnalyser();
    analyser.fftSize = FFT_SIZE;
    analyser.smoothingTimeConstant = 0;
    splitter.connect(analyser, channel);
    analyser.connect(merger, 0, channel);
    return analyser;
  });

  const bins = new Float32Array(FFT_SIZE / 2);
  const framePower = new Float64Array(bins.length);
  const totalPower = new Float64Array(bins.length);
  const peakPower = new Float64Array(bins.length);
  const captures = Array.from({ length: frames }, (_, frame) => {
    // suspend() rounds up to a render-quantum boundary.
    const time = ((frame + 1) * FFT_SIZE - RENDER_QUANTUM / 2) / sampleRate;
    return context.suspend(time).then(async () => {
      try {
        if (signal.aborted) return;
        framePower.fill(0);
        for (const analyser of analysers) {
          analyser.getFloatFrequencyData(bins);
          for (let bin = 0; bin < bins.length; bin++) {
            framePower[bin] += 10 ** (bins[bin] / 10);
          }
        }
        for (let bin = 0; bin < bins.length; bin++) {
          const power = framePower[bin] / channels;
          totalPower[bin] += power;
          peakPower[bin] = Math.max(peakPower[bin], power);
        }
      } finally {
        await context.resume();
      }
    });
  });
  source.start();
  await Promise.all([context.startRendering(), ...captures]);
  signal.throwIfAborted();

  const toDb = (power: number) => 10 * Math.log10(power / FULL_SCALE_POWER);
  const result = {
    binHz: sampleRate / FFT_SIZE,
    averageDb: Float32Array.from(totalPower, power => toDb(power / frames)),
    peakDb: Float32Array.from(peakPower, toDb),
  };
  cache.set(audio, result);
  return result;
}
