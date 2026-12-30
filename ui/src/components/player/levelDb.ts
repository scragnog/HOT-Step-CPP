export const LEVEL_FLOOR_DB = -90;

export interface LevelDb { peakDb: number; rmsDb: number }

const toDb = (linear: number) => linear > 0
  ? Math.max(LEVEL_FLOOR_DB, 20 * Math.log10(linear)) : LEVEL_FLOOR_DB;

export function levelDb(samples: ArrayLike<number>): LevelDb {
  let peak = 0;
  let squares = 0;
  for (let i = 0; i < samples.length; i++) {
    peak = Math.max(peak, Math.abs(samples[i]));
    squares += samples[i] * samples[i];
  }
  return { peakDb: toDb(peak), rmsDb: toDb(samples.length ? Math.sqrt(squares / samples.length) : 0) };
}

/** Aggregate frame readings into a 200 ms display update and a rolling 1 s peak. */
export class LevelDisplay {
  private peaks: { time: number; db: number }[] = [];
  private power = 0;
  private frames = 0;
  private lastUpdate: number | undefined;

  reset() {
    this.peaks = [];
    this.power = 0;
    this.frames = 0;
    this.lastUpdate = undefined;
  }

  add(time: number, level: LevelDb): LevelDb | undefined {
    this.lastUpdate ??= time;
    this.peaks.push({ time, db: level.peakDb });
    while (this.peaks.length && time - this.peaks[0].time >= 1000) this.peaks.shift();
    this.power += level.rmsDb <= LEVEL_FLOOR_DB ? 0 : 10 ** (level.rmsDb / 10);
    this.frames++;
    if (time - this.lastUpdate < 200) return undefined;
    const peakDb = this.peaks.reduce((peak, sample) => Math.max(peak, sample.db), LEVEL_FLOOR_DB);
    const rmsDb = toDb(Math.sqrt(this.power / this.frames));
    this.power = 0;
    this.frames = 0;
    this.lastUpdate = time;
    return { peakDb, rmsDb };
  }
}

/** Force speaker-layout mono upmix before splitting; never connect this tap to output. */
export function createStereoAnalysers(tap: AudioNode): { left: AnalyserNode; right: AnalyserNode; disconnect: () => void } {
  const stereo = tap.context.createGain();
  stereo.channelCount = 2;
  stereo.channelCountMode = 'explicit';
  stereo.channelInterpretation = 'speakers';
  const splitter = tap.context.createChannelSplitter(2);
  const left = tap.context.createAnalyser();
  const right = tap.context.createAnalyser();
  left.fftSize = right.fftSize = 2048;
  tap.connect(stereo);
  stereo.connect(splitter);
  splitter.connect(left, 0);
  splitter.connect(right, 1);
  return { left, right, disconnect: () => { tap.disconnect(stereo); stereo.disconnect(); splitter.disconnect(); } };
}
