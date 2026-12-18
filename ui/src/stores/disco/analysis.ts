/**
 * disco/analysis.ts — the energy sources the disco loop reads: the pre-analysed
 * JSON window lookup, and the full-mix analyser used when that JSON is absent.
 *
 * Split out of `discoStore.ts` so the store keeps state and the
 * animation loop; this module owns the audio taps and imports nothing from it.
 * The server-generated JSON is preferred because it is a pure array index with
 * zero Web Audio overhead; the analyser is the fallback for a track whose stem
 * extraction predates disco data.
 */

/** Look up normalised energy at a given time */
export function getEnergyAtTime(
  energyArray: number[] | undefined,
  fps: number,
  timeSec: number,
): number {
  if (!energyArray || energyArray.length === 0) return -1;
  const idx = Math.floor(timeSec * fps);
  if (idx < 0 || idx >= energyArray.length) return 0;
  return energyArray[idx];
}

// ── Audio: Full Mix Fallback ─────────────────────────────────────────────────

let fallbackAnalyser: AnalyserNode | null = null;
let fallbackFreqData: Uint8Array<ArrayBuffer> | null = null;
let fallbackBinStart = 0;
let fallbackBinEnd = 0;

/** The parts of an AudioMotionAnalyzer this fallback taps: its context and the
 *  nodes it already decoded. Structural so the analyser package stays a
 *  runtime-only dependency. */
export function registerAudioMotion(instance: {
  audioCtx: AudioContext;
  connectedSources?: AudioNode[];
}): void {
  try {
    const ctx: AudioContext = instance.audioCtx;
    fallbackAnalyser = ctx.createAnalyser();
    fallbackAnalyser.fftSize = 2048;
    fallbackAnalyser.smoothingTimeConstant = 0.15;
    const sources = instance.connectedSources;
    if (sources?.[0]) sources[0].connect(fallbackAnalyser);
    fallbackFreqData = new Uint8Array(fallbackAnalyser.frequencyBinCount);
    const binHz = ctx.sampleRate / fallbackAnalyser.fftSize;
    fallbackBinStart = Math.floor(50 / binHz);
    fallbackBinEnd = Math.ceil(180 / binHz);
  } catch {
    /* non-fatal */
  }
}

export function unregisterAudioMotion(): void {
  fallbackAnalyser = null;
  fallbackFreqData = null;
}

export function readFallbackEnergy(): number {
  if (!fallbackAnalyser || !fallbackFreqData) return 0;
  fallbackAnalyser.getByteFrequencyData(fallbackFreqData);
  let sum = 0,
    count = 0;
  for (let i = fallbackBinStart; i <= fallbackBinEnd && i < fallbackFreqData.length; i++) {
    sum += fallbackFreqData[i];
    count++;
  }
  return count > 0 ? sum / count / 255 : 0;
}
