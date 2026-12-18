// waveform.ts — the waveform that grows as windows arrive.
//
// Ledger 205.2. Deliberately not React state: a six-minute track is ~14 k
// floats, which a canvas reads directly. `peaksVersion` in the store is the
// render trigger.

/** Waveform resolution. 40 buckets/s is ~14 k floats for a six-minute track —
 *  finer than the bar width any canvas here can draw, and cheap. */
export const PEAK_RATE = 40;

/** The mutable peak arrays a receiver carries. */
export interface PeakSink {
  peaks: Float32Array;
  peakCount: number;
}

/** Append one decoded window's max-abs envelope, growing the array as needed. */
export function appendPeaks(r: PeakSink, buf: AudioBuffer): void {
  const per = Math.max(1, Math.round(buf.sampleRate / PEAK_RATE));
  const n = Math.ceil(buf.length / per);
  if (r.peakCount + n > r.peaks.length) {
    const grown = new Float32Array(Math.max(r.peaks.length * 2, r.peakCount + n + 1024));
    grown.set(r.peaks.subarray(0, r.peakCount));
    r.peaks = grown;
  }
  // Max-abs across both channels, so a hard-panned moment is not drawn as silence.
  const L = buf.getChannelData(0);
  const R = buf.numberOfChannels > 1 ? buf.getChannelData(1) : L;
  for (let b = 0; b < n; b++) {
    const from = b * per;
    const to = Math.min(from + per, buf.length);
    let m = 0;
    for (let i = from; i < to; i++) {
      const a = Math.abs(L[i]) > Math.abs(R[i]) ? Math.abs(L[i]) : Math.abs(R[i]);
      if (a > m) m = a;
    }
    r.peaks[r.peakCount++] = m;
  }
}
