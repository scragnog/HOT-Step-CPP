// audioMotion.ts — one look and one lazy loader for audioMotion-analyzer.
//
// Two components draw the same analyser (SpectrumAnalyzer for a file, and
// StreamSpectrum for a render still in progress). They used to repeat the whole
// option block, which is how the two views drift apart; they now spread this.
//
// The library is imported on mount, not at module scope: it is a canvas/render
// engine that dominates the player chunk, and most visits never open a spectrum.

/** The visual preset both views use. */
const AUDIO_MOTION_LOOK = {
  mode: 1, // 1/48th octave bands — very dense thin bars
  roundBars: true,
  colorMode: 'bar-level',
  gradient: 'prism',
  barSpace: 0.25, // tight spacing between bars
  reflexRatio: 0.5, // bottom half mirrors top — bars grow up + down
  reflexAlpha: 1, // full opacity reflection (not faded)
  reflexBright: 1, // match brightness
  bgAlpha: 0, // transparent — dark bg shows through
  overlay: true,
  showPeaks: false,
  smoothing: 0.7,
  showScaleX: false,
  showScaleY: false,
  maxFPS: 60,
} as const;

type AudioMotionCtor = (typeof import('audiomotion-analyzer'))['default'];
export type AudioMotionInstance = InstanceType<AudioMotionCtor>;

/**
 * Build an analyser on `container` with the house look plus the caller's own
 * source wiring. Async because the import happens here; the caller must assume
 * the component may have unmounted before it resolves.
 */
export async function createAudioMotion(
  container: HTMLElement,
  options: Record<string, unknown>,
): Promise<AudioMotionInstance> {
  const { default: AudioMotionAnalyzer } = await import('audiomotion-analyzer');
  return new AudioMotionAnalyzer(container, { ...AUDIO_MOTION_LOOK, ...options });
}
