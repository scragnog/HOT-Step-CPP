// PlayerRta.tsx — the Compare view's Live spectrum (RTA) for whatever the player is playing.
// Reads the same shared tap as SpectrumAnalyzer, through its own AnalyserNode.

import { useCallback, useEffect, useRef, useState } from 'react';
import { pitchTapNode } from '@/audio/pitchShift';
import { HEIGHT, LEFT, LiveTrace, SpectrumGrid, spectrumLabels } from '../compare-studio/CompareSpectrum';

const MIN_HZ = 20;
const MAX_HZ = 20_000;

export function PlayerRta() {
  const graphRef = useRef<SVGSVGElement>(null);
  const [width, setWidth] = useState(640);
  const [analyser, setAnalyser] = useState<AnalyserNode | null>(null);
  useEffect(() => {
    const tap = pitchTapNode();
    if (!tap) return;
    const node = tap.context.createAnalyser();
    node.fftSize = 8192; // LiveTrace assumes the Compare view's 8192-point FFT
    node.smoothingTimeConstant = 0.8;
    tap.connect(node);
    setAnalyser(node);
    return () => { tap.disconnect(node); setAnalyser(null); };
  }, []);
  useEffect(() => {
    const graph = graphRef.current;
    if (!graph) return;
    const observer = new ResizeObserver(() => setWidth(Math.max(graph.clientWidth, 260)));
    observer.observe(graph);
    return () => observer.disconnect();
  }, []);
  const right = width - 22;
  const xAt = useCallback(
    (hz: number) => LEFT + (right - LEFT) * Math.log(hz / MIN_HZ) / Math.log(MAX_HZ / MIN_HZ),
    [right],
  );
  const getAnalyser = useCallback(() => analyser, [analyser]);
  return (
    <svg ref={graphRef} viewBox={`0 0 ${width} ${HEIGHT}`} className="block w-full" style={{ height: HEIGHT }}
      role="img" aria-label="Live spectrum in dBFS, 20 Hz to 20 kHz">
      <SpectrumGrid xAt={xAt} right={right} labels={spectrumLabels(width)} />
      <LiveTrace id="player" getAnalyser={getAnalyser} xAt={xAt}
        color="text-pink-600 dark:text-pink-400" peakHold={false} />
    </svg>
  );
}
