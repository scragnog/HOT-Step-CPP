// PlayerRta.tsx — the Compare view's Live spectrum (RTA) for whatever the player is playing.
// Reads the same shared tap as SpectrumAnalyzer, through its own AnalyserNode.

import { useCallback, useEffect, useRef, useState } from 'react';
import { pitchTapNode } from '@/audio/pitchShift';
import { LiveTrace, SpectrumGrid } from '@/components/shared/visual/SpectrumPlot';
import { HEIGHT, LEFT, hzToX, spectrumLabels } from '@/components/shared/visual/spectrumPlot';

export function PlayerRta() {
  const graphRef = useRef<SVGSVGElement>(null);
  const [width, setWidth] = useState(640);
  const analyserRef = useRef<AnalyserNode | null>(null);
  useEffect(() => {
    const tap = pitchTapNode();
    if (!tap) return;
    const node = tap.context.createAnalyser();
    node.fftSize = 8192; // LiveTrace assumes the Compare view's 8192-point FFT
    node.smoothingTimeConstant = 0.8;
    tap.connect(node);
    analyserRef.current = node;
    return () => { tap.disconnect(node); analyserRef.current = null; };
  }, []);
  useEffect(() => {
    const graph = graphRef.current;
    if (!graph) return;
    const observer = new ResizeObserver(() => setWidth(Math.max(graph.clientWidth, 260)));
    observer.observe(graph);
    return () => observer.disconnect();
  }, []);
  const right = width - 22;
  const xAt = useCallback((hz: number) => hzToX(hz, LEFT, right), [right]);
  const getAnalyser = useCallback(() => analyserRef.current, []);
  return (
    <svg ref={graphRef} viewBox={`0 0 ${width} ${HEIGHT}`} className="block w-full" style={{ height: HEIGHT }}
      role="img" aria-label="Live spectrum in dBFS, 20 Hz to 20 kHz">
      <SpectrumGrid xAt={xAt} right={right} labels={spectrumLabels(width)} />
      <LiveTrace id="player" getAnalyser={getAnalyser} xAt={xAt}
        color="text-pink-600 dark:text-pink-400" peakHold={false} />
    </svg>
  );
}
