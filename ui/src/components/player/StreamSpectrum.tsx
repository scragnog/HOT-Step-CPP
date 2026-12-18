import { logDebug, logError } from '@/utils/log';
// StreamSpectrum.tsx — the spectrum analyser for a track that is still rendering.
//
// A SECOND audioMotion instance, not a reroute of the existing one, and that is
// the whole design.
//
// SpectrumAnalyzer.tsx attaches to an HTMLMediaElement via
// createMediaElementSource, which permanently redirects that element's audio
// through audioMotion's own AudioContext — which is exactly why that file warns
// never to unmount it. A live render has no media element at all: its audio is a
// Web Audio graph at the stream's own 44.1 kHz. Pushing it through a media
// element to satisfy the existing component would mean a MediaStream hop, a
// resample, and a second copy of the audio to keep from double-playing.
//
// So this instance is built on the STREAM's context with `connectSpeakers:
// false`. It observes the same gain node the speakers hear and outputs nothing
// itself, so the audio path is untouched — still gain → destination at 44.1 kHz,
// which is what keeps the window splices sample-exact.
//
// Same visual preset as SpectrumAnalyzer (audioMotion.ts), deliberately:
// switching to a streaming track should not change what the analyser looks like.

import React, { useCallback, useEffect, useRef } from 'react';
import { useAsyncEffect } from '@/hooks/useAsyncEffect';
import { useMm3StreamAudio, mm3StreamGraph } from '@/stores/mm3StreamStore';
import { createAudioMotion, type AudioMotionInstance } from './audioMotion';
import { SpectrumShell } from './SpectrumShell';

interface StreamSpectrumProps {
  visible: boolean;
}

export const StreamSpectrum: React.FC<StreamSpectrumProps> = ({ visible }) => {
  const s = useMm3StreamAudio();
  const containerRef = useRef<HTMLDivElement>(null);
  const analyzerRef = useRef<AudioMotionInstance | null>(null);
  const boundRef = useRef<AudioNode | null>(null);

  // Bind once per stream graph. A new render builds a new AudioContext, so the
  // old instance is destroyed here — unlike the media-element analyser, that is
  // safe: this one drives no audio, it only watches.
  useAsyncEffect(
    useCallback(
      async (signal) => {
        const graph = mm3StreamGraph();
        const container = containerRef.current;
        if (!container || !graph) return;
        if (analyzerRef.current && boundRef.current === graph.node) return;

        if (analyzerRef.current) {
          try {
            analyzerRef.current.destroy();
          } catch {
            /* already gone */
          }
          analyzerRef.current = null;
        }

        try {
          const analyzer = await createAudioMotion(container, {
            audioCtx: graph.ctx,
            source: graph.node,
            // The stream store already connects gain → destination. Letting
            // audioMotion connect to the speakers too would play everything twice.
            connectSpeakers: false,
          });
          if (signal.aborted) {
            try {
              analyzer.destroy();
            } catch {
              /* already gone */
            }
            return;
          }
          analyzerRef.current = analyzer;
          boundRef.current = graph.node;
          logDebug(
            'StreamSpectrum',
            `bound to the live render graph (${s.chunks} decoded chunks, job ${s.jobId ?? ''})`,
          );
        } catch (err) {
          logError('StreamSpectrum', 'failed to initialise:', err);
        }
        // s.chunks: the graph does not exist until the first window has been
        // decoded, so this has to re-run when one arrives.
      },
      [s.chunks, s.jobId],
    ),
  );

  useEffect(() => {
    const a = analyzerRef.current;
    if (!a) return;
    if (visible && s.playing) a.start();
    else a.stop();
  }, [visible, s.playing]);

  useEffect(
    () => () => {
      try {
        analyzerRef.current?.destroy();
      } catch {
        /* already gone */
      }
      analyzerRef.current = null;
      boundRef.current = null;
    },
    [],
  );

  return (
    <SpectrumShell ref={containerRef} visible={visible} borderColor="rgba(249, 115, 22, 0.35)" />
  );
};
