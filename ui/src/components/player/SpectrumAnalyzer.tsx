import { logDebug, logError } from '@/utils/log';
// SpectrumAnalyzer.tsx — audioMotion-analyzer wrapper for real-time spectrum visualization
//
// Uses the house audioMotion preset (see audioMotion.ts).
// Connects to the audio source via an HTMLMediaElement from wavesurfer.
//
// IMPORTANT: This component must stay mounted once created — never conditionally
// render it. destroy() would tear down its end of the audio graph. Use the
// `visible` prop to show/hide instead.
//
// It does NOT capture the media element. pitchShift.ts owns the decks' route to
// the speakers (an element can only be captured once, and the pitch shifter has
// to sit in that route), so this reads the tap node it exposes. That also means
// the analyser shows what you are actually hearing, pitch shift included, and
// that it never needs reconnecting when the deck changes — the tap does not.

import { useCallback, useEffect, useRef } from 'react';
import { useAsyncEffect } from '@/hooks/useAsyncEffect';
import { registerAudioMotion } from '@/stores/discoStore';
import { pitchAttachElement, pitchTapNode } from '@/audio/pitchShift';
import { createAudioMotion, type AudioMotionInstance } from './audioMotion';
import { SpectrumShell } from './SpectrumShell';

interface SpectrumAnalyzerProps {
  /** The HTMLMediaElement to analyze (from wavesurfer's getMediaElement) */
  mediaElement: HTMLMediaElement | null;
  /** Whether the analyzer is visible */
  visible: boolean;
  /** Whether audio is currently playing */
  isPlaying: boolean;
}

export const SpectrumAnalyzer: React.FC<SpectrumAnalyzerProps> = ({
  mediaElement,
  visible,
  isPlaying,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const analyzerRef = useRef<AudioMotionInstance | null>(null);
  const connectedElementRef = useRef<HTMLMediaElement | null>(null);

  // Initialize analyzer — only once per media element, never destroy
  useAsyncEffect(
    useCallback(
      async (signal) => {
      if (!containerRef.current || !mediaElement) {
        logDebug(
          'SpectrumAnalyzer',
          'Skip init: container=',
          !!containerRef.current,
          'media=',
          !!mediaElement,
        );
        return;
      }

      // Make sure this deck is in the shared chain, then read the one node that
      // carries every deck. A later deck changes nothing here.
      pitchAttachElement(mediaElement);
      const source = pitchTapNode();
      if (analyzerRef.current) {
        connectedElementRef.current = mediaElement;
        return;
      }
      if (!source) {
        logError('SpectrumAnalyzer', 'no audio graph to analyse');
        return;
      }

      try {
        const analyzer = await createAudioMotion(containerRef.current, {
          source,
          // The tap already feeds the speakers; a second path would double it.
          connectSpeakers: false,
        });
        // Unmounted while the import resolved: there is no graph to attach to
        // and creating one now would outlive the component.
        if (signal.aborted) return;
        analyzerRef.current = analyzer;
        connectedElementRef.current = mediaElement;
        registerAudioMotion(analyzer);
        logDebug('SpectrumAnalyzer', 'Created + registered audioMotion');
      } catch (err) {
        logError('SpectrumAnalyzer', 'Failed to initialize:', err);
      }
      },
      [mediaElement],
    ),
  );

  // Toggle animation based on visibility + play state
  useEffect(() => {
    if (!analyzerRef.current) return;
    if (visible && isPlaying) {
      analyzerRef.current.start();
    } else {
      // Stop animation loop when hidden OR when visible but paused
      analyzerRef.current.stop();
    }
  }, [visible, isPlaying]);

  return (
    <SpectrumShell ref={containerRef} visible={visible} borderColor="rgba(168, 85, 247, 0.25)" />
  );
};
