// useStemPlayback.ts — the mixer's Web Audio engine: buffer loading, the
// start/pause/seek transport, the progress clock and the gain-node sync.
//
// Split out of `StemMixer.tsx`, which carried it inline beside the layout. The
// source graph was built twice — once to start, once to restart from a seeked
// position — and the two copies had to stay identical; both now go through
// `startSources`, so a seek cannot leave the graph in a different shape from a
// play.
//
// The component owns the controls (volume, mute, solo) because they are parent
// state; this hook only reads them, which is what lets the gain effect and the
// channel rows agree on one mute/solo rule (`stemGain`).

import { useCallback, useEffect, useRef, useState } from 'react';

import { logWarn } from '@/utils/log';
import { readMedia } from '../../../services/mediaTransport';
import { stemGain } from './model/mixGraph';
import type { MixerStemInfo, StemControl } from './types';

export interface StemPlaybackOptions {
  jobId: string;
  stems: MixerStemInfo[];
  controls: StemControl[];
  /** Channels soloed in the UI; any entry mutes every other channel. */
  soloed: Set<number>;
}

export function useStemPlayback({ jobId, stems, controls, soloed }: StemPlaybackOptions) {
  const [isPlaying, setIsPlaying] = useState(false);
  const audioContextRef = useRef<AudioContext | null>(null);
  const sourceNodesRef = useRef<Map<number, { source: AudioBufferSourceNode; gain: GainNode }>>(
    new Map(),
  );
  const buffersRef = useRef<Map<number, AudioBuffer>>(new Map());
  const [loadedStems, setLoadedStems] = useState<Set<number>>(new Set());
  const [loadingStems, setLoadingStems] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const playbackOffsetRef = useRef(0);
  const playbackStartTimeRef = useRef(0);
  const animationFrameRef = useRef<number | undefined>(undefined);

  // A different job means different audio: the UI state resets in the render
  // that sees the new id, while the imperative teardown of nodes already
  // playing stays in an effect.
  const [jobIdSeen, setJobIdSeen] = useState(jobId);
  if (jobIdSeen !== jobId) {
    setJobIdSeen(jobId);
    setIsPlaying(false);
    setLoadedStems(new Set());
    setDuration(0);
    setCurrentTime(0);
  }
  useEffect(() => {
    // Stop any active playback — null onended first to prevent stale callbacks
    sourceNodesRef.current.forEach(({ source }) => {
      source.onended = null;
      try {
        source.stop();
      } catch {
        /* best-effort cleanup; nothing to report */
      }
    });
    sourceNodesRef.current.clear();
    buffersRef.current.clear();
    playbackOffsetRef.current = 0;
  }, [jobId]);

  // Load audio buffers for preview
  const loadBuffers = useCallback(async () => {
    if (!audioContextRef.current) {
      audioContextRef.current = new AudioContext({ sampleRate: 44100 });
    }
    const ctx = audioContextRef.current;
    setLoadingStems(true);

    const loaded = new Set<number>();
    for (const stem of stems) {
      if (buffersRef.current.has(stem.index)) {
        loaded.add(stem.index);
        continue;
      }
      try {
        const url = stem.audioUrl;
        const res = await readMedia(url);
        const arrayBuf = await res.arrayBuffer();
        const audioBuf = await ctx.decodeAudioData(arrayBuf);
        buffersRef.current.set(stem.index, audioBuf);
        if (stem.index === stems[0].index) {
          setDuration(audioBuf.duration);
        }

        loaded.add(stem.index);
      } catch (err) {
        logWarn('StemMixer', `Failed to load stem ${stem.index}:`, err);
      }
    }
    setLoadedStems(loaded);
    setLoadingStems(false);
  }, [stems]);

  /** One source + gain node per stem, started `offset` seconds into the audio. */
  const startSources = useCallback(
    (ctx: AudioContext, offset: number) => {
      const startTime = ctx.currentTime + 0.05;
      for (const stem of stems) {
        const buf = buffersRef.current.get(stem.index);
        if (!buf) continue;

        const source = ctx.createBufferSource();
        source.buffer = buf;

        const gain = ctx.createGain();
        gain.gain.value = stemGain(
          controls.find((c) => c.index === stem.index),
          soloed,
          stem.index,
        );

        source.connect(gain);
        gain.connect(ctx.destination);
        source.start(startTime, offset);

        sourceNodesRef.current.set(stem.index, { source, gain });
        source.onended = () => {
          sourceNodesRef.current.delete(stem.index);
          if (sourceNodesRef.current.size === 0) {
            setIsPlaying(false);
            playbackOffsetRef.current = 0;
            setCurrentTime(0);
          }
        };
      }
      playbackStartTimeRef.current = ctx.currentTime;
    },
    [stems, controls, soloed],
  );

  const updateProgress = useCallback(() => {
    // Hoisted so each frame can schedule the next one.
    function frame() {
      const ctx = audioContextRef.current;
      if (!ctx || !isPlaying) return;
      const elapsed = ctx.currentTime - playbackStartTimeRef.current;
      const newTime = playbackOffsetRef.current + elapsed;
      if (duration > 0 && newTime >= duration) {
        setIsPlaying(false);
        playbackOffsetRef.current = 0;
      } else {
        setCurrentTime(newTime);
        animationFrameRef.current = requestAnimationFrame(frame);
      }
    }
    frame();
  }, [isPlaying, duration]);

  useEffect(() => {
    if (isPlaying) {
      animationFrameRef.current = requestAnimationFrame(updateProgress);
    } else {
      if (animationFrameRef.current) cancelAnimationFrame(animationFrameRef.current);
    }
    return () => {
      if (animationFrameRef.current) cancelAnimationFrame(animationFrameRef.current);
    };
  }, [isPlaying, updateProgress]);

  // Start/stop preview playback
  const togglePlayback = useCallback(async () => {
    if (isPlaying) {
      // Pause
      sourceNodesRef.current.forEach(({ source }) => {
        try {
          source.stop();
        } catch {
          /* best-effort cleanup; nothing to report */
        }
      });
      sourceNodesRef.current.clear();
      setIsPlaying(false);
      if (audioContextRef.current) {
        playbackOffsetRef.current +=
          audioContextRef.current.currentTime - playbackStartTimeRef.current;
      }
      return;
    }

    // Load if needed
    if (loadedStems.size < stems.length) {
      await loadBuffers();
    }

    const ctx = audioContextRef.current;
    if (!ctx) return;
    if (ctx.state === 'suspended') await ctx.resume();

    startSources(ctx, playbackOffsetRef.current);
    setIsPlaying(true);
  }, [isPlaying, stems, loadedStems, loadBuffers, startSources]);

  const handleSeek = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const time = parseFloat(e.target.value);
      setCurrentTime(time);
      playbackOffsetRef.current = time;

      // If playing, stop old sources and immediately restart from new position
      // (avoids the stale-closure problem of setTimeout + togglePlayback)
      if (isPlaying && audioContextRef.current) {
        // Null onended on old sources BEFORE stopping — prevents stale callbacks
        // from deleting new source nodes (same index) out of the map
        sourceNodesRef.current.forEach(({ source }) => {
          source.onended = null;
          try {
            source.stop();
          } catch {
            /* best-effort cleanup; nothing to report */
          }
        });
        sourceNodesRef.current.clear();

        startSources(audioContextRef.current, time);
      }
    },
    [isPlaying, startSources],
  );

  // Update gain nodes in real-time when controls change
  useEffect(() => {
    sourceNodesRef.current.forEach((node, idx) => {
      node.gain.gain.setValueAtTime(
        stemGain(
          controls.find((c) => c.index === idx),
          soloed,
          idx,
        ),
        audioContextRef.current?.currentTime ?? 0,
      );
    });
  }, [controls, soloed]);

  // Cleanup on unmount. The map instance is captured at setup: reading the ref
  // inside the cleanup would see whatever a later render left there.
  useEffect(() => {
    const nodes = sourceNodesRef.current;
    return () => {
      nodes.forEach(({ source }) => {
        try {
          source.stop();
        } catch {
          /* best-effort cleanup; nothing to report */
        }
      });
      audioContextRef.current?.close();
    };
  }, []);

  return { isPlaying, loadingStems, currentTime, duration, togglePlayback, handleSeek };
}
