import { logError } from '@/utils/log';
// WaveformPlayer.tsx — wavesurfer.js wrapper for Bars mode waveform visualization
//
// Renders a full-width waveform using wavesurfer.js with:
//   - Bars mode (barWidth, barGap, barRadius)
//   - Hover plugin (purple line + timestamp label)
//   - Regions plugin (section markers from LRC, added externally)
//
// Exposes imperative API via ref for parent control.
//
// wavesurfer and its two plugins are imported in the mount effect rather than at
// module scope: together they are most of the player chunk, and a session that
// never opens the player should not download them.

import { useEffect, useRef, useImperativeHandle, forwardRef, useCallback } from 'react';
import type WaveSurfer from 'wavesurfer.js';
import { useAsyncEffect } from '@/hooks/useAsyncEffect';
import { waveformPalette } from './waveformPalette';

/** The parts of the Regions plugin this component uses. The plugin is imported
 *  lazily, so its class is not available as a type at module scope. */
interface RegionsHandle {
  clearRegions: () => void;
  getRegions: () => { id: string; remove: () => void }[];
  addRegion: (region: {
    id?: string;
    start: number;
    end?: number;
    content?: string;
    color?: string;
    drag?: boolean;
    resize?: boolean;
  }) => void;
}

export interface WaveformPlayerHandle {
  play: () => void;
  pause: () => void;
  playPause: () => void;
  seekTo: (fraction: number) => void;
  setVolume: (v: number) => void;
  setPlaybackRate: (r: number, preservePitch?: boolean) => void;
  loadUrl: (url: string) => void;
  getCurrentTime: () => number;
  getDuration: () => number;
  getMediaElement: () => HTMLMediaElement | null;
  /** Add section markers via the Regions plugin */
  clearRegions: () => void;
  addMarker: (time: number, label: string, color?: string) => void;
  /** Render trim regions: dimmed zones + IN/OUT markers */
  setTrimRegions: (inPoint: number | null, outPoint: number | null, duration: number) => void;
  /** Clear trim-specific regions */
  clearTrimRegions: () => void;
}

interface WaveformPlayerProps {
  /** Called on every timeupdate tick */
  onTimeUpdate?: (currentTime: number) => void;
  /** Called when duration is known */
  onDurationChange?: (duration: number) => void;
  /** Called when play state changes */
  onPlayChange?: (isPlaying: boolean) => void;
  /** Called when audio finishes */
  onFinish?: () => void;
  /** Called when audio is ready to play */
  onReady?: (duration: number) => void;
  /** Called when user clicks on the waveform (reports time in seconds) */
  onWaveformClick?: (timeSec: number) => void;
  /** Initial volume 0–1 */
  volume?: number;
  /** Initial playback rate */
  playbackRate?: number;
  /** Keep pitch constant while the rate changes. Default true, which is the
   *  browser's own default — pass false to let the rate detune the audio
   *  (the 44.1 kHz-vs-48 kHz replay test). */
  preservePitch?: boolean;
}

export const WaveformPlayer = forwardRef<WaveformPlayerHandle, WaveformPlayerProps>(
  (
    {
      onTimeUpdate,
      onDurationChange,
      onPlayChange,
      onFinish,
      onReady,
      onWaveformClick,
      volume = 0.8,
      playbackRate = 1.0,
      preservePitch = true,
    },
    ref,
  ) => {
    const containerRef = useRef<HTMLDivElement>(null);
    const wsRef = useRef<WaveSurfer | null>(null);
    const regionsRef = useRef<RegionsHandle | null>(null);
    const pendingUrlRef = useRef<string | null>(null);
    // Read once at mount; later changes reach wavesurfer through the sync
    // effect below, not by rebuilding it.
    const initialVolumeRef = useRef(volume);

    // Stable callback refs to avoid re-creating wavesurfer on callback changes
    const onTimeUpdateRef = useRef(onTimeUpdate);
    onTimeUpdateRef.current = onTimeUpdate;
    const onDurationChangeRef = useRef(onDurationChange);
    onDurationChangeRef.current = onDurationChange;
    const onPlayChangeRef = useRef(onPlayChange);
    onPlayChangeRef.current = onPlayChange;
    const onFinishRef = useRef(onFinish);
    onFinishRef.current = onFinish;
    const onReadyRef = useRef(onReady);
    onReadyRef.current = onReady;
    const onWaveformClickRef = useRef(onWaveformClick);
    onWaveformClickRef.current = onWaveformClick;

    // Initialize wavesurfer once
    useAsyncEffect(
      useCallback(async (signal) => {
        const [{ default: WaveSurferCtor }, { default: Hover }, { default: RegionsPlugin }] =
          await Promise.all([
            import('wavesurfer.js'),
            import('wavesurfer.js/dist/plugins/hover.esm.js'),
            import('wavesurfer.js/dist/plugins/regions.esm.js'),
          ]);
        if (signal.aborted || !containerRef.current) return;

        const regions = RegionsPlugin.create();
        regionsRef.current = regions;
        const palette = waveformPalette();

        const ws = WaveSurferCtor.create({
          container: containerRef.current,
          height: 56,
          barWidth: 2,
          barGap: 1,
          barRadius: 2,
          cursorWidth: 2,
          cursorColor: palette.primary,
          // Use a canvas gradient for the progress color
          waveColor: 'rgba(113, 113, 122, 0.4)',
          progressColor: palette.primary,
          backend: 'MediaElement',
          normalize: true,
          interact: true,
          hideScrollbar: true,
          autoScroll: false,
          plugins: [
            Hover.create({
              lineColor: palette.accent,
              lineWidth: 2,
              labelBackground: palette.labelBackground,
              labelColor: palette.labelColor,
              labelSize: '11px',
            }),
            regions,
          ],
        });

        // Apply gradient to the progress wave after creation
        // wavesurfer v7 supports CanvasGradient for progressColor
        const canvas = containerRef.current.querySelector('canvas');
        if (canvas) {
          const ctx = canvas.getContext('2d');
          if (ctx) {
            const gradient = ctx.createLinearGradient(0, 0, canvas.width, 0);
            gradient.addColorStop(0, palette.primary);
            gradient.addColorStop(1, palette.accent);
            ws.setOptions({ progressColor: gradient });
          }
        }

        ws.setVolume(initialVolumeRef.current);

        // Events
        ws.on('timeupdate', (t: number) => onTimeUpdateRef.current?.(t));
        ws.on('ready', (dur: number) => {
          onDurationChangeRef.current?.(dur);
          onReadyRef.current?.(dur);
          // Apply gradient now that canvas is sized
          const c = containerRef.current?.querySelector('canvas');
          if (c) {
            const ctx2 = c.getContext('2d');
            if (ctx2) {
              const g = ctx2.createLinearGradient(0, 0, c.width, 0);
                              g.addColorStop(0, palette.primary);
                g.addColorStop(1, palette.accent);
              ws?.setOptions({ progressColor: g });
            }
          }
        });
        ws.on('play', () => onPlayChangeRef.current?.(true));
        ws.on('pause', () => onPlayChangeRef.current?.(false));
        ws.on('finish', () => onFinishRef.current?.());
        ws.on('click', (relativeX: number) => {
          const dur = ws?.getDuration() ?? 0;
          if (dur > 0 && onWaveformClickRef.current) {
            onWaveformClickRef.current(relativeX * dur);
          }
        });

        wsRef.current = ws;

        // If a URL was requested before init completed, load it now
        if (pendingUrlRef.current) {
          void ws.load(pendingUrlRef.current);
          pendingUrlRef.current = null;
        }
      }, []),
    );
    // Destroy the instance on unmount; the hook's signal stops a pending import.
    useEffect(
      () => () => {
        wsRef.current?.destroy();
        wsRef.current = null;
        regionsRef.current = null;
      },
      [],
    );

    // Sync volume changes
    useEffect(() => {
      wsRef.current?.setVolume(volume);
    }, [volume]);

    // Sync playback rate changes
    useEffect(() => {
      wsRef.current?.setPlaybackRate(playbackRate, preservePitch);
    }, [playbackRate, preservePitch]);

    // Imperative API
    const loadUrl = useCallback((url: string) => {
      if (wsRef.current) {
        regionsRef.current?.clearRegions();
        // Loading over a track that is still playing aborts its pending play()
        // promise. That rejection is expected and means nothing — but unhandled
        // it fills the console with AbortError and buries real failures.
        Promise.resolve(wsRef.current.load(url)).catch((err: unknown) => {
          if ((err as Error)?.name !== 'AbortError') {
            logError('WaveformPlayer', 'load failed:', err);
          }
        });
      } else {
        pendingUrlRef.current = url;
      }
    }, []);

    useImperativeHandle(
      ref,
      () => ({
        play: () => wsRef.current?.play(),
        pause: () => wsRef.current?.pause(),
        playPause: () => wsRef.current?.playPause(),
        seekTo: (fraction: number) => wsRef.current?.seekTo(fraction),
        setVolume: (v: number) => wsRef.current?.setVolume(v),
        setPlaybackRate: (r: number, preservePitch?: boolean) =>
          wsRef.current?.setPlaybackRate(r, preservePitch),
        loadUrl,
        getCurrentTime: () => wsRef.current?.getCurrentTime() ?? 0,
        getDuration: () => wsRef.current?.getDuration() ?? 0,
        getMediaElement: () => wsRef.current?.getMediaElement() ?? null,
        clearRegions: () => regionsRef.current?.clearRegions(),
        addMarker: (time: number, label: string, color?: string) => {
          regionsRef.current?.addRegion({
            start: time,
            content: label,
            color: color ?? 'rgba(168, 85, 247, 0.4)',
            drag: false,
            resize: false,
          });
        },
        setTrimRegions: (inPoint: number | null, outPoint: number | null, duration: number) => {
          const regions = regionsRef.current;
          if (!regions) return;
          // Clear previous trim regions (identified by id prefix)
          regions.getRegions().forEach((r) => {
            if (r.id.startsWith('trim-')) r.remove();
          });
          // Dimmed zone before IN
          if (inPoint !== null && inPoint > 0.01) {
            regions.addRegion({
              id: 'trim-before',
              start: 0,
              end: inPoint,
              color: 'rgba(0, 0, 0, 0.55)',
              drag: false,
              resize: false,
            });
          }
          // Dimmed zone after OUT
          if (outPoint !== null && outPoint < duration - 0.01) {
            regions.addRegion({
              id: 'trim-after',
              start: outPoint,
              end: duration,
              color: 'rgba(0, 0, 0, 0.55)',
              drag: false,
              resize: false,
            });
          }
          // IN marker (green point region)
          if (inPoint !== null) {
            regions.addRegion({
              id: 'trim-in',
              start: inPoint,
              content: 'IN',
              color: 'rgba(34, 197, 94, 0.8)',
              drag: false,
              resize: false,
            });
          }
          // OUT marker (red point region)
          if (outPoint !== null) {
            regions.addRegion({
              id: 'trim-out',
              start: outPoint,
              content: 'OUT',
              color: 'rgba(239, 68, 68, 0.8)',
              drag: false,
              resize: false,
            });
          }
        },
        clearTrimRegions: () => {
          regionsRef.current?.getRegions().forEach((r) => {
            if (r.id.startsWith('trim-')) r.remove();
          });
        },
      }),
      [loadUrl],
    );

    return <div ref={containerRef} className="w-full cursor-pointer" style={{ height: 56 }} />;
  },
);

WaveformPlayer.displayName = 'WaveformPlayer';
