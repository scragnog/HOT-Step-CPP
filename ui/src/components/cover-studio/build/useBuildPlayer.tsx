// useBuildPlayer.tsx — the build page's one audio element, and the play, pause
// and seek state its takes and the build's own render share.
//
// The element and its handlers read the audio ref, which a component may not do
// from anything it also passes while rendering. The hook therefore owns both:
// it returns the ready <audio> for the page to mount, plus plain functions for
// the page's buttons. The same split as useSectionPlayer for the source bar.

import { useEffect, useRef, useState, type ReactElement, type SyntheticEvent } from 'react';
import { clamp01 } from '@/utils/format/clamp';

/** What is playing: `key` is the take or 'build'; the playhead covers [from, to]
 *  of the song's clock and the file starts `offset` seconds into the song. */
interface BuildPlayback {
  key: string;
  from: number;
  to: number;
  offset: number;
}

export interface BuildPlayer {
  /** Mount it once, anywhere in the page. */
  element: ReactElement;
  playing: BuildPlayback | null;
  paused: boolean;
  /** Stops playback and drops whatever the element was holding. */
  stop: () => void;
  toggle: (key: string, url: string, from: number, to: number, offset?: number) => void;
  seek: (key: string, url: string, from: number, to: number, at: number, offset?: number) => void;
  /** Where the playhead is on the song's clock while `key` plays, else null. */
  playheadOf: (key: string) => number | null;
}

/** `sessionId` ends playback when the build changes; `stopSource` stops the
 *  source bar's player so only one thing is ever audible. */
export function useBuildPlayer(sessionId: string | undefined, stopSource: () => void): BuildPlayer {
  const audioRef = useRef<HTMLAudioElement>(null);
  const [playing, setPlaying] = useState<BuildPlayback | null>(null);
  const [progress, setProgress] = useState<number | null>(null);
  const [paused, setPaused] = useState(true);
  // Bumped by every stop and every new play, so a play() that resolves late
  // cannot resurrect a take that was stopped while it was starting.
  const generation = useRef(0);

  /** Drops what the element holds, so a pending play() cannot resume it. */
  const release = (audio: HTMLAudioElement | null) => {
    generation.current++;
    if (audio) {
      audio.pause();
      audio.removeAttribute('src');
      audio.load();
    }
  };

  const stop = () => {
    release(audioRef.current);
    setPlaying(null);
    setProgress(null);
  };

  /** Plays `url` from `at` seconds on the song's clock; the playhead covers [from, to]. */
  const start = (key: string, url: string, from: number, to: number, at = from, offset = 0) => {
    const audio = audioRef.current;
    if (!audio) return;
    stopSource();
    const mine = ++generation.current;
    audio.src = url;
    audio.currentTime = Math.max(0, at - offset);
    setPlaying({ key, from, to, offset });
    setProgress(clamp01((at - from) / Math.max(0.1, to - from)));
    audio.play().catch(() => {
      if (generation.current === mine) stop();
    });
  };

  /** Play, pause and resume for `key`; a different `key` starts it from the top. */
  const toggle = (key: string, url: string, from: number, to: number, offset = 0) => {
    const audio = audioRef.current;
    if (!audio) return;
    if (playing?.key !== key) return start(key, url, from, to, from, offset);
    if (!audio.paused) {
      generation.current++;
      audio.pause();
      return;
    }
    const mine = ++generation.current;
    audio.play().catch(() => {
      if (generation.current === mine) stop();
    });
  };

  /** Seeks within [from, to] of a take, keeping it paused if it is; starts it if idle. */
  const seek = (key: string, url: string, from: number, to: number, at: number, offset = 0) => {
    const audio = audioRef.current;
    if (!audio || playing?.key !== key || playing.from !== from || playing.to !== to)
      return start(key, url, from, to, at, offset);
    audio.currentTime = at - offset;
    setProgress(clamp01((at - from) / Math.max(0.1, to - from)));
  };

  // Playback ends with the build it belongs to: a session change or leaving the
  // page. React clears the ref before this cleanup runs on unmount, so hold the
  // element here rather than reading it again in the cleanup.
  useEffect(() => {
    const audio = audioRef.current;
    return () => {
      if (audio) {
        audio.pause();
        audio.removeAttribute('src');
        audio.load();
      }
      setPlaying(null);
      setProgress(null);
    };
  }, [sessionId]);

  const element = (
    <audio
      ref={audioRef}
      className="hidden"
      onEnded={() => {
        setPlaying(null);
        setProgress(null);
      }}
      onPlay={() => setPaused(false)}
      onPause={() => setPaused(true)}
      onTimeUpdate={(e: SyntheticEvent<HTMLAudioElement>) => {
        if (!playing) return;
        const t = e.currentTarget.currentTime + playing.offset;
        if (t >= playing.to) {
          stop();
          return;
        }
        setProgress(clamp01((t - playing.from) / Math.max(0.1, playing.to - playing.from)));
      }}
    />
  );

  const playheadOf = (key: string) =>
    playing?.key === key && progress !== null
      ? playing.from + progress * (playing.to - playing.from)
      : null;

  return { element, playing, paused, stop, toggle, seek, playheadOf };
}
