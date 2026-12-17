// useSectionPlayback.ts — the two hooks behind a section's playback popup: the
// hover state with its grace period, and the player (the score's bars through
// abcjs's synth, or the recording at those bars by the score's own clock).
// Split out of SectionPlayback.tsx so that file exports components only
// (react-refresh/only-export-components).

import { useEffect, useMemo, useRef, useState } from 'react';
import abcjs from 'abcjs';
import {
  reportScorePlaybackError,
  scoreSynthOptions,
  withBundledScorePrograms,
} from '@/utils/abc/abcScorePlayback';
import { withChoirVocal } from '@/utils/abc/abcChoirVocal';
import { barTimes, spanSeconds } from '@/components/cover-studio/build/prepareView';

/** Opens a popup on a section and closes it 200 ms after the pointer leaves both, so it can cross between them. */
export function useHoverPopup<K>() {
  const [open, setOpen] = useState<{ key: K } | null>(null);
  const anchorRef = useRef<HTMLElement | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const keep = () => {
    if (timer.current) clearTimeout(timer.current);
    timer.current = null;
  };
  const close = () => {
    keep();
    timer.current = setTimeout(() => setOpen(null), 200);
  };
  useEffect(() => keep, []);
  const show = (key: K, el: HTMLElement) => {
    keep();
    anchorRef.current = el;
    setOpen({ key });
  };
  const hide = () => {
    keep();
    anchorRef.current = null;
    setOpen(null);
  };
  return { open, show, keep, close, hide, anchorRef };
}

type Synth = InstanceType<typeof abcjs.synth.CreateSynth>;

/** Plays bars `from`..`to` (1-based, Vocal numbering) of `abc` with the synth, or of the
 *  recording by the score's clock from one bar early. One at a time; `loop` repeats. */
export function useSectionPlayer(abc: string, recordingUrl: string) {
  const clock = useMemo(() => barTimes(abc), [abc]);
  const [playing, setPlaying] = useState<'score' | 'recording' | null>(null);
  const synth = useRef<{ abc: string; ready: Promise<Synth> } | null>(null);
  const audio = useRef<HTMLAudioElement | null>(null);
  const timer = useRef<ReturnType<typeof setInterval> | null>(null);
  const run = useRef(0);

  const stop = () => {
    run.current++;
    if (timer.current) clearInterval(timer.current);
    timer.current = null;
    audio.current?.pause();
    void synth.current?.ready.then(
      (s) => {
        try {
          s.stop();
        } catch {
          /* never started */
        }
      },
      () => {},
    );
    setPlaying(null);
  };
  useEffect(() => stop, [abc, recordingUrl]);

  const primed = () => {
    if (synth.current?.abc !== abc) {
      const tune = abcjs.renderAbc(document.createElement('div'), withChoirVocal(abc), {})[0];
      const s = new abcjs.synth.CreateSynth();
      const ready = s
        .init({
          visualObj: withBundledScorePrograms(tune),
          options: scoreSynthOptions,
        })
        .then(() => s.prime())
        .then(() => s);
      synth.current = { abc, ready };
    }
    return synth.current.ready;
  };

  const window_ = (from: number, to: number, lead: boolean) => {
    if (!clock || spanSeconds(clock, from, to) === null) return null;
    const start = clock.start[from - 1],
      early = lead ? (spanSeconds(clock, from, from) ?? 0) : 0;
    return { from: Math.max(0, start - early), to: clock.end[to - 1] };
  };

  const hearScore = async (from: number, to: number, loop: boolean) => {
    stop();
    const w = window_(from, to, false);
    if (!w || !abcjs.synth.supportsAudio()) return;
    const mine = run.current;
    let s: Synth;
    try {
      s = await primed();
    } catch (error) {
      if (run.current !== mine) return;
      synth.current = null;
      reportScorePlaybackError(error);
      return;
    }
    if (run.current !== mine) return;
    const begin = () => {
      s.start();
      s.seek(w.from, 'seconds');
    };
    begin();
    setPlaying('score');
    const started = performance.now();
    let at = started;
    timer.current = setInterval(() => {
      if ((performance.now() - at) / 1000 < w.to - w.from) return;
      if (loop) {
        at = performance.now();
        begin();
      } else stop();
    }, 50);
  };

  const hearRecording = (from: number, to: number, loop: boolean) => {
    stop();
    const w = window_(from, to, true);
    if (!w || !recordingUrl) return;
    if (!audio.current || audio.current.src !== new URL(recordingUrl, location.href).href)
      audio.current = new Audio(recordingUrl);
    const a = audio.current;
    a.currentTime = w.from;
    void a.play().catch(() => stop());
    setPlaying('recording');
    timer.current = setInterval(() => {
      if (!a.ended && a.currentTime < w.to) return;
      if (loop) {
        a.currentTime = w.from;
        void a.play().catch(() => stop());
      } else stop();
    }, 60);
  };

  return { playing, stop, hearScore, hearRecording, canHearRecording: !!recordingUrl && !!clock };
}
