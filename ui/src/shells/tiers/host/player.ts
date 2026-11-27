// The player: an <audio> on the song the page is playing. The page keeps its own clock (store/generate.ts togglePlay)
// and the audio follows it: play, pause, stop and a seek in the page move the audio; the song's end is the page's.

import { useGen } from '../app/store/generate.ts';
import { audioUrlOf } from './services/generate.ts';

/** Starts following the page's player; returns the way to stop. */
export function mountPlayer(): () => void {
  const a = new Audio();
  a.preload = 'auto';
  let was: string | null = null;
  const off = useGen.subscribe(s => {
    if (s.playing !== was) {
      was = s.playing;
      a.pause();
      const url = s.playing ? audioUrlOf(s.playing) : undefined;
      if (url) { a.src = url; a.currentTime = s.pos; void a.play().catch(() => { /* blocked or missing: the page's clock runs on */ }); }
      return;
    }
    if (!s.playing || !a.src) return;
    if (s.paused) a.pause(); else if (a.paused && !a.ended) void a.play().catch(() => { /* as above */ });
    /* a seek in the page: its clock is a second a tick, so a bigger gap is a jump */
    if (Math.abs(a.currentTime - s.pos) > 2) a.currentTime = s.pos;
  });
  return () => { off(); a.pause(); a.removeAttribute('src'); };
}
