// useStreamingSongs.ts — the live MiniMax-Music3 render, as playable cards.
//
// Split out of `useAppRuntime` (item 103). A streaming render is a real,
// playable track before its file exists, so it is stood up as a synthetic Song
// and prepended to the generations grid. It carries no audioUrl: playbackStore
// sees `streamJobId` and drives mm3StreamStore instead of loading a URL. The
// moment the render is saved the real row arrives from the server and this one
// is dropped — matched on the job id, so the two can never both be on screen.

import { useEffect, useMemo, useRef } from 'react';
import { useLatest } from '@/hooks/useLatest';
import {
  mm3StreamEnsureTakes,
  useMm3StreamAudio,
} from '../../stores/mm3StreamStore';
import {
  play as pbPlay,
  songToTrack,
  usePlaybackSelector,
} from '../../stores/playbackStore';
import { useAudioGenQueueSelector } from '../../stores/audioGenQueueStore';
import type { Song } from '../../types';

export function useStreamingSongs() {
  const isPlaying = usePlaybackSelector((s) => s.isPlaying);
  // Read inside an effect that must NOT re-run when playback state changes —
  // the auto-play decision is made once, when the stream opens.
  const isPlayingRef = useLatest(isPlaying);

  const streamingItem = useAudioGenQueueSelector(
    (s) =>
      s.items.find((i) => i.status === 'generating' && i.jobId && i.mm3Streaming === true) ?? null,
  );
  const mm3StreamState = useMm3StreamAudio();
  // ONE CARD PER TAKE. An ensemble render produces several different songs at
  // once and they all stream simultaneously, so each gets its own card from the
  // moment the engine reports the take count — clicking one makes it the
  // audible take while the rest keep buffering. A single card would turn three
  // songs into a batch you only meet when it is over.
  // Read the fields the cards need before memoising, so the dependency list
  // matches what the body touches (optional chaining in a dep list is what the
  // compiler cannot line up with its own inference).
  const streamJobId = streamingItem?.jobId ?? null;
  const streamDuration = streamingItem?.mm3Duration;
  const streamTakeCount = streamingItem?.mm3TakeCount;
  const streamTitle = streamingItem?.generation?.title;
  const streamArtist = streamingItem?.artistName;
  const streamParams = streamingItem?.globalParams;
  const streamingSongs = useMemo<Song[]>(() => {
    if (!streamJobId) return [];
    const p = (streamParams || {}) as {
      title?: string;
      lyrics?: string;
      caption?: string;
      prompt?: string;
    };
    const takes = Math.max(1, streamTakeCount ?? 1);
    const base = streamTitle || p.title || 'Generating…';
    return Array.from(
      { length: takes },
      (_, t) =>
        ({
          id: `mm3-stream:${streamJobId}:${t}`,
          streamJobId,
          streamTake: t,
          title: takes > 1 ? `${base} (take ${t + 1})` : base,
          lyrics: p.lyrics || '',
          style: p.caption || p.prompt || '',
          caption: p.caption || p.prompt || '',
          audioUrl: '',
          duration: streamDuration || 0,
          tags: [],
          artistName: streamArtist || '',
          isGenerating: true,
        }) as Song,
    );
  }, [streamJobId, streamDuration, streamTakeCount, streamTitle, streamArtist, streamParams]);
  const streamingSong = streamingSongs[0] ?? null;

  // Open the stream as soon as the engine confirms one. Here rather than in the
  // queue sidebar because the shell is always mounted and the sidebar is not — a
  // render started from Create and then watched from the Library page must
  // still play. mm3StreamEnsure is idempotent and remembers jobs it has already
  // opened, so it will not reopen one the user deliberately stopped.
  //
  // It only auto-plays when the bar is IDLE. Starting a stream over a track the
  // user is listening to would put two songs through the speakers at once; the
  // card is there to be clicked instead.
  // Every take, not just the first: the engine DROPS a stream nobody is
  // draining once it buffers past a threshold, so an unopened take loses its
  // live audio (its saved file is unaffected). Only take 0 may auto-play.
  useEffect(() => {
    mm3StreamEnsureTakes(
      streamingItem?.jobId ?? null,
      streamingItem?.mm3TakeCount ?? 1,
      streamingItem?.mm3Duration ?? 0,
      !isPlayingRef.current,
    );
  }, [streamingItem?.jobId, streamingItem?.mm3Duration, streamingItem?.mm3TakeCount, isPlayingRef]);

  // ...and hand the PLAY BAR to it the moment there is audio.
  //
  // Without this the stream plays while the bar still points at whatever was
  // there before: the grid card does not highlight, the waveform never appears
  // (it renders off currentTrack), and the transport controls the wrong track.
  // Audio starting and the bar knowing about it have to be the same event.
  const tookOverRef = useRef<string | null>(null);
  useEffect(() => {
    const jobId = mm3StreamState.jobId;
    if (!jobId || mm3StreamState.chunks === 0 || !streamingSong) return;
    if (tookOverRef.current === jobId) return;
    if (!mm3StreamState.playing) return; // it did not auto-play; leave the bar alone
    tookOverRef.current = jobId;
    pbPlay(songToTrack(streamingSong));
  }, [mm3StreamState.jobId, mm3StreamState.chunks, mm3StreamState.playing, streamingSong]);

  return { streamingSongs, streamingSong };
}
