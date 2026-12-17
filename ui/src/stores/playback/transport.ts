// transport.ts — play/pause and seek, routed to the audible deck.
//
// Part of the playback store split. The stream deck and the engine have different
// transports; this is the one place that picks between them.

import * as engine from '@/audio/engine';
import { mm3StreamSeek, mm3StreamToggle } from '../mm3StreamStore';
import { stopVstMonitorIfActive } from './audible';
import type { PlaybackState, PlaybackTrack } from './types';

export interface TransportHost {
  state(): PlaybackState;
  load(track: PlaybackTrack): void;
  isStreamDeck(): boolean;
}

export interface Transport {
  togglePlay(): void;
  seek(time: number): void;
}

export function createTransport(host: TransportHost): Transport {
  function togglePlay(): void {
    const track = host.state().currentTrack;
    if (!track) return;
    // Resuming stops the VST monitor so the two don't play at once. Pausing must
    // NOT — the monitor-start flow pauses us first.
    if (!host.state().isPlaying) stopVstMonitorIfActive();
    if (host.isStreamDeck()) {
      mm3StreamToggle();
      return;
    }
    // A track restored from localStorage on page load is selected but has never
    // been handed to the engine. Pressing play on it means "play this", not
    // "toggle the nothing that is loaded".
    if (engine.getSnapshot().trackId !== track.id) {
      host.load(track);
      return;
    }
    engine.toggle();
  }

  /** Seek to a time in seconds */
  function seek(time: number): void {
    if (host.isStreamDeck()) {
      mm3StreamSeek(time);
      return;
    }
    engine.seek(time);
  }

  return { togglePlay, seek };
}
