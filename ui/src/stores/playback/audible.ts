// audible.ts — who owns the speakers.
//
// Ledger 204.1. Two players: the engine (files) and mm3StreamStore (a render
// arriving window by window). Ownership is state rather than something
// inferred from whichever track happens to be selected — inferring it is what
// left a stream playing underneath a file track and routed the transport to a
// player that was not making any sound.
//
// The VST monitor and any player registered from outside (the Compare studio's
// Web Audio engine) are the other two; both lose to anything the user starts.

import { logDebug } from '@/utils/log';
import * as engine from '@/audio/engine';
import { mm3StreamSilence } from '../mm3StreamStore';
import { useVstChainStore } from '../vstChainStore';

type Audible =
  | { kind: 'none' }
  | { kind: 'file' }
  | { kind: 'stream'; jobId: string; take: number };

let _audible: Audible = { kind: 'none' };

// Players outside this store register a pause callback so starting global
// playback silences them: only one player is ever audible.
const _externalPausers = new Set<() => void>();

/** Register a pause callback for a player outside this store. Returns unregister. */
export function registerExternalPlayer(pause: () => void): () => void {
  _externalPausers.add(pause);
  return () => {
    _externalPausers.delete(pause);
  };
}

export function stopVstMonitorIfActive(): void {
  _externalPausers.forEach((fn) => {
    try {
      fn();
    } catch {
      /* ignore */
    }
  });
  try {
    const vst = useVstChainStore.getState();
    if (vst.monitoring) vst.stopMonitor();
  } catch {
    /* vst store not initialized yet */
  }
}

/** Hand the audio to exactly one player, silencing the others first. Every
 *  transition goes through here, so two things sounding at once is not a state
 *  this store can reach. */
export function setAudible(next: Audible): void {
  const from = _audible.kind === 'stream' ? `stream:${_audible.take}` : _audible.kind;
  const to = next.kind === 'stream' ? `stream:${next.take}` : next.kind;
  if (next.kind !== 'file') engine.pause();
  if (next.kind !== 'stream') mm3StreamSilence();
  // The VST monitor is its own player and loses to anything the user starts.
  if (next.kind !== 'none') stopVstMonitorIfActive();
  _audible = next;
  if (from !== to) logDebug('playbackStore', `audible: ${from} -> ${to}`);
}

export function isStreamDeck(): boolean {
  return _audible.kind === 'stream';
}

export function isFileDeck(): boolean {
  return _audible.kind === 'file';
}

export type { Audible };
