// mediaSession.ts — lock screen, headset keys, OS media overlay.
//
// Part of the playback store split. Mirrors the current track into navigator.mediaSession
// and routes the OS transport buttons back into the store. Everything it needs
// arrives through the host, so this module has no runtime imports and can be
// exercised on its own.

import type { PlaybackState } from './types';

export interface MediaSessionHost {
  state(): PlaybackState;
  subscribe(listener: () => void): () => void;
  togglePlay(): void;
  previous(): void;
  next(): void;
  seek(time: number): void;
  /** Locale lookup, so the fallback title/artist follow the UI language. */
  t(key: string): string;
}

let _host: MediaSessionHost | null = null;

let _msTrackId: string | null = null;
let _msPlaying: boolean | null = null;
let _msLastPos = -10;

function mediaSessionSync(): void {
  if (!_host) return;
  const ms = navigator.mediaSession;
  const s = _host.state();
  const track = s.currentTrack;
  if (!track) {
    if (_msTrackId !== null) {
      ms.metadata = null;
      ms.playbackState = 'none';
      try {
        ms.setPositionState();
      } catch {
        /* unsupported position state */
      }
      _msTrackId = null;
    }
    _msPlaying = null;
    _msLastPos = -10;
    return;
  }
  if (track.id !== _msTrackId) {
    _msTrackId = track.id;
    _msLastPos = -10;
    const backend = track.generationParams?.backend as string | undefined;
    ms.metadata = new MediaMetadata({
      title: track.title || _host.t('player.mediaSession.defaultTitle'),
      artist: track.artistName || backend || _host.t('player.mediaSession.unknownArtist'),
      // `MediaMetadataInit.album` does not accept an explicit `undefined`, and
      // the browser treats absent and undefined the same: omit the key.
      ...(backend && track.artistName ? { album: backend } : {}),
      artwork: track.coverUrl
        ? [{ src: new URL(track.coverUrl, window.location.href).href, sizes: '512x512' }]
        : [],
    });
  }
  if (s.isPlaying !== _msPlaying) {
    _msPlaying = s.isPlaying;
    ms.playbackState = s.isPlaying ? 'playing' : 'paused';
    _msLastPos = -10;
  }
  // Position updates are throttled; the OS extrapolates between them.
  if (Math.abs(s.currentTime - _msLastPos) >= 1 && s.duration > 0 && Number.isFinite(s.duration)) {
    _msLastPos = s.currentTime;
    try {
      ms.setPositionState({
        duration: s.duration,
        position: Math.min(Math.max(0, s.currentTime), s.duration),
        playbackRate: s.playbackRate > 0 ? s.playbackRate : 1,
      });
    } catch {
      /* invalid state during track switch */
    }
  }
}

export function installMediaSession(host: MediaSessionHost): void {
  if (typeof navigator === 'undefined' || !('mediaSession' in navigator)) return;
  _host = host;
  const ms = navigator.mediaSession;
  const set = (action: MediaSessionAction, handler: MediaSessionActionHandler) => {
    try {
      ms.setActionHandler(action, handler);
    } catch {
      /* unsupported action */
    }
  };
  set('play', () => {
    if (!host.state().isPlaying) host.togglePlay();
  });
  set('pause', () => {
    if (host.state().isPlaying) host.togglePlay();
  });
  set('previoustrack', () => host.previous());
  set('nexttrack', () => host.next());
  set('seekto', (d) => {
    if (d.seekTime != null) host.seek(d.seekTime);
  });
  set('seekbackward', (d) => host.seek(Math.max(0, host.state().currentTime - (d.seekOffset ?? 10))));
  set('seekforward', (d) =>
    host.seek(
      Math.min(host.state().duration || Infinity, host.state().currentTime + (d.seekOffset ?? 10)),
    ),
  );
  host.subscribe(mediaSessionSync);
  mediaSessionSync();
}
