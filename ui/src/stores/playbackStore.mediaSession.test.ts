import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import ts from 'typescript';

test('clearing a paused track resets Media Session caches before another paused selection', () => {
  const source = readFileSync(new URL('./playback/mediaSession.ts', import.meta.url), 'utf8');
  const js = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.CommonJS },
  }).outputText;
  let sync: () => void;
  const positions: unknown[] = [];
  const ms: {
    metadata: { title?: string } | null;
    playbackState: string;
    setActionHandler(): void;
    setPositionState(position: unknown): void;
  } = {
    metadata: null,
    playbackState: 'none',
    setActionHandler() {},
    setPositionState(position: unknown) {
      positions.push(position);
    },
  };
  const state: {
    currentTrack: { id: string; title: string } | null;
    isPlaying: boolean;
    currentTime: number;
    duration: number;
    playbackRate: number;
  } = {
    currentTrack: { id: 'a', title: 'First' },
    isPlaying: false,
    currentTime: 0,
    duration: 30,
    playbackRate: 1,
  };
  const sandbox: {
    exports: { installMediaSession(host: unknown): void };
    navigator: { mediaSession: typeof ms };
    MediaMetadata: new (data: Record<string, unknown>) => unknown;
  } = {
    exports: {} as never,
    navigator: { mediaSession: ms },
    MediaMetadata: class {
      constructor(data: Record<string, unknown>) {
        Object.assign(this, data);
      }
    },
  };
  vm.runInNewContext(js, sandbox);
  sandbox.exports.installMediaSession({
    state: () => state,
    subscribe: (fn: () => void) => {
      sync = fn;
      return () => {};
    },
    togglePlay() {},
    previous() {},
    next() {},
    seek() {},
    t: (key: string) => key,
  });
  assert.equal(ms.playbackState, 'paused');
  assert.equal(positions.length, 1);
  state.currentTrack = null;
  sync!();
  assert.equal(ms.playbackState, 'none');
  assert.equal(ms.metadata, null);
  assert.equal(positions.length, 2, 'clearing a track resets the native position state');
  assert.equal(positions[1], undefined);
  state.currentTrack = { id: 'b', title: 'Second' };
  sync!();
  assert.equal(ms.playbackState, 'paused');
  assert.equal(ms.metadata?.title, 'Second');
  assert.equal(positions.length, 3);
  state.currentTrack = null;
  sync!();
  state.currentTrack = { id: 'b', title: 'Second' };
  sync!();
  assert.equal(ms.playbackState, 'paused');
  assert.equal(
    positions.length,
    5,
    'reselecting the same paused track also republishes its position',
  );
});
