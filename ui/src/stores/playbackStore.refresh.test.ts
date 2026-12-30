import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import ts from 'typescript';
import type { PlaybackTrack } from './playbackStore';

const saved = { id: 'a', title: 'Queued', audioUrl: 'a.wav', masteredAudioUrl: 'old.wav' };
const fresh = { ...saved, title: 'Library', masteredAudioUrl: 'new.wav' };
const library = new Map([[saved.id, fresh]]);

// Load the actual stores and audio engine with a fresh browser session per test.
function session(trackList: PlaybackTrack[] = [saved]) {
  const storage = new Map([
    ['playback-tracklist', JSON.stringify({ trackList, trackIndex: 0, source: 'library' })],
    ['lireek-playQueue', JSON.stringify(trackList)],
  ]);
  const writes: string[] = [];
  const audio = Object.assign(new EventTarget(), {
    src: '', currentTime: 0, duration: 12, paused: true,
    async play() { this.paused = false; this.dispatchEvent(new Event('play')); },
    pause() { this.paused = true; this.dispatchEvent(new Event('pause')); },
  });
  const imports: Record<string, unknown> = {
    './peaksClient': { peaksCached: () => null, fetchPeaks: async () => null },
    './pitchShift': { pitchAttachElement() {}, pitchResume() {} },
    '@/utils/format/clamp': { clamp01: (n: number) => n },
    './mm3StreamStore': { mm3StreamSubscribe() {}, mm3StreamSilence() {} },
    '@/utils/appEvents': { emit() {} },
  };
  function load(path: string) {
    const src = readFileSync(new URL(path, import.meta.url), 'utf8');
    const exports = {};
    vm.runInNewContext(ts.transpileModule(src, {
      compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2023 },
    }).outputText, {
      exports, require: (id: string) => imports[id] ?? {}, window: new EventTarget(),
      Audio: function () { return audio; }, requestAnimationFrame: () => 1,
      localStorage: {
        getItem: (key: string) => storage.get(key) ?? null,
        setItem(key: string, value: string) { writes.push(key); storage.set(key, value); },
      },
    });
    return exports;
  }
  imports['@/utils/storage/storageJson'] = load('../utils/storage/storageJson.ts');
  const engine = load('../audio/engine.ts') as typeof import('../audio/engine');
  imports['@/audio/engine'] = engine;
  const player = load('./playbackStore.ts') as typeof import('./playbackStore');
  imports['./playbackStore'] = player;
  const playlist = load('./playlistStore.ts') as typeof import('./playlistStore');
  return { player, playlist, storage, writes, audio, engine };
}

test('refreshes the restored selection and queue once, ignoring missing rows and live takes', () => {
  const b = { id: 'b', title: 'Other', audioUrl: 'old-b.wav', masteredAudioUrl: 'gone.wav' };
  const { player, writes, storage, audio } = session([
    saved, b, { ...saved, id: 'outside' }, { ...saved, streamJobId: 'live' },
  ]);
  const before = player.getPlaybackState();
  const songs = new Map<string, PlaybackTrack>(library);
  songs.set('b', { ...b, audioUrl: 'b.wav', masteredAudioUrl: '', noAdapterAudioUrl: 'bare.wav' });
  player.refreshPlayback(songs);
  const after = player.getPlaybackState();
  assert.equal(after.currentTrack?.masteredAudioUrl, 'new.wav');
  assert.equal(after.currentTrack?.title, saved.title);
  assert.equal(after.trackList[2], before.trackList[2]);
  assert.equal(after.trackList[3], before.trackList[3]);
  const persisted = JSON.parse(storage.get('playback-tracklist')!);
  assert.equal(persisted.trackList[0].masteredAudioUrl, 'new.wav');
  assert.equal(persisted.trackList[1].noAdapterAudioUrl, 'bare.wav');
  assert.equal(audio.src, '');
  player.refreshPlayback(songs);
  assert.equal(player.getPlaybackState(), after);
  assert.deepEqual(writes, ['playback-tracklist']);
  player.togglePlay();
  assert.equal(audio.src, 'new.wav');
  player.next();
  assert.equal(audio.src, 'b.wav');
  player.previous();
  assert.equal(audio.src, 'new.wav');
});

test('unchanged URLs including omitted variants leave state and storage alone', () => {
  const { player, writes } = session([saved]);
  const before = player.getPlaybackState();
  player.refreshPlayback(new Map([['a', { ...saved, noAdapterAudioUrl: '' }]]));
  assert.equal(player.getPlaybackState(), before);
  assert.deepEqual(writes, []);
});

test('replaces a paused file at the playhead and waits for pause during playback', () => {
  const { player, audio, engine } = session();
  player.cue(saved);
  engine.seek(4);
  audio.dispatchEvent(new Event('canplay'));
  player.refreshPlayback(library);
  assert.equal(audio.src, 'new.wav');
  assert.equal(audio.paused, true);
  assert.equal(engine.getSnapshot().currentTime, 4);
  audio.currentTime = 0;
  audio.dispatchEvent(new Event('loadedmetadata'));
  assert.equal(audio.currentTime, 4);
  audio.dispatchEvent(new Event('canplay'));
  player.togglePlay();
  player.patchTrack('a', { masteredAudioUrl: '' });
  assert.equal(audio.src, 'new.wav');
  assert.equal(audio.paused, false);
  player.togglePlay();
  assert.equal(audio.src, 'a.wav');
  assert.equal(audio.paused, true);
  assert.equal(engine.getSnapshot().currentTime, 4);
});

test('a changed original is available when switching variants during playback', () => {
  const { player, audio } = session();
  player.togglePlay();
  player.refreshPlayback(new Map([['a', { ...fresh, audioUrl: 'other.wav' }]]));
  assert.equal(audio.src, 'old.wav');
  assert.equal(audio.paused, false);
  player.setPlaybackVariant('original');
  assert.equal(audio.src, 'other.wav');
  assert.equal(audio.paused, false);
});

test('a saved playlist picks up replacements without rewriting the import snapshot', () => {
  const { playlist, writes } = session();
  playlist.refreshPlaylist(library);
  const items = playlist.getPlaylist();
  assert.equal(items[0].masteredAudioUrl, 'new.wav');
  playlist.refreshPlaylist(library);
  assert.equal(playlist.getPlaylist(), items);
  assert.deepEqual(writes, []);
});
