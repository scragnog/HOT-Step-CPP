import assert from 'node:assert/strict';
import test from 'node:test';
import type { AlbumPreset, Generation, LyricsSet, Profile } from '@/services/lireekApi';
import {
  PRESET_BADGE,
  buildBulkDrafts,
  foldAudioAlbums,
  getPresetStatus,
  parseThreshold,
  presetIdsByStatus,
  presetStatsFor,
  selectableIds,
  tracksForAlbum,
} from './queueSelectionModel';

const gen = (over: Partial<Generation> & { id: number }): Generation => ({
  profile_id: 10,
  provider: 'p',
  model: 'm',
  lyrics: '',
  created_at: '2026-01-01T00:00:00Z',
  ...over,
});

const profile = (id: number, lyricsSetId: number): Profile => ({
  id,
  lyrics_set_id: lyricsSetId,
  provider: 'p',
  model: 'm',
  profile_data: {},
  created_at: '2026-01-01T00:00:00Z',
});

const lyricsSet = (id: number, artist: string, album: string): LyricsSet => ({
  id,
  artist_id: 1,
  artist_name: artist,
  album,
  songs: [],
  max_songs: 10,
  created_at: '2026-01-01T00:00:00Z',
});

test('foldAudioAlbums groups by the profile album and sorts newest first', () => {
  const rows = foldAudioAlbums({
    gens: [
      gen({ id: 1, created_at: '2026-01-01T00:00:00Z' }),
      gen({ id: 2, created_at: '2026-01-03T00:00:00Z' }),
      gen({ id: 3, profile_id: 11, artist_name: 'B', album: 'Second' }),
    ],
    profiles: [profile(10, 100), profile(11, 101)],
    lyricsSets: [lyricsSet(100, 'A', 'First'), lyricsSet(101, 'B', 'Second')],
    skip: 'none',
  });
  assert.equal(rows.length, 2);
  assert.deepEqual(
    rows.map((r) => r.album),
    ['First', 'Second'],
  );
  assert.deepEqual(
    rows[0].gens.map((g) => g.id),
    [2, 1],
  );
  assert.equal(rows[0].artistName, 'A');
});

test('foldAudioAlbums drops orphan generations with no profile album', () => {
  const rows = foldAudioAlbums({
    gens: [gen({ id: 1, profile_id: 999 })],
    profiles: [profile(10, 100)],
    lyricsSets: [lyricsSet(100, 'A', 'First')],
    skip: 'none',
  });
  assert.deepEqual(rows, []);
});

test('foldAudioAlbums reports skipped songs and whether a skipped one is newest', () => {
  const rows = foldAudioAlbums({
    gens: [
      gen({ id: 1, created_at: '2026-01-01T00:00:00Z' }),
      gen({ id: 2, created_at: '2026-01-05T00:00:00Z', audio_generated_count: 1 }),
    ],
    profiles: [profile(10, 100)],
    lyricsSets: [lyricsSet(100, 'A', 'First')],
    skip: 'generated',
  });
  assert.equal(rows[0].skipped, 1);
  assert.equal(rows[0].skippedNewer, true);
  assert.deepEqual(
    rows[0].gens.map((g) => g.id),
    [1],
  );
});

test('foldAudioAlbums skip=downloaded only hides kept songs', () => {
  const rows = foldAudioAlbums({
    gens: [gen({ id: 1, audio_generated_count: 3 }), gen({ id: 2, download_count: 1 })],
    profiles: [profile(10, 100)],
    lyricsSets: [lyricsSet(100, 'A', 'First')],
    skip: 'downloaded',
  });
  assert.deepEqual(
    rows[0].gens.map((g) => g.id),
    [1],
  );
  assert.equal(rows[0].skipped, 1);
});

test('tracksForAlbum honours all-tracks, count and order', () => {
  const row = {
    lyricsSetId: 1,
    artistId: 1,
    artistName: 'A',
    album: 'X',
    gens: [gen({ id: 3 }), gen({ id: 2 }), gen({ id: 1 })],
    skipped: 0,
    skippedNewer: false,
  };
  assert.deepEqual(
    tracksForAlbum(row, { allTracks: true, order: 'newest', count: 1 }).map((g) => g.id),
    [3, 2, 1],
  );
  assert.deepEqual(
    tracksForAlbum(row, { allTracks: false, order: 'newest', count: 2 }).map((g) => g.id),
    [3, 2],
  );
  assert.deepEqual(
    tracksForAlbum(row, { allTracks: false, order: 'oldest', count: 2 }).map((g) => g.id),
    [1, 2],
  );
});

test('preset status needs both an adapter and a reference track to be complete', () => {
  assert.equal(getPresetStatus(null), 'missing');
  assert.equal(
    getPresetStatus({ id: 1, lyrics_set_id: 1, created_at: '' } as AlbumPreset),
    'missing',
  );
  assert.equal(
    getPresetStatus({ id: 1, lyrics_set_id: 1, created_at: '', adapter_path: '/a' } as AlbumPreset),
    'partial',
  );
  assert.equal(
    getPresetStatus({
      id: 1,
      lyrics_set_id: 1,
      created_at: '',
      adapter_path: '/a',
      reference_track_path: '/r',
    } as AlbumPreset),
    'complete',
  );
  assert.ok(PRESET_BADGE.complete.label);
});

test('parseThreshold treats empty and junk as no filter', () => {
  assert.equal(parseThreshold(''), null);
  assert.equal(parseThreshold('   '), null);
  assert.equal(parseThreshold('abc'), null);
  assert.equal(parseThreshold('0'), 0);
  assert.equal(parseThreshold('3'), 3);
});

test('selectableIds ticks only what the mode can act on', () => {
  const lyricsSets = [lyricsSet(1, 'A', 'a'), lyricsSet(2, 'B', 'b'), lyricsSet(3, 'C', 'c')];
  const profiles = [profile(10, 1)];
  const audioVisible = [
    {
      lyricsSetId: 2,
      artistId: 2,
      artistName: 'B',
      album: 'b',
      gens: [gen({ id: 1 })],
      skipped: 0,
      skippedNewer: false,
    },
  ];
  const base = { audioVisible, genCounts: new Map<number, number>(), threshold: null };
  assert.deepEqual(selectableIds({ ...base, mode: 'profile', lyricsSets, profiles }), [2, 3]);
  assert.deepEqual(selectableIds({ ...base, mode: 'generate', lyricsSets, profiles }), [10]);
  assert.deepEqual(selectableIds({ ...base, mode: 'audio', lyricsSets, profiles }), [2]);
  assert.deepEqual(selectableIds({ ...base, mode: 'presets', lyricsSets, profiles }), [1, 2, 3]);
});

test('selectableIds in generate mode honours the generation threshold', () => {
  const lyricsSets = [lyricsSet(1, 'A', 'a')];
  const profiles = [profile(10, 1), profile(11, 1)];
  const ids = selectableIds({
    mode: 'generate',
    lyricsSets,
    profiles,
    audioVisible: [],
    genCounts: new Map([[10, 5]]),
    threshold: 5,
  });
  assert.deepEqual(ids, [11], 'a profile at the threshold is left out');
});

test('presetIdsByStatus picks the requested statuses only', () => {
  const presets = new Map<number, AlbumPreset>([
    [1, { id: 1, lyrics_set_id: 1, created_at: '', adapter_path: '/a', reference_track_path: '/r' }],
    [2, { id: 2, lyrics_set_id: 2, created_at: '', adapter_path: '/a' }],
  ]);
  const lyricsSets = [lyricsSet(1, 'A', 'a'), lyricsSet(2, 'B', 'b'), lyricsSet(3, 'C', 'c')];
  assert.deepEqual(presetIdsByStatus(lyricsSets, presets, ['missing']), [3]);
  assert.deepEqual(presetIdsByStatus(lyricsSets, presets, ['missing', 'partial']), [2, 3]);
});

test('buildBulkDrafts labels a profile run and keeps one row per album', () => {
  const drafts = buildBulkDrafts({
    mode: 'profile',
    selected: new Set([1, 2]),
    lyricsSets: [lyricsSet(1, 'A', 'a'), lyricsSet(2, 'B', 'b')],
    profiles: [],
    genCounts: new Map(),
    count: 4,
    fillMode: false,
    fillTarget: 10,
    noThink: false,
  });
  assert.deepEqual(drafts, [
    { type: 'profile', targetId: 1, label: 'Profile: A — a' },
    { type: 'profile', targetId: 2, label: 'Profile: B — b' },
  ]);
});

test('buildBulkDrafts counts generations, honours fill mode and drops full profiles', () => {
  const scope = {
    mode: 'generate' as const,
    selected: new Set([10, 11]),
    lyricsSets: [lyricsSet(100, 'A', 'a'), lyricsSet(101, 'B', 'b')],
    profiles: [profile(10, 100), profile(11, 101)],
    genCounts: new Map([[11, 10]]),
    count: 4,
    fillMode: false,
    fillTarget: 10,
    noThink: true,
  };
  const fixed = buildBulkDrafts(scope);
  assert.equal(fixed.length, 2);
  assert.equal(fixed[0].type === 'generate' && fixed[0].count, 4);
  assert.match(fixed[0].label, /no-think/);

  const toppedUp = buildBulkDrafts({ ...scope, fillMode: true });
  assert.deepEqual(
    toppedUp.map((d) => d.targetId),
    [10],
    'a profile already at the fill target submits nothing',
  );
  assert.equal(toppedUp[0].type === 'generate' && toppedUp[0].count, 10);
  assert.equal(toppedUp[0].type === 'generate' && toppedUp[0].noThink, true);
});

test('presetStatsFor counts every album exactly once', () => {
  const presets = new Map<number, AlbumPreset>([
    [
      1,
      { id: 1, lyrics_set_id: 1, created_at: '', adapter_path: '/a', reference_track_path: '/r' },
    ],
    [2, { id: 2, lyrics_set_id: 2, created_at: '', adapter_path: '/a' }],
  ]);
  const stats = presetStatsFor(
    [lyricsSet(1, 'A', 'a'), lyricsSet(2, 'B', 'b'), lyricsSet(3, 'C', 'c')],
    presets,
  );
  assert.deepEqual(stats, { complete: 1, partial: 1, missing: 1 });
});
