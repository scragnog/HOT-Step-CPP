import assert from 'node:assert/strict';
import test from 'node:test';
import { artistPresetsOf, coverCaptionAdapter, restoreRenderMode, yue2CoverArtists } from './coverArtists';

const artist = (id: number, name: string) => ({
  id,
  name,
  created_at: '2026-01-01T00:00:00Z',
});

const set = (id: number, artistId: number, album: string | null) => ({
  id,
  artist_id: artistId,
  artist_name: `Artist ${artistId}`,
  album,
  songs: [],
  max_songs: 12,
  created_at: '2026-01-01T00:00:00Z',
});

const preset = (id: number, setId: number, halves: { ar?: string; nar?: string } = {}) => ({
  id,
  lyrics_set_id: setId,
  yue2_ar_adapter_path: halves.ar,
  yue2_nar_adapter_path: halves.nar,
  created_at: '2026-01-01T00:00:00Z',
});

const bothHalves = { ar: '/a-ar.safetensors', nar: '/a-nar.safetensors' };

test('an artist album row carries its preset and falls back to its id for a name', () => {
  const sets = [set(1, 7, 'Blue Hour'), set(2, 7, null), set(3, 8, 'Other')];
  const presets = [preset(11, 1, bothHalves), preset(12, 8, bothHalves)];

  assert.deepEqual(artistPresetsOf(sets, presets, 7), [
    { lsId: 1, album: 'Blue Hour', preset: presets[0] },
    { lsId: 2, album: '2', preset: null },
  ]);
  assert.deepEqual(artistPresetsOf(sets, presets, null), []);
});

test('only an artist with a two-half preset is offered for a cover', () => {
  const artists = [artist(7, 'Seven'), artist(8, 'Eight'), artist(9, 'Nine')];
  const sets = [set(1, 7, 'A'), set(2, 8, 'B'), set(3, 9, 'C')];
  const presets = [
    preset(11, 1, bothHalves),
    preset(12, 2, { ar: '/b-ar.safetensors' }),
    preset(13, 3, { nar: '/c-nar.safetensors' }),
  ];

  assert.deepEqual(
    yue2CoverArtists(artists, sets, presets).map((a) => a.id),
    [7],
  );
  assert.deepEqual(yue2CoverArtists(artists, sets, []), []);
});

test('a saved render mode maps the old pair name onto custom', () => {
  assert.equal(restoreRenderMode('pair'), 'custom');
  assert.equal(restoreRenderMode('custom'), 'custom');
  assert.equal(restoreRenderMode('artist'), 'artist');
  assert.equal(restoreRenderMode('base'), 'base');
  assert.equal(restoreRenderMode('something older'), 'base');
});

test('the caption adapter follows the render mode', () => {
  const albums = [{ lsId: 4, album: 'A', preset: preset(11, 4, bothHalves) }];
  const base = { yue2Mode: true, lyricsSetId: 4, ar: '/picked-ar', nar: '/picked-nar' };

  assert.equal(coverCaptionAdapter({ ...base, renderMode: 'base', albums }), '');
  assert.equal(coverCaptionAdapter({ ...base, renderMode: 'artist', albums }), '/a-ar.safetensors');
  assert.equal(coverCaptionAdapter({ ...base, renderMode: 'custom', albums }), '/picked-ar');
  assert.equal(coverCaptionAdapter({ ...base, renderMode: 'custom', albums: [] }), '/picked-ar');
  assert.equal(coverCaptionAdapter({ ...base, yue2Mode: false, renderMode: 'custom', albums }), '');
});

test('artist mode falls back to the other half, and to nothing without an album', () => {
  const arOnly = [{ lsId: 4, album: 'A', preset: preset(11, 4, { ar: '/a-ar.safetensors' }) }];
  const common = { yue2Mode: true, renderMode: 'artist' as const, lyricsSetId: 4, ar: '', nar: '' };

  assert.equal(coverCaptionAdapter({ ...common, albums: arOnly }), '/a-ar.safetensors');
  assert.equal(coverCaptionAdapter({ ...common, albums: [] }), '');
  assert.equal(coverCaptionAdapter({ ...common, lyricsSetId: 99, albums: arOnly }), '/a-ar.safetensors');
});
