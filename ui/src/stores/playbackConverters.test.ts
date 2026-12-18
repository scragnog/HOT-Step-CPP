import assert from 'node:assert/strict';
import test from 'node:test';

import type { Song } from '../types';
import {
  audioQueueItemToTrack,
  coerceDuration,
  playlistItemToTrack,
  recentSongToTrack,
  songToTrack,
  unifiedRecentSongToTrack,
} from './playbackConverters';
import type { PlaylistItem } from './playlistStore';

// These converters are field-by-field copies, so the failure mode they have
// actually shipped is a dropped field: `streamTake` was missing once and every
// card of an ensemble drove the same song while the highlight moved between
// them. Each test below therefore names the field it locks.

function song(overrides: Partial<Song> = {}): Song {
  return {
    id: 'song-1',
    title: 'A title',
    lyrics: 'la',
    style: 'drift',
    caption: 'a caption',
    audioUrl: '/a.mp3',
    duration: 180,
    tags: [],
    ...overrides,
  };
}

test('coerceDuration reads numbers, clock strings and numeric strings', () => {
  assert.equal(coerceDuration(185), 185);
  assert.equal(coerceDuration('185'), 185);
  assert.equal(coerceDuration('3:05'), 185);
  assert.equal(coerceDuration('0:07'), 7);
  // A missing minute is still a parse, not a failure: "0:07.5" keeps the half.
  assert.equal(coerceDuration('1:02.5'), 62.5);
});

test('coerceDuration returns undefined for absent or unparsable values', () => {
  assert.equal(coerceDuration(undefined), undefined);
  assert.equal(coerceDuration(null), undefined);
  assert.equal(coerceDuration(''), undefined);
  assert.equal(coerceDuration('not a length'), undefined);
});

test('songToTrack prefers the camelCase field and falls back to the DB spelling', () => {
  const camel = songToTrack(song({ masteredAudioUrl: '/m.mp3', noAdapterAudioUrl: '/n.mp3' }));
  assert.equal(camel.masteredAudioUrl, '/m.mp3');
  assert.equal(camel.noAdapterAudioUrl, '/n.mp3');

  const snake = songToTrack(song({ mastered_audio_url: '/m2.mp3', noadapter_audio_url: '/n2.mp3' }));
  assert.equal(snake.masteredAudioUrl, '/m2.mp3');
  assert.equal(snake.noAdapterAudioUrl, '/n2.mp3');
});

test('songToTrack fills empty display fields instead of leaving them undefined', () => {
  const track = songToTrack(song({ title: '', audioUrl: '', artistName: undefined }));
  assert.equal(track.title, 'Untitled');
  assert.equal(track.audioUrl, '');
  assert.equal(track.artistName, '');
  assert.equal(track.coverUrl, '');
  assert.equal(track.style, 'drift');
});

test('songToTrack carries the live-stream identity through', () => {
  // The ensemble-take regression: both fields must survive the copy.
  const track = songToTrack(song({ streamJobId: 'job-9', streamTake: 2 }));
  assert.equal(track.streamJobId, 'job-9');
  assert.equal(track.streamTake, 2);
});

test('songToTrack coerces a clock-string duration', () => {
  assert.equal(songToTrack(song({ duration: '2:30' })).duration, 150);
});

test('playlistItemToTrack keeps the stored generation params untouched', () => {
  const params = { bpm: 128 } as PlaylistItem['generationParams'];
  const item = {
    id: 'pl-1',
    title: '',
    audioUrl: '/pl.mp3',
    generationParams: params,
    duration: '1:00',
  } as PlaylistItem;
  const track = playlistItemToTrack(item);
  assert.equal(track.id, 'pl-1');
  assert.equal(track.title, 'Untitled');
  assert.equal(track.duration, 60);
  // Not rebuilt: the playlist already stores the canonical shape.
  assert.equal(track.generationParams, params);
});

test('recentSongToTrack falls back to a synthetic id and walks the cover chain', () => {
  assert.equal(recentSongToTrack({ ag_id: 42 }).id, 'recent-42');
  assert.equal(recentSongToTrack({ hotstep_job_id: 'job-1', ag_id: 42 }).id, 'job-1');

  assert.equal(recentSongToTrack({ cover_url: '/c', album_image: '/al' }).coverUrl, '/c');
  assert.equal(recentSongToTrack({ album_image: '/al', artist_image: '/ar' }).coverUrl, '/al');
  assert.equal(recentSongToTrack({ artist_image: '/ar' }).coverUrl, '/ar');
  assert.equal(recentSongToTrack({}).coverUrl, '');
});

test('unifiedRecentSongToTrack takes the server id as-is', () => {
  const track = unifiedRecentSongToTrack({
    id: 'u-1',
    title: '',
    audio_url: '/u.mp3',
    artist_image: '/ar',
    style: 'jungle',
  });
  assert.equal(track.id, 'u-1');
  assert.equal(track.title, 'Untitled');
  assert.equal(track.audioUrl, '/u.mp3');
  assert.equal(track.coverUrl, '/ar');
  assert.equal(track.style, 'jungle');
});

test('audioQueueItemToTrack plays the song, not the queue row', () => {
  const shared = audioQueueItemToTrack({
    id: 'row-1',
    songId: 'song-1',
    audioUrl: '/q.mp3',
    artistImageUrl: '/ar',
    audioDuration: 90,
    generation: { title: '', caption: 'cap' },
  });
  assert.equal(shared.id, 'song-1');
  assert.equal(shared.title, 'Untitled');
  assert.equal(shared.caption, 'cap');
  assert.equal(shared.coverUrl, '/ar');
  assert.equal(shared.duration, 90);

  // A queue row without a song id keeps its own identity.
  assert.equal(audioQueueItemToTrack({ id: 'row-2', generation: {} }).id, 'row-2');
});
