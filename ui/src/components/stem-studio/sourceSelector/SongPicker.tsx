// SongPicker.tsx — pick a library song as the extraction source: source filter,
// title/artist search, and the Raw / Mastered choice when both exist.
//
// Owns its query, filter and search, so a caller only says which source is
// current and what to do with a pick. Any studio that needs "pick a song" can
// mount it; nothing here knows about stems beyond the copy.
import React, { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Search } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { studioRecentSongsOptions } from '@/queries/studios/resources';
import { useAuth } from '@/context/AuthContext';
import { styles } from './styles';

export interface SourceMeta {
  style?: string;
  lyrics?: string;
}

interface SongPickerProps {
  /** The URL currently in use, so the matching row and version read as selected. */
  sourceAudioUrl: string;
  onPick: (url: string, fileName: string, meta?: SourceMeta) => void;
  /** Called after a pick, so the shell can collapse the picker. */
  onClose: () => void;
}

const SOURCE_FILTERS = [
  { value: 'all', label: 'All' },
  { value: 'create', label: 'Create' },
  { value: 'lyric-studio', label: 'Lyric Studio' },
  { value: 'cover-studio', label: 'Cover Studio' },
];

export const SongPicker: React.FC<SongPickerProps> = ({ sourceAudioUrl, onPick, onClose }) => {
  const { token, sessionEpoch } = useAuth();
  void sessionEpoch;
  const { t } = useTranslation();
  const [filter, setFilter] = useState('all');
  const [search, setSearch] = useState('');

  const songsQuery = useQuery({
    ...studioRecentSongsOptions(filter === 'all' ? 'all' : filter),
    enabled: !!token,
  });
  const songs = songsQuery.data?.songs ?? [];

  const needle = search.toLowerCase();
  const filteredSongs = songs.filter(
    (s) =>
      !search ||
      s.title.toLowerCase().includes(needle) ||
      (s.artist_name || '').toLowerCase().includes(needle),
  );

  const pick = (url: string, fileName: string, song: (typeof songs)[number]) => {
    onPick(url, fileName, { style: song.caption || '', lyrics: song.lyrics || '' });
    onClose();
  };

  return (
    <div style={styles.picker}>
      {songsQuery.error && (
        <div role="alert" className="text-sm text-red-500">
          {songsQuery.error.message}
        </div>
      )}

      <div style={styles.filterRow}>
        {SOURCE_FILTERS.map((f) => (
          <button
            key={f.value}
            onClick={() => setFilter(f.value)}
            style={{
              ...styles.filterBtn,
              background: filter === f.value ? '#a78bfa' : 'rgba(255,255,255,0.06)',
              color: filter === f.value ? '#000' : '#aaa',
            }}
          >
            {f.label}
          </button>
        ))}
      </div>

      <div style={styles.searchRow}>
        <Search size={13} style={{ color: '#666' }} />
        <input
          type="text"
          placeholder="Search..."
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          style={styles.searchInput}
        />
      </div>

      <div style={styles.songList}>
        {filteredSongs.length === 0 && <div style={styles.emptyMsg}>{t('stem.noTracksFound')}</div>}
        {filteredSongs.map((song) => {
          const hasMastered = !!song.mastered_audio_url;
          const isRaw = sourceAudioUrl === song.audio_url;
          const isMastered = sourceAudioUrl === song.mastered_audio_url;
          return (
            <div
              key={song.id}
              style={{
                ...styles.songItem,
                background: isRaw || isMastered ? 'rgba(167,139,250,0.15)' : 'transparent',
              }}
            >
              <button
                onClick={() => pick(song.audio_url, song.title, song)}
                style={styles.songSelectBtn}
              >
                <span style={styles.songTitle}>{song.title}</span>
                {song.artist_name && <span style={styles.songArtist}>{song.artist_name}</span>}
                <span style={styles.songSource}>{song.source}</span>
              </button>
              {hasMastered && (
                <div style={styles.versionToggle}>
                  <ParamLabel
                    label={t('stem.source.raw', 'Raw')}
                    info={t(
                      'stem.source.rawInfo',
                      'Uses the unmastered render as the source for stem separation.',
                    )}
                    rootClassName="inline-flex"
                  >
                    <button
                      onClick={() => pick(song.audio_url, song.title, song)}
                      style={{
                        ...styles.versionBtn,
                        background: isRaw ? '#a78bfa' : 'transparent',
                        color: isRaw ? '#000' : '#888',
                      }}
                      aria-pressed={isRaw}
                    >
                      Raw
                    </button>
                  </ParamLabel>
                  <ParamLabel
                    label={t('stem.source.mastered', 'Mastered')}
                    info={t(
                      'stem.source.masteredInfo',
                      'Uses the mastered render as the source for stem separation.',
                    )}
                    rootClassName="inline-flex"
                  >
                    <button
                      onClick={() =>
                        pick(song.mastered_audio_url!, `${song.title} (Mastered)`, song)
                      }
                      style={{
                        ...styles.versionBtn,
                        background: isMastered ? '#a78bfa' : 'transparent',
                        color: isMastered ? '#000' : '#888',
                      }}
                      aria-pressed={isMastered}
                    >
                      Mastered
                    </button>
                  </ParamLabel>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
};

