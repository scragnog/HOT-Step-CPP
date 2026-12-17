// chrome.tsx — shell furniture: the top bar, the page body both layouts share,
// the player, the queue and the recent list.

import React from 'react';
import {
  Pause,
  Play,
  Search,
} from 'lucide-react';
import { Button } from '../Button';
import { SongItem } from '../Panels';
import { Select } from '../Select';
import { StatusLed } from '../StatusLed';
import { COVERS } from './data';
import { useMock, input } from './state';
import { LibraryPage, ComparePage, Placeholder } from './pages';

// ---------- player / queue / recent ----------

export const Player: React.FC = () => {
  const { playing, play, songs } = useMock();
  return (
    <div className="flex items-center gap-3">
      <Button
        iconOnly
        aria-label={playing ? 'Pause' : 'Play'}
        variant="secondary"
        onClick={() => play(playing ? null : songs[0])}
      >
        {playing ? <Pause size={16} /> : <Play size={16} />}
      </Button>
      <div className="min-w-0 flex-1">
        <div className="truncate text-sm">{playing ? playing.title : 'Nothing playing'}</div>
        <div className="kit-well mt-1 h-1.5 rounded-full">
          <div className="h-full rounded-full bg-tint" style={{ width: playing ? '38%' : '0%' }} />
        </div>
      </div>
      <span className="kit-mono text-xs text-ink-muted">
        {playing ? `1:05 / ${playing.duration}` : '0:00'}
      </span>
    </div>
  );
};
export const QueueList: React.FC = () => {
  const { generating } = useMock();
  return generating ? (
    <div className="space-y-1.5">
      <StatusLed state="generating" label="Generating: Take (step 4 of 8)" />
      <div className="kit-well h-1.5 rounded-full">
        <div className="h-full w-1/2 rounded-full bg-tint" />
      </div>
    </div>
  ) : (
    <p className="text-xs text-ink-muted">Queue is empty.</p>
  );
};
export const RecentList: React.FC = () => {
  const { songs, play, playing } = useMock();
  return (
    <div className="space-y-1">
      {songs.slice(0, 5).map((s, i) => (
        <SongItem
          key={s.id}
          title={s.title}
          meta={s.meta}
          duration={s.duration}
          cover={COVERS[i % 5]}
          playing={playing?.id === s.id}
          onClick={() => play(s)}
        />
      ))}
    </div>
  );
};

// ---------- shells ----------

export const TopBar: React.FC<{ search?: boolean }> = () => (
  <header className="kit-section-head !rounded-none">
    <span className="kit-heading text-sm font-semibold">HOT-Step</span>
    <StatusLed state="ok" label="Engine ready" />
    <div className="ml-auto flex items-center gap-3">
      <div className="relative w-72">
        <Search size={14} className="absolute left-3 top-1/2 -translate-y-1/2 text-ink-muted" />
        <input
          aria-label="Search"
          placeholder="Search songs, artists…"
          className={`${input} !pl-9`}
        />
      </div>
      <div className="w-44">
        <Select
          size="sm"
          aria-label="Profile"
          value="studio"
          onChange={() => undefined}
          options={[
            { value: 'studio', label: 'Profile: Studio' },
            { value: 'live', label: 'Profile: Live' },
          ]}
        />
      </div>
    </div>
  </header>
);

export const PageBody: React.FC<{ create: React.ReactNode; cover: React.ReactNode }> = ({
  create,
  cover,
}) => {
  const { page } = useMock();
  return page === 'create' ? (
    <>{create}</>
  ) : page === 'cover' ? (
    <>{cover}</>
  ) : page === 'library' ? (
    <LibraryPage />
  ) : page === 'compare' ? (
    <ComparePage />
  ) : (
    <Placeholder />
  );
};
