// pages.tsx — the two real pages (Library, Compare) and the Create and Cover
// column bodies, plus the placeholder a nav item with no mock uses.

import React, { useState } from 'react';
import {
  ListMusic,
  MoreHorizontal,
} from 'lucide-react';
import { Button } from '../Button';
import { EmptyState, Module, SectionPanel, SongItem } from '../Panels';
import { Select } from '../Select';
import { KitSlider } from '../Slider';
import { Tabs } from '../Tabs';
import { KitToggle } from '../Toggle';
import { COVERS, GENRES, ALL_NAV } from './data';
import { useMock, field } from './state';
import { SourcePicker, ArtistPicker } from './blocks';

// ---------- pages ----------

export const LibraryPage: React.FC = () => {
  const { songs, openMenu, play, playing, compare } = useMock();
  return (
    <SectionPanel
      title="Library"
      actions={<span className="text-xs text-ink-muted">{compare.length} in compare</span>}
      bodyClassName="overflow-y-auto p-3"
      className="h-full"
    >
      <div className="mx-auto max-w-4xl space-y-1">
        {songs.map((s, i) => (
          <div key={s.id} className="flex items-center gap-2">
            <SongItem
              className="flex-1"
              title={s.title}
              meta={s.meta}
              duration={s.duration}
              cover={COVERS[i % 5]}
              playing={playing?.id === s.id}
              onClick={() => play(playing?.id === s.id ? null : s)}
            />
            <Button
              iconOnly
              aria-label={`Song menu: ${s.title}`}
              variant="ghost"
              onClick={(e) => openMenu(s, e.currentTarget)}
            >
              <MoreHorizontal size={16} />
            </Button>
          </div>
        ))}
      </div>
    </SectionPanel>
  );
};

export const ComparePage: React.FC = () => {
  const { compare } = useMock();
  return (
    <SectionPanel title="Compare" className="h-full" bodyClassName="grid grid-cols-2 gap-4">
      {['A', 'B'].map((slot, i) => (
        <Module key={slot} label={`Track ${slot}`}>
          {compare[i] ? (
            <SongItem
              title={compare[i].title}
              meta={compare[i].meta}
              duration={compare[i].duration}
              cover={COVERS[i]}
              selected
            />
          ) : (
            <EmptyState title="Empty slot">Use “Add to compare” in a song menu.</EmptyState>
          )}
        </Module>
      ))}
    </SectionPanel>
  );
};

export const Placeholder: React.FC = () => {
  const { page } = useMock();
  return (
    <SectionPanel title={ALL_NAV.find((n) => n.id === page)?.label ?? page} className="h-full">
      <EmptyState icon={<ListMusic size={20} />} title="Not part of this mock">
        Create, Cover, Library and Compare are clickable; the rest of the nav only shows where each
        page lives.
      </EmptyState>
    </SectionPanel>
  );
};

export type CreateMode = 'quick' | 'custom';
export const ModeTabs: React.FC<{ mode: CreateMode; set: (m: CreateMode) => void }> = ({ mode, set }) => (
  <Tabs<CreateMode>
    aria-label="Create mode"
    value={mode}
    onChange={set}
    items={[
      { value: 'quick', label: 'Quick' },
      { value: 'custom', label: 'Custom' },
    ]}
  />
);

export const CreateSource: React.FC<{ mode: CreateMode }> = ({ mode }) => {
  const [style, setStyle] = useState('Dreamy indie folk, warm acoustic guitar, soft female vocals');
  const [lyrics, setLyrics] = useState(
    "[Verse 1]\nWalking through the morning light\nEvery shadow fading bright\n\n[Chorus]\nWe're alive, we're alive tonight",
  );
  const [instr, setInstr] = useState(false);
  const [picked, setPicked] = useState<string[]>(['Lo-fi', 'Ambient']);
  if (mode === 'quick')
    return (
      <Module label="Pick a few genres">
        <div className="flex flex-wrap gap-2">
          {GENRES.map((g) => (
            <Button
              key={g}
              size="sm"
              variant={picked.includes(g) ? 'primary' : 'secondary'}
              aria-pressed={picked.includes(g)}
              onClick={() =>
                setPicked((p) => (p.includes(g) ? p.filter((x) => x !== g) : [...p, g]))
              }
            >
              {g}
            </Button>
          ))}
        </div>
        <p className="mt-3 text-xs text-ink-muted">
          The app writes the style and lyrics for you. Switch to Custom to edit them.
        </p>
      </Module>
    );
  return (
    <div className="space-y-3">
      <Module label="Style description">
        <textarea
          aria-label="Style description"
          rows={3}
          value={style}
          onChange={(e) => setStyle(e.target.value)}
          className={field}
        />
      </Module>
      <Module label="Lyrics">
        <div className="mb-2">
          <KitToggle
            size="sm"
            checked={instr}
            onChange={setInstr}
            label="Instrumental (no vocals)"
          />
        </div>
        <textarea
          aria-label="Lyrics"
          rows={9}
          value={lyrics}
          disabled={instr}
          onChange={(e) => setLyrics(e.target.value)}
          className={`${field} disabled:opacity-40`}
        />
      </Module>
    </div>
  );
};

export const CreateShape: React.FC = () => {
  const [bpm, setBpm] = useState(96);
  const [d, setD] = useState(180);
  const [key, setKey] = useState('auto');
  return (
    <Module label="Music parameters">
      <div className="space-y-4">
        <KitSlider
          label="BPM"
          value={bpm}
          onChange={setBpm}
          min={40}
          max={220}
          step={1}
          defaultValue={96}
        />
        <KitSlider
          label="Duration"
          value={d}
          onChange={setD}
          min={30}
          max={300}
          step={5}
          suffix="s"
          defaultValue={180}
        />
        <Select
          aria-label="Key"
          value={key}
          onChange={setKey}
          options={[
            { value: 'auto', label: 'Key: Auto' },
            { value: 'c', label: 'C major' },
            { value: 'am', label: 'A minor' },
          ]}
        />
      </div>
    </Module>
  );
};

/** B's short "Basics", beside Generate. Seed and steps are NOT here: they live in Advanced. */
export const Basics: React.FC = () => {
  const [q, setQ] = useState('std');
  const [n, setN] = useState(2);
  return (
    <Module label="Basics">
      <div className="space-y-4">
        <Select
          aria-label="Quality"
          value={q}
          onChange={setQ}
          options={[
            { value: 'draft', label: 'Quality: Draft' },
            { value: 'std', label: 'Quality: Standard' },
            { value: 'best', label: 'Quality: Best' },
          ]}
        />
        <KitSlider
          label="Takes"
          value={n}
          onChange={setN}
          min={1}
          max={4}
          step={1}
          defaultValue={2}
        />
      </div>
    </Module>
  );
};

export const CoverSource: React.FC = () => {
  const { coverSong, sendToCover } = useMock();
  return (
    <Module label="Source">
      {coverSong && (
        <div className="mb-3 rounded-ctl border border-tint/40 p-1">
          <SongItem
            title={coverSong.title}
            meta="Loaded as the cover source"
            duration={coverSong.duration}
            cover={COVERS[0]}
            selected
          />
        </div>
      )}
      <SourcePicker value={coverSong} onPick={sendToCover} />
    </Module>
  );
};
export const CoverShape: React.FC = () => {
  const [strength, setStrength] = useState(60);
  const [lyr, setLyr] = useState(true);
  return (
    <Module label="Artist and strength">
      <div className="space-y-4">
        <ArtistPicker />
        <KitSlider
          label="Cover strength"
          value={strength}
          onChange={setStrength}
          min={0}
          max={100}
          step={1}
          defaultValue={60}
          suffix="%"
        />
        <KitToggle size="sm" checked={lyr} onChange={setLyr} label="Keep original lyrics" />
      </div>
    </Module>
  );
};
