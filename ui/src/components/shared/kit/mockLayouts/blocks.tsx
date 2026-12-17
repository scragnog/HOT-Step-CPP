// blocks.tsx — the pieces both layout mocks put on a page: the global badge, the
// Source / Artist pickers, the parameter folds, the Generate button and the
// song menu.

import React, { useRef, useState } from 'react';
import {
  Play,
  Upload,
} from 'lucide-react';
import { Button } from '../Button';
import { Panel } from '../Panel';
import { Rail, SongItem } from '../Panels';
import { Select } from '../Select';
import { KitSlider } from '../Slider';
import { Tabs } from '../Tabs';
import { KitToggle } from '../Toggle';
import { COVERS, type Song, ARTISTS, SEND_TO } from './data';
import { useMock, input } from './state';
import { Z } from '@/constants/zLayers';
import { useClickOutside } from '@/hooks/useClickOutside';


const GlobalBadge: React.FC = () => (
  <span
    data-tooltip="Shared setting: a change applies on every page"
    className="kit-mono rounded-full border border-tint/40 px-1.5 py-px text-[10px] normal-case tracking-normal text-tint-ink"
  >
    global
  </span>
);

// ---------- shared building blocks ----------

/** One Source picker for every studio: Upload / Library / Recent. */
export const SourcePicker: React.FC<{ value: Song | null; onPick: (s: Song) => void }> = ({
  value,
  onPick,
}) => {
  const { songs } = useMock();
  const [tab, setTab] = useState('library');
  const [dropped, setDropped] = useState(false);
  return (
    <div className="space-y-3">
      <Tabs
        aria-label="Source"
        value={tab}
        onChange={setTab}
        items={[
          { value: 'upload', label: 'Upload' },
          { value: 'library', label: 'Library' },
          { value: 'recent', label: 'Recent' },
        ]}
      />
      {tab === 'upload' ? (
        <button
          type="button"
          onClick={() => setDropped(true)}
          className="kit-well kit-focus flex h-40 w-full flex-col items-center justify-center gap-2 rounded-ctl border border-dashed border-ink-muted/40 text-sm text-ink-muted"
        >
          <Upload size={20} />
          {dropped ? 'my-demo.wav (mock file)' : 'Drop audio here or click to browse'}
        </button>
      ) : (
        <div className="max-h-56 space-y-1 overflow-y-auto">
          {(tab === 'recent' ? songs.slice(0, 3) : songs).map((s, i) => (
            <SongItem
              key={s.id}
              title={s.title}
              meta={s.meta}
              duration={s.duration}
              cover={COVERS[i % 5]}
              selected={value?.id === s.id}
              onClick={() => onPick(s)}
            />
          ))}
        </div>
      )}
    </div>
  );
};

export const ArtistPicker: React.FC = () => {
  const [artist, setArtist] = useState('Alder Voss');
  return (
    <Select
      aria-label="Artist"
      searchable
      searchPlaceholder="Search artists…"
      value={artist}
      onChange={setArtist}
      options={ARTISTS.map((a) => ({ value: a, label: a }))}
    />
  );
};

/** The five folds both options share. Values live in the shared state, so closing a fold keeps them. */
export const Folds: React.FC = () => {
  const { settings: s, set } = useMock();
  return (
    <div className="space-y-2">
      <Panel collapsible title="Model and adapter" actions={<GlobalBadge />}>
        <div className="space-y-3">
          <Select
            aria-label="Model"
            value={s.model}
            onChange={(v) => set({ model: v })}
            options={[
              { value: 'xl', label: 'Base XL (turbo)' },
              { value: 'sft', label: 'SFT 4B' },
              { value: 'base', label: 'Base' },
            ]}
          />
          <Select
            aria-label="Adapter"
            value={s.adapter}
            onChange={(v) => set({ adapter: v })}
            options={[
              { value: 'none', label: 'No adapter' },
              { value: 'a', label: 'Warm tape LoRA' },
              { value: 'b', label: 'Brushed drums LoRA' },
            ]}
          />
          <KitSlider
            label="Adapter scale"
            value={s.adapterScale}
            onChange={(v) => set({ adapterScale: v })}
            min={0}
            max={2}
            step={0.05}
            defaultValue={1}
            disabled={s.adapter === 'none'}
          />
          {s.adapter === 'none' && (
            <p className="text-xs text-ink-muted">Pick an adapter to set its scale.</p>
          )}
        </div>
      </Panel>
      <Panel collapsible title="Sampling" actions={<GlobalBadge />}>
        <div className="space-y-3">
          <label className="block text-xs font-medium uppercase tracking-wider text-ink-muted">
            Seed
            <input
              aria-label="Seed"
              className={`${input} mt-1.5`}
              value={s.seed}
              placeholder="Random"
              onChange={(e) => set({ seed: e.target.value })}
            />
          </label>
          <KitSlider
            label="Steps"
            showInput
            value={s.steps}
            onChange={(v) => set({ steps: v })}
            min={1}
            max={100}
            step={1}
            defaultValue={8}
          />
          <KitSlider
            label="Guidance"
            value={s.cfg}
            onChange={(v) => set({ cfg: v })}
            min={1}
            max={15}
            step={0.5}
            defaultValue={7}
          />
          <Select
            aria-label="Sampler"
            value={s.sampler}
            onChange={(v) => set({ sampler: v })}
            options={[
              { value: 'euler', label: 'Euler' },
              { value: 'heun', label: 'Heun' },
              { value: 'dpm', label: 'DPM++' },
            ]}
          />
        </div>
      </Panel>
      <Panel collapsible defaultOpen={false} title="LM" actions={<GlobalBadge />}>
        <div className="space-y-3">
          <KitToggle
            size="sm"
            checked={s.lm}
            onChange={(v) => set({ lm: v })}
            label="Use language model"
            info="One control: the switch and the model choice are the same setting."
          />
          <Select
            aria-label="LM model"
            disabled={!s.lm}
            value={s.lmModel}
            onChange={(v) => set({ lmModel: v })}
            options={[
              { value: '1.7', label: 'LM 1.7B' },
              { value: '4', label: 'LM 4B' },
            ]}
          />
          {!s.lm && (
            <p className="text-xs text-ink-muted">Switch the language model on to choose one.</p>
          )}
        </div>
      </Panel>
      <Panel collapsible defaultOpen={false} title="Post-processing" actions={<GlobalBadge />}>
        <div className="space-y-3">
          <KitToggle
            size="sm"
            checked={s.denoise}
            onChange={(v) => set({ denoise: v })}
            label="Denoise"
          />
          <KitToggle
            size="sm"
            checked={s.normalise}
            onChange={(v) => set({ normalise: v })}
            label="Normalise loudness"
          />
        </div>
      </Panel>
      <Panel collapsible defaultOpen={false} title="Output" actions={<GlobalBadge />}>
        <Select
          aria-label="Format"
          value={s.format}
          onChange={(v) => set({ format: v })}
          options={[
            { value: 'wav', label: 'WAV 24-bit' },
            { value: 'flac', label: 'FLAC' },
            { value: 'mp3', label: 'MP3 320' },
          ]}
        />
      </Panel>
    </div>
  );
};

export const GenerateButton: React.FC<{ label?: string }> = ({ label = 'Generate' }) => {
  const { generate, generating } = useMock();
  return (
    <Button size="lg" variant="primary" className="w-full" disabled={generating} onClick={generate}>
      <Play size={18} /> {generating ? 'Generating…' : label}
    </Button>
  );
};

export const SongMenu: React.FC = () => {
  const { menu, closeMenu, menuSend, addCompare } = useMock();
  const menuRef = useRef<HTMLDivElement>(null);
  useClickOutside([menuRef], closeMenu, !!menu);
  if (!menu) return null;
  return (
    <div
      ref={menuRef}
      role="menu"
      data-song-menu
      style={{ position: 'fixed', left: menu.x, top: menu.y }}
      className={`kit-section ${Z.menu} w-52 p-1.5 text-sm shadow-xl`}
    >
      <div className="px-2.5 pb-1 pt-1.5 text-[11px] font-semibold uppercase tracking-wider text-ink-muted">
        Send to
      </div>
      {SEND_TO.map((t) => (
        <button
          key={t.id}
          role="menuitem"
          type="button"
          onClick={() => menuSend(t.id, menu.song)}
          className="kit-item kit-focus w-full text-left"
        >
          {t.label}
        </button>
      ))}
      <Rail className="my-1.5" />
      <button
        role="menuitem"
        type="button"
        onClick={() => {
          addCompare(menu.song);
          closeMenu();
        }}
        className="kit-item kit-focus w-full text-left"
      >
        Add to compare
      </button>
    </div>
  );
};
