import React from 'react';
import { useTranslation } from 'react-i18next';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { HintButton } from '@/components/shared/controls/HintButton';
import { MOOD_PRESETS, type DriftPressure } from '../model/driftModel';

interface DriftLeftColumnProps {
  sectionCls: string;
  labelCls: string;
  pressure: DriftPressure;
  captionInput: string;
  setCaptionInput: (value: string) => void;
  commitCaption: () => void;
  pullNow: () => void;
  anchor: () => void;
  hasSnapshot: boolean;
  applyEnergy: () => void;
  applyMood: (preset: string) => void;
  genreInput: string;
  setGenreInput: (value: string) => void;
  applyGenre: () => void;
  newSetName: string;
  setNewSetName: (value: string) => void;
  newSetTags: string;
  setNewSetTags: (value: string) => void;
  addCustomSet: () => void;
  update: (patch: Partial<DriftPressure>) => void;
}

export function DriftLeftColumn({
  sectionCls,
  labelCls,
  pressure,
  captionInput,
  setCaptionInput,
  commitCaption,
  pullNow,
  anchor,
  hasSnapshot,
  applyEnergy,
  applyMood,
  genreInput,
  setGenreInput,
  applyGenre,
  newSetName,
  setNewSetName,
  newSetTags,
  setNewSetTags,
  addCustomSet,
  update,
}: DriftLeftColumnProps): React.ReactElement {
  const { t } = useTranslation();
  return (
    <div className="space-y-4">
      {/* Target Caption */}
      <div className={sectionCls}>
        <ParamLabel
          label="Target Caption"
          info="Comma-separated tags to steer future slots toward. Tags gain weight as the stream drifts."
          className={labelCls}
        />
        <textarea
          rows={3}
          aria-label={t('storm.drift.targetCaption', 'Target caption')}
          value={captionInput}
          onChange={(e) => setCaptionInput(e.target.value)}
          onBlur={commitCaption}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault();
              commitCaption();
            }
          }}
          placeholder="Tags that describe where the stream should head..."
          className="w-full bg-zinc-50 dark:bg-zinc-800/60 border border-zinc-300 dark:border-zinc-700 rounded-md px-2 py-1.5 text-xs text-zinc-900 dark:text-zinc-200 placeholder:text-zinc-400 dark:placeholder:text-zinc-600 resize-none focus:outline-none focus:border-pink-500/50"
        />
        <div className="flex gap-2 mt-1">
          <button
            onClick={() => {
              commitCaption();
              pullNow();
            }}
            className="flex-1 text-xs bg-pink-600 hover:bg-pink-500 text-white rounded-md py-1 transition-colors"
          >
            Pull now
          </button>
          <HintButton
            onClick={anchor}
            disabled={!hasSnapshot}
            label={t('storm.drift.anchor', 'Anchor')}
            info={t(
              'storm.drift.anchorInfo',
              'Sets the drift targets to the current live values.',
            )}
            ariaLabel={t('storm.drift.anchor', 'Anchor')}
            className="text-xs bg-zinc-100 dark:bg-zinc-700 hover:bg-zinc-200 dark:hover:bg-zinc-600 disabled:opacity-40 text-zinc-900 dark:text-white rounded-md px-3 py-1 transition-colors"
          >
            Anchor
          </HintButton>
        </div>
      </div>

      {/* Macros */}
      <div className={sectionCls}>
        <div className={labelCls}>Macros</div>
        {/* Energy */}
        <div className="mb-2">
          <button
            onClick={applyEnergy}
            className="w-full text-xs bg-pink-500/15 hover:bg-pink-500/25 text-pink-700 dark:text-pink-300 rounded-md py-1.5 transition-colors"
          >
            Energy boost
          </button>
        </div>
        {/* Mood presets */}
        <div className="grid grid-cols-3 gap-1.5 mb-2">
          {Object.keys(MOOD_PRESETS).map((preset) => (
            <button
              key={preset}
              onClick={() => applyMood(preset)}
              className="text-[11px] bg-zinc-100 dark:bg-zinc-800 hover:bg-zinc-200 dark:hover:bg-zinc-700 text-zinc-700 dark:text-zinc-300 rounded-md py-1 capitalize transition-colors"
            >
              {preset}
            </button>
          ))}
        </div>
        {/* Genre */}
        <ParamLabel
          label="Genre tags"
          info="Comma-separated tags. Genre replaces the target caption with these tags."
          className="text-[11px] text-zinc-600 dark:text-zinc-400"
        />
        <div className="flex gap-2">
          <input
            type="text"
            value={genreInput}
            aria-label={t('storm.drift.genreTags', 'Genre tags')}
            onChange={(e) => setGenreInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') applyGenre();
            }}
            placeholder="Genre tags..."
            className="flex-1 bg-zinc-50 dark:bg-zinc-800/60 border border-zinc-300 dark:border-zinc-700 rounded-md px-2 py-1 text-xs text-zinc-900 dark:text-zinc-200 placeholder:text-zinc-400 dark:placeholder:text-zinc-600 focus:outline-none focus:border-pink-500/50"
          />
          <button
            onClick={applyGenre}
            className="text-xs bg-zinc-100 dark:bg-zinc-700 hover:bg-zinc-200 dark:hover:bg-zinc-600 text-zinc-900 dark:text-white rounded-md px-3 py-1 transition-colors"
          >
            Genre
          </button>
        </div>
      </div>

      {/* Custom tag sets */}
      <div className={sectionCls}>
        <ParamLabel
          label="Custom tag sets"
          info="Save named groups of comma-separated tags. Click a saved set to use it as the target caption."
          className={labelCls}
        />
        {Object.entries(pressure.customTagSets ?? {}).map(([name, tags]) => (
          <div key={name} className="flex items-center gap-2 mb-1">
            <button
              onClick={() => applyMood(name)}
              className="text-[11px] bg-zinc-100 dark:bg-zinc-800 hover:bg-zinc-200 dark:hover:bg-zinc-700 text-zinc-700 dark:text-zinc-300 rounded px-2 py-0.5 capitalize"
            >
              {name}
            </button>
            <span className="text-[10px] text-zinc-500 dark:text-zinc-400 truncate flex-1">
              {tags.join(', ')}
            </span>
            <button
              onClick={() => {
                const s = { ...(pressure.customTagSets ?? {}) };
                delete s[name];
                update({ customTagSets: s });
              }}
              className="text-[10px] text-zinc-500 dark:text-zinc-400 hover:text-red-500"
            >
              x
            </button>
          </div>
        ))}
        <div className="flex gap-1.5 mt-1">
          <input
            type="text"
            value={newSetName}
            aria-label={t('storm.drift.tagSetName', 'Tag set name')}
            onChange={(e) => setNewSetName(e.target.value)}
            placeholder="Name"
            className="w-20 bg-zinc-50 dark:bg-zinc-800/60 border border-zinc-300 dark:border-zinc-700 rounded-md px-1.5 py-1 text-xs text-zinc-900 dark:text-zinc-200 placeholder:text-zinc-400 dark:placeholder:text-zinc-600 focus:outline-none focus:border-pink-500/50"
          />
          <input
            type="text"
            value={newSetTags}
            aria-label={t('storm.drift.tagSetTags', 'Tag set tags')}
            onChange={(e) => setNewSetTags(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') addCustomSet();
            }}
            placeholder="tag1, tag2..."
            className="flex-1 bg-zinc-50 dark:bg-zinc-800/60 border border-zinc-300 dark:border-zinc-700 rounded-md px-1.5 py-1 text-xs text-zinc-900 dark:text-zinc-200 placeholder:text-zinc-400 dark:placeholder:text-zinc-600 focus:outline-none focus:border-pink-500/50"
          />
          <button
            onClick={addCustomSet}
            className="text-xs bg-zinc-100 dark:bg-zinc-700 hover:bg-zinc-200 dark:hover:bg-zinc-600 text-zinc-900 dark:text-white rounded-md px-2 py-1 transition-colors"
          >
            +
          </button>
        </div>
      </div>
    </div>
  );
}
