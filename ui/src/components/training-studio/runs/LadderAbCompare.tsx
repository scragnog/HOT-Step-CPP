// LadderAbCompare.tsx — A/B listening across a checkpoint ladder's takes. Any
// playable take goes in slot A or B; the pair plays at one shared playhead and
// feeds Compare Studio's spectrum (Average/Live), which analyses only the two
// slots. Rung titles and badges come from the rungs, so blind mode hides what
// the ladder already hides.
import { ChevronDown, Pause, Play } from 'lucide-react';
import React, { useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { initialPair, normalizePair, setSlot, toggleTarget, type AbPair } from '@/components/compare-studio/abPair';
import { CompareSpectrum } from '@/components/compare-studio/CompareSpectrum';
import { useAbEngine, type AbTake } from '@/components/compare-studio/useAbEngine';
import { useAbTime } from '@/components/compare-studio/abEngine/useAbTime';
import { formatClock } from '@/utils/format/format';
import type { CheckpointLadderRung } from './CheckpointLadder';

interface Entry extends AbTake { name: string; rung: CheckpointLadderRung }

const slotBtn = (on: boolean) => `w-6 h-6 rounded border text-[11px] font-semibold ${on ? 'bg-pink-500/20 border-pink-500 text-pink-700 dark:text-pink-300' : 'border-zinc-300/70 dark:border-white/10 text-zinc-500 hover:bg-zinc-500/10'}`;

const Panel: React.FC<{ entries: Entry[] }> = ({ entries }) => {
  const { t } = useTranslation();
  const ids = useMemo(() => entries.map(e => e.id), [entries]);
  const [raw, setRaw] = useState<AbPair>(() => initialPair(ids, null));
  const pair = useMemo(() => normalizePair(raw, ids, null), [raw, ids]);
  const engine = useAbEngine(entries, pair);
  const time = useAbTime(engine);
  const byId = (id: string | null) => entries.find(e => e.id === id);
  const nameOf = (id: string) => byId(id)?.name ?? id;
  const put = (slot: 'a' | 'b', id: string) => {
    const next = setSlot(pair, slot, id);
    setRaw(next);
    // Follow the replaced slot if it was audible. A swap keeps that take audible.
    if (engine.activeId !== next.a && engine.activeId !== next.b) {
      const target = engine.activeId === pair.b ? next.b : next.a;
      if (target) engine.setActive(target);
    }
  };
  const abSwitch = () => {
    const target = toggleTarget(pair, engine.activeId);
    if (target) { void engine.unlock(); engine.setActive(target); }
  };
  const play = () => void engine.unlock().then(() => engine.toggle());
  if (!pair.a || !pair.b) return <p className="text-[11px] text-zinc-500">{t('trainingStudio.refine.abNeedTwo', 'Render at least two takes to compare them.')}</p>;
  return <div className="flex flex-col gap-3">
    <div className="flex flex-wrap items-center gap-3">
      <button type="button" onClick={play} aria-label={engine.isPlaying ? t('compare.pause', 'Pause') : t('compare.play', 'Play')}
        className="w-9 h-9 rounded-full bg-pink-500 hover:bg-pink-400 text-white flex items-center justify-center">
        {engine.isPlaying ? <Pause size={16} /> : <Play size={16} />}
      </button>
      <button type="button" onClick={abSwitch} className="h-9 px-3 rounded-lg border-2 border-pink-500 text-pink-500 hover:bg-pink-500/10 text-xs font-black"
        data-tooltip={t('trainingStudio.refine.abSwitchInfo', 'Switch between slot A and slot B at the same playhead.')}>
        A/B · {engine.activeId === pair.a ? 'A' : 'B'}
      </button>
      <input type="range" min={0} max={engine.duration || 1} step={0.1} value={Math.min(time, engine.duration || 1)}
        onChange={e => engine.seek(Number(e.target.value))} aria-label={t('trainingStudio.refine.abSeek', 'Seek')} className="flex-1 min-w-[120px]" />
      <span className="font-mono text-xs text-zinc-500 tabular-nums">{formatClock(time)} / {formatClock(engine.duration)}</span>
    </div>
    <div className="flex flex-col gap-1.5">
      {entries.map(e => <div key={e.id} className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px]">
        <button type="button" className={slotBtn(pair.a === e.id)} onClick={() => put('a', e.id)} aria-pressed={pair.a === e.id}>A</button>
        <button type="button" className={slotBtn(pair.b === e.id)} onClick={() => put('b', e.id)} aria-pressed={pair.b === e.id}>B</button>
        <span className="font-semibold text-zinc-800 dark:text-zinc-100">{e.rung.title}</span>
        <span className="text-zinc-500">{e.name}</span>
        {e.rung.badges}
        {engine.loading.includes(e.id) && <span className="text-zinc-500">{t('compare.spectrumLoading', 'Analysing…')}</span>}
        {engine.errors[e.id] && <span className="text-rose-600 dark:text-rose-400">{engine.errors[e.id]}</span>}
      </div>)}
    </div>
    <CompareSpectrum a={{ id: pair.a, label: nameOf(pair.a) }} b={{ id: pair.b, label: nameOf(pair.b) }}
      loadBuffer={engine.loadBuffer} getAnalyser={engine.getAnalyser} isPlaying={engine.isPlaying} modeStorageKey="hs-training-ladder-spectrum-mode" />
  </div>;
};

export const LadderAbCompare: React.FC<{ rungs: CheckpointLadderRung[] }> = ({ rungs }) => {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  const entries = useMemo<Entry[]>(() => rungs.flatMap(rung => rung.takes.flatMap(take => take.src ? [{
    id: JSON.stringify([rung.key, take.id, take.src]),
    url: take.src,
    rung,
    name: typeof rung.title === 'string' ? `${rung.title} · ${take.label}` : take.label,
  }] : [])), [rungs]);
  if (entries.length < 2) return null;
  return <div className="rounded-lg border border-pink-500/40 bg-pink-500/5">
    <button type="button" onClick={() => setOpen(v => !v)} aria-expanded={open}
      className="flex w-full items-center justify-between gap-3 rounded-lg bg-pink-500/10 px-4 py-3 text-left text-sm font-semibold text-pink-800 hover:bg-pink-500/20 dark:text-pink-200">
      {open ? t('trainingStudio.refine.abHide', 'Hide A/B compare') : t('trainingStudio.refine.abShow', 'A/B compare takes')}
      <ChevronDown size={18} aria-hidden className={open ? 'rotate-180' : undefined} />
    </button>
    {open && <div className="p-3"><Panel entries={entries} /></div>}
  </div>;
};
