// SeedControl.tsx — the shared "Generation Seed" block
//
// Extracted from GenerationDropdown so the ACE cluster and the generic
// backend cluster render the SAME control rather than two that drift apart.
// It writes to the same globalParams fields (seed / randomSeed), so a seed set
// under one backend is the seed used by the other — which is what "the seed"
// means to a user.

import React, { useState } from 'react';
import { Minus, Plus, Save } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { useGlobalParamsSlice, paramReset } from '@/stores/globalParamsStore';
import { ToggleSwitch } from './BarSection';
import { SeedManagerDrawer } from './SeedManagerDrawer';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { HintButton } from '@/components/shared/controls/HintButton';
import { GLOBAL_PARAM_DEFAULTS } from '@/stores/globalParamsStore';
import { parseSeed, toSeed, U64_MAX, type Seed } from '@/utils/seed';

// Matches the seed range used elsewhere in the app (StormLiveControls, TrainDitForm).
const MAX_SEED = 2147483647;

/** Seed input with local string buffer — prevents parseInt("-") snap-back.
 *  Commits through parseSeed so a uint64 seed keeps every digit. */
const SeedInput: React.FC<{ value: Seed; onChange: (v: Seed) => void; className: string }> = ({
  value,
  onChange,
  className,
}) => {
  const [local, setLocal] = useState(String(value));
  // Same render-time sync as the bar's other seed input: no effect, no cascade.
  const [syncedValue, setSyncedValue] = useState(value);
  if (value !== syncedValue) {
    setSyncedValue(value);
    setLocal(String(value));
  }
  const commit = () => {
    onChange(parseSeed(local) ?? 42);
  };
  return (
    <input
      type="number"
      className={className}
      value={local}
      onChange={(e) => setLocal(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === 'Enter') commit();
      }}
    />
  );
};

const SEED_KEYS = ['seed', 'randomSeed', 'setSeed', 'setRandomSeed'] as const;

export const SeedControl: React.FC<{ inputClasses: string; hint?: string }> = ({
  inputClasses,
  hint,
}) => {
  const { t } = useTranslation();
  const gp = useGlobalParamsSlice(SEED_KEYS);
  const [seedDrawerOpen, setSeedDrawerOpen] = useState(false);
  // BigInt so a uint64 seed steps by exactly one; seeds already past MAX_SEED
  // step within the uint64 range instead of snapping down to MAX_SEED.
  const stepSeed = (delta: bigint) => {
    const cur = BigInt(gp.seed);
    const max = cur > BigInt(MAX_SEED) ? U64_MAX : BigInt(MAX_SEED);
    const next = cur + delta;
    gp.setSeed(toSeed(next < 0n ? 0n : next > max ? max : next));
  };
  const stepButtonClasses =
    'flex-shrink-0 p-1.5 rounded-lg text-zinc-500 hover:text-amber-400 hover:bg-zinc-200 dark:hover:bg-white/10 transition-colors disabled:opacity-30 disabled:cursor-not-allowed disabled:hover:text-zinc-500 disabled:hover:bg-transparent';

  return (
    <div className="relative">
      <div className="flex items-center justify-between mb-1.5">
        <div className="flex items-center gap-1.5">
          <ParamLabel
            label="Generation Seed"
            className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
            onReset={
              !gp.randomSeed && gp.seed !== GLOBAL_PARAM_DEFAULTS.seed
                ? () => gp.setSeed(GLOBAL_PARAM_DEFAULTS.seed)
                : undefined
            }
          />
          <HintButton
            onClick={() => setSeedDrawerOpen(true)}
            label={t('seed.manager', 'Seed Manager')}
            info={t(
              'seed.managerInfo',
              'Save the current seed or load a saved one. Saved seeds are shared by every generator.',
            )}
            ariaLabel={t('seed.manager', 'Seed Manager')}
            className="text-zinc-500 hover:text-amber-400 transition-colors"
          >
            <Save size={12} />
          </HintButton>
        </div>
        <div className="flex items-center gap-1.5">
          <ParamLabel
            label="Random"
            className="text-xs text-zinc-500"
            info={
              hint ??
              'Drives audio synthesis (DiT). Varies per track during batch generation. See LM Seed for caption, lyrics and code sampling.'
            }
            onReset={paramReset('randomSeed')}
          />
          <ToggleSwitch checked={gp.randomSeed} onChange={gp.setRandomSeed} accentColor="sky" />
        </div>
      </div>
      {!gp.randomSeed && (
        <div className="flex items-center gap-1">
          <button
            type="button"
            data-tooltip={t('seed.decrement')}
            aria-label={t('seed.decrement')}
            disabled={gp.randomSeed}
            className={stepButtonClasses}
            onClick={() => stepSeed(-1n)}
          >
            <Minus size={12} />
          </button>
          <SeedInput value={gp.seed} onChange={gp.setSeed} className={inputClasses} />
          <button
            type="button"
            data-tooltip={t('seed.increment')}
            aria-label={t('seed.increment')}
            disabled={gp.randomSeed}
            className={stepButtonClasses}
            onClick={() => stepSeed(1n)}
          >
            <Plus size={12} />
          </button>
        </div>
      )}
      <SeedManagerDrawer
        isOpen={seedDrawerOpen}
        onClose={() => setSeedDrawerOpen(false)}
        currentSeed={Number(gp.seed)}
        onLoad={(seed) => {
          gp.setSeed(seed);
          gp.setRandomSeed(false);
          setSeedDrawerOpen(false);
        }}
        onLoadRandom={(seed) => {
          gp.setSeed(seed);
          gp.setRandomSeed(false);
        }}
      />
    </div>
  );
};
