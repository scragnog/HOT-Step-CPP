// ShiftControl.tsx — timestep shift, with the Auto mode that derives it.
//
// Not a plain descriptor row: -1 is the sentinel that means "derive from the
// duration and step count", so the label's reset and the Auto pill are both part
// of the control. Split out of GenerationDropdown (items 6 and 72).
import React from 'react';
import { useTranslation } from 'react-i18next';
import { Slider } from '@/components/shared/controls/Slider';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { paramReset, useGlobalParamsSlice } from '@/stores/globalParamsStore';

const SHIFT_KEYS = ['shift', 'setShift'] as const;

export const ShiftControl: React.FC = () => {
  const { t } = useTranslation();
  const gp = useGlobalParamsSlice(SHIFT_KEYS);

  return (
    <div>
      <div className="flex items-center justify-between mb-1.5">
        <ParamLabel
          label="Shift"
          className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
          info="Timestep shift (sigma). Biases the schedule toward the noisy end, trading fine detail for structure. Auto derives it from the duration and the step count."
          onReset={paramReset('shift')}
        />
        <button
          onClick={() => {
            if (gp.shift === -1) {
              gp.setShift(3.0);
            } else {
              gp.setShift(-1);
            }
          }}
          className={`text-[10px] font-bold px-2 py-0.5 rounded-full transition-all ${
            gp.shift === -1
              ? 'bg-cyan-500/20 text-cyan-400 border border-cyan-500/30'
              : 'bg-zinc-100 dark:bg-zinc-800 text-zinc-500 border border-zinc-200 dark:border-white/5 hover:text-zinc-700 dark:text-zinc-300 hover:border-zinc-300 dark:border-white/10'
          }`}
        >
          Auto
        </button>
      </div>
      {gp.shift === -1 ? (
        <div className="flex items-center gap-2 px-3 py-2 rounded-xl bg-cyan-500/5 border border-cyan-500/10 text-xs text-cyan-400/80">
          <span>{t('gen.shiftAdaptive', 'Adaptive shift based on duration & step count')}</span>
        </div>
      ) : (
        <Slider
          label=""
          value={gp.shift}
          onChange={gp.setShift}
          min={0}
          max={10}
          step={0.1}
          showInput
        />
      )}
    </div>
  );
};
