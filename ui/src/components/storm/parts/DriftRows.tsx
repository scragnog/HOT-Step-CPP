import React from 'react';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { clamp01 } from '@/utils/format/clamp';
import { formatDecimal } from '@/utils/format/format';

export function SliderRow({
  label,
  info,
  value,
  min = 0,
  max = 1,
  step = 0.01,
  onChange,
  fmt,
}: {
  label: string;
  info: string;
  value: number;
  min?: number;
  max?: number;
  step?: number;
  onChange: (v: number) => void;
  fmt?: (v: number) => string;
}): React.ReactElement {
  return (
    <div className="flex items-center gap-2 min-w-0">
      <ParamLabel
        label={label}
        info={info}
        className="text-[11px] text-zinc-600 dark:text-zinc-400"
        rootClassName="!w-20 shrink-0"
      />
      <input
        type="range"
        aria-label={label}
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="flex-1 h-1 accent-violet-500"
      />
      <span className="text-[11px] text-zinc-700 dark:text-zinc-300 w-10 text-right tabular-nums shrink-0">
        {fmt ? fmt(value) : formatDecimal(value, 2)}
      </span>
    </div>
  );
}

export function TagWeightBar({ tag, weight }: { tag: string; weight: number }): React.ReactElement {
  const pct = Math.round(clamp01(weight) * 100);
  const active = weight > 0.5;
  return (
    <div className="flex items-center gap-1.5 text-[10px]">
      <span className={`truncate w-24 ${active ? 'text-violet-700 dark:text-violet-300' : 'text-zinc-500 dark:text-zinc-600'}`}>{tag}</span>
      <div className="flex-1 h-1 rounded bg-zinc-200 dark:bg-zinc-800">
        <div
          className={`h-full rounded ${active ? 'bg-violet-500' : 'bg-zinc-400 dark:bg-zinc-600'}`}
          style={{ width: `${pct}%` }}
        />
      </div>
      <span className="text-zinc-500 w-7 text-right tabular-nums">{pct}%</span>
    </div>
  );
}
