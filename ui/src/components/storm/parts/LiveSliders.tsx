import { NEXT_SLOT_PARAMS } from '../model/liveSlotParams';
import type { StormLiveCtx } from '../liveControlsContext';

export function LiveSliders({ ctx }: { ctx: StormLiveCtx }) {
  const {
    hideAceControls,
    sliderVals,
    setSliderVals,
    editingKey,
    setEditingKey,
    editRaw,
    setEditRaw,
    commitEdit,
    fireControl,
    pendingItems,
  } = ctx;
  return (
    <>
      {NEXT_SLOT_PARAMS.filter(
        (s) => s.key !== 'bpm' && !(hideAceControls && s.key === 'inference_steps'),
      ).map((s) => (
        <div key={s.key} className="flex items-center gap-2">
          <span className={`text-[10px] w-14 ${s.color}`}>
            {s.emoji} {s.label}
          </span>
          <input
            type="range"
            min={s.min}
            max={s.max}
            step={s.step}
            value={sliderVals[s.key]}
            onChange={(e) => {
              const v = Number(e.target.value);
              setSliderVals((p) => ({ ...p, [s.key]: v }));
              fireControl(s.key, v);
            }}
            className="flex-1 accent-pink-500 h-1"
          />
          {editingKey === s.key ? (
            <input
              type="number"
              min={s.min}
              max={s.max}
              step={s.step}
              value={editRaw}
              onChange={(e) => setEditRaw(e.target.value)}
              onBlur={() => commitEdit(s.key, editRaw, s.min, s.max, s.step)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') commitEdit(s.key, editRaw, s.min, s.max, s.step);
                if (e.key === 'Escape') setEditingKey(null);
              }}
              autoFocus
              className="w-12 text-right text-[10px] bg-white dark:bg-zinc-700 border border-pink-500/60 rounded px-1 py-0.5 text-zinc-900 dark:text-zinc-200 outline-none tabular-nums"
            />
          ) : (
            <span
              data-tooltip="Click to type"
              onClick={() => {
                setEditingKey(s.key);
                setEditRaw(String(sliderVals[s.key]));
              }}
              className={`w-12 text-right text-[10px] tabular-nums cursor-text rounded px-1 py-0.5 transition-colors select-none ${
                pendingItems.some((i) => i.id === s.key)
                  ? `${s.color} font-semibold`
                  : 'text-zinc-700 dark:text-zinc-300 hover:text-zinc-900 dark:hover:text-white hover:bg-zinc-200 dark:hover:bg-zinc-700'
              }`}
            >
              {s.fmt(sliderVals[s.key])}
            </span>
          )}
        </div>
      ))}
    </>
  );
}
