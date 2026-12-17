import { Scissors } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { formatClock } from '@/utils/format/format';
import type { Yue2BuildTake } from '@/services/yue2CoverApi';
import {
  FPS,
  advanceLabel,
  cropLimits,
  cropNeedsMode,
  cropPoint,
  moveCropEdge,
  type TakeCrop,
} from '../yue2BuildModel';
import type { useBuildState } from '../hooks/useBuildState';

/** A take's crop controls under its waveform: what it keeps, its ends set at the playhead, and,
 *  for a cut inside a section, what the next take does. `onMode`, when given, acts on that choice at once. */
export function CropTools({
  b,
  take,
  crop,
  head,
  onSet,
  onMode,
}: {
  b: ReturnType<typeof useBuildState>;
  take: Yue2BuildTake;
  crop: TakeCrop | null;
  head: number | null;
  onSet: (crop: TakeCrop | null) => void;
  onMode?: (crop: TakeCrop) => void;
}) {
  const { t } = useTranslation();
  const { items, nameOf, s, finished } = b;
  const limits = cropLimits(take);
  const c: TakeCrop = crop ?? { in: null, out: null, mode: null };
  const cropped = c.in !== null || c.out !== null;
  const point = c.out !== null ? cropPoint(take, Math.round(c.out * FPS)) : null;
  const pointItem = point ? items[point.occurrence] : undefined;
  const following = point ? items[point.occurrence + 1] : undefined;
  // A cut past `to` falls in the section the take ran on into, which may not be planned yet.
  const runOn = !!point && point.occurrence > take.to;
  const runOnName =
    take.after === 'improv'
      ? 'Improv'
      : (s?.arrangement.sections.find((x) => x.id === take.after)?.label ??
        (pointItem ? nameOf(pointItem) : 'the next section'));
  const pointName = runOn ? runOnName : pointItem ? nameOf(pointItem) : null;
  const button =
    'rounded border border-zinc-300 dark:border-white/10 px-2 py-0.5 hover:border-cyan-500 disabled:opacity-40';
  return (
    <div className="space-y-1 text-xs text-zinc-500">
      <div className="flex flex-wrap items-center gap-2">
        <span className="basis-full">
          <Scissors className="mr-1 inline w-3 h-3" />
          {cropped
            ? `Keeps ${limits.inMax > 0 ? formatClock(c.in ?? 0, { round: true }) : 'it from the start'} to ${formatClock(c.out ?? limits.end, { round: true })}${point && pointName ? `, ending ${point.inside ? 'inside' : 'at the start of'} ${pointName}` : ''}${c.in !== null ? '; the saved song fades in there' : ''}.`
            : 'Tap or drag the waveform to play from a point; End at playhead crops the take there.'}
        </span>
        {limits.inMax > 0 && (
          <button
            type="button"
            className={button}
            disabled={head === null}
            onClick={() => onSet(moveCropEdge(take, c, 'in', head!))}
          >
            Start at playhead
          </button>
        )}
        <button
          type="button"
          className={button}
          disabled={head === null}
          onClick={() => onSet(moveCropEdge(take, c, 'out', head!))}
        >
          End at playhead
        </button>
        {cropped && (
          <button type="button" className={button} onClick={() => onSet(null)}>
            No crop
          </button>
        )}
      </div>
      {cropNeedsMode(take, c) && pointName && (
        <div
          className="flex flex-wrap items-center gap-2"
          role="radiogroup"
          aria-label="What the next take does"
        >
          <span>{t('cover.build.nextTake', 'The next take:')}</span>
          {(runOn
            ? ([
                [
                  'regenerate',
                  `keeps this start of ${pointName}; the next take carries on from the cut`,
                ],
                ['advance', `drops it; the next take starts ${pointName} afresh`],
              ] as const)
            : ([
                ['regenerate', `composes ${pointName} again from the cut`],
                ['advance', advanceLabel(pointName, following ? nameOf(following) : null, finished)],
              ] as const)
          ).map(([mode, text]) => (
            <button
              type="button"
              key={mode}
              role="radio"
              aria-checked={c.mode === mode}
              onClick={() => (onMode ?? onSet)({ ...c, mode })}
              className={`rounded-lg border px-2 py-1 ${c.mode === mode ? 'border-cyan-500 bg-cyan-500/10 text-cyan-700 dark:text-cyan-300' : 'border-zinc-300 dark:border-white/10'}`}
            >
              {text}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
