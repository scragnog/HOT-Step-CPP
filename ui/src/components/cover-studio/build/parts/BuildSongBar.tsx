import { ChevronLeft, ChevronRight, Loader2, Pause, Play, RotateCcw, Scissors, X } from 'lucide-react';
import { Toggle } from '@/components/shared/controls/Toggle';
import { formatClock } from '@/utils/format/format';
import { FPS, octaveTag } from '../yue2BuildModel';
import type { PageProps } from '../buildPageTypes';
import type { useBuildState } from '../hooks/useBuildState';

export function BuildSongBar({
  p,
  b,
}: {
  p: PageProps;
  b: ReturnType<typeof useBuildState>;
}) {
  const {
    buildAudio,
    spine,
    toggle,
    playing,
    paused,
    trimAt,
    preview,
    waiting,
    finished,
    editable,
    items,
    next,
    done,
    nameOf,
    colourOf,
    itemBars,
    range,
    target,
    setTarget,
    undo,
    edit,
    first,
    crop,
  } = b;
  return (
    <>
      <div className="flex items-center gap-2 text-xs text-zinc-500">
        <span className="font-semibold uppercase tracking-wide">Song</span>
        {buildAudio || !spine ? (
          <button
            type="button"
            disabled={!spine}
            onClick={() =>
              spine && buildAudio && toggle('build', buildAudio, trimAt ?? 0, spine.frames / FPS)
            }
            className="flex items-center gap-1 text-cyan-700 dark:text-cyan-300 disabled:opacity-40"
          >
            {playing?.key === 'build' && !paused ? (
              <Pause className="w-3 h-3" />
            ) : (
              <Play className="w-3 h-3" />
            )}
            Play build
          </button>
        ) : preview?.status === 'rendering' ? (
          <span role="status" className="flex items-center gap-1 text-amber-600">
            <Loader2 className="w-3 h-3 animate-spin" />
            Rendering the build: {preview.progress ?? 0}%
          </span>
        ) : (
          <button
            type="button"
            onClick={p.onPreview}
            disabled={p.busy || waiting > 0}
            data-tooltip="Takes hold only their own part, so the whole build is rendered once to play it. It is quicker than a take: nothing is composed."
            className="flex items-center gap-1 text-cyan-700 dark:text-cyan-300 disabled:opacity-40"
          >
            <Play className="w-3 h-3" />
            Render the build so far
          </button>
        )}
        {preview?.status === 'failed' && !buildAudio && (
          <span role="alert" className="text-red-500" data-tooltip={preview.error}>
            Build render failed
          </span>
        )}
        <Toggle
          size="sm"
          accent="cyan"
          checked={finished}
          disabled={!editable}
          label="Ends the song"
          info="Tick it before building the last section: that take composes an ending. Until then each take runs a few seconds into the section that follows it in the source, so the next one has a seam to start from."
          onChange={(ends) =>
            p.onPlan(
              items.slice(next).map((i) => i.id),
              ends,
            )
          }
        />
        <span className="ml-auto">
          {!items.length
            ? 'Add sections from the source bar above.'
            : done
              ? 'Every section is built.'
              : `Click a section to build up to it, starting from ${nameOf(items[next])}.`}
        </span>
      </div>
      <div className="flex gap-1 select-none" aria-label="Song sections">
        {items.map((item, i) => {
          const picked = range !== null && i >= next && i <= range;
          const start = spine?.starts[i];
          return (
            <div
              key={item.id}
              style={{
                flexGrow: Math.max(1, itemBars(item)),
                flexBasis: 0,
                borderColor: colourOf(item),
                backgroundColor: item.kept
                  ? `${colourOf(item)}55`
                  : picked
                    ? `${colourOf(item)}33`
                    : `${colourOf(item)}12`,
              }}
              onClick={() => {
                if (item.kept) {
                  if (spine && buildAudio && start != null)
                    toggle(`s${item.id}`, buildAudio, start / FPS, spine.frames / FPS);
                } else setTarget((t) => (t === item.id ? null : item.id));
              }}
              data-tooltip={
                item.kept
                  ? buildAudio
                    ? `Play the build from ${nameOf(item)}`
                    : 'Render the build so far to play it'
                  : item.id === target
                    ? 'Click again to clear the selection'
                    : `Build up to ${nameOf(item)}`
              }
              className={`group relative min-w-0 cursor-pointer rounded-md border-t-4 px-1.5 py-1 ${picked ? 'ring-2 ring-pink-500' : ''} ${!item.kept && i > next && !picked ? 'opacity-60' : ''}`}
            >
              <p className="truncate text-[11px] font-semibold text-zinc-800 dark:text-zinc-100">
                {item.kept ? '✓ ' : i === next ? '→ ' : ''}
                {nameOf(item)}
              </p>
              <p className="truncate text-[10px] text-zinc-500">
                {item.kept
                  ? start != null
                    ? formatClock(start / FPS, { round: true })
                    : 'built'
                  : i === next
                    ? 'next'
                    : `${itemBars(item)} bars`}
                {octaveTag(item.octave)}
              </p>
              {item.kept && (
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    undo(i);
                  }}
                  aria-label={`Undo back to ${nameOf(item)}, to build it again`} data-tooltip={`Undo back to ${nameOf(item)}, to build it again`}
                  className="absolute right-1 top-1 hidden rounded p-0.5 text-zinc-500 hover:text-pink-500 group-hover:block"
                >
                  <RotateCcw className="w-3 h-3" />
                </button>
              )}
              {!item.kept && (
                <div className="absolute right-0.5 top-0.5 hidden items-center group-hover:flex">
                  <button
                    type="button"
                    disabled={!editable || i === next}
                    onClick={(e) => {
                      e.stopPropagation();
                      edit({ move: item.id, by: -1 });
                    }}
                    aria-label={`Move ${nameOf(item)} earlier`}
                    className="rounded p-0.5 text-zinc-500 hover:text-pink-500 disabled:opacity-30"
                  >
                    <ChevronLeft className="w-3 h-3" />
                  </button>
                  <button
                    type="button"
                    disabled={!editable || i === items.length - 1}
                    onClick={(e) => {
                      e.stopPropagation();
                      edit({ move: item.id, by: 1 });
                    }}
                    aria-label={`Move ${nameOf(item)} later`}
                    className="rounded p-0.5 text-zinc-500 hover:text-pink-500 disabled:opacity-30"
                  >
                    <ChevronRight className="w-3 h-3" />
                  </button>
                  <button
                    type="button"
                    disabled={!editable}
                    onClick={(e) => {
                      e.stopPropagation();
                      edit({ remove: item.id });
                    }}
                    aria-label={`Remove ${nameOf(item)} from the song`}
                    className="rounded p-0.5 text-zinc-500 hover:text-red-500 disabled:opacity-30"
                  >
                    <X className="w-3 h-3" />
                  </button>
                </div>
              )}
            </div>
          );
        })}
      </div>
      {spine && (spine.cropOf || trimAt !== null) && (
        <div className="flex flex-wrap items-center gap-2 text-xs text-zinc-500">
          <Scissors className="w-3 h-3" />
          {trimAt !== null && (
            <>
              <span>The saved song starts at {formatClock(trimAt, { round: true })}, faded in.</span>
              {p.onTrim && (
                <button
                  type="button"
                  onClick={() => first && p.onTrim?.(first.id, null)}
                  disabled={!editable}
                  className="text-cyan-700 dark:text-cyan-300 disabled:opacity-40"
                >
                  Start from the top
                </button>
              )}
            </>
          )}
          {spine.cropOf && p.onCrop && (
            <>
              <span>
                The last kept take is cropped at {formatClock(spine.frames / FPS, { round: true })}.
              </span>
              <button
                type="button"
                onClick={() => crop(null)}
                disabled={!editable}
                className="text-cyan-700 dark:text-cyan-300 disabled:opacity-40"
              >
                Undo crop
              </button>
            </>
          )}
        </div>
      )}
    </>
  );
}
