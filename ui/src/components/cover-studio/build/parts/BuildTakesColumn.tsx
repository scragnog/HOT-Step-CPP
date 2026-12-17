import { Loader2, Pause, Play, Scissors, Trash2, X } from 'lucide-react';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { formatClock } from '@/utils/format/format';
import { plural } from '@/utils/format/plural';
import { TakeWave } from '../TakeWave';
import { PREVIOUS_WAVE_COLOUR, TAKE_WAVE_COLOUR } from '../takeWaveColors';
import { FPS, keepable, cropLimits, cropNeedsMode, type TakeCrop } from '../yue2BuildModel';
import { CropTools } from './CropTools';
import type { PageProps } from '../buildPageTypes';
import type { useBuildState } from '../hooks/useBuildState';

export function BuildTakesColumn({
  p,
  b,
}: {
  p: PageProps;
  b: ReturnType<typeof useBuildState>;
}) {
  const {
    spine,
    s,
    keptCrop,
    setKeptCrop,
    takeWindow,
    playing,
    paused,
    toggle,
    playheadOf,
    seek,
    stop,
    editable,
    items,
    colourOf,
    candidates,
    crops,
    setCrops,
    keep,
    remove,
    count,
    setCount,
    newChords,
    setNewChords,
    waiting,
    chunk,
    chunkStage,
    rangeLabel,
    range,
    generate,
    done,
  } = b;
  return (
    <div className="min-h-0 flex flex-col p-4 gap-3">
      <p className="text-xs font-semibold uppercase tracking-wide text-zinc-500">Takes</p>
      <div className="flex-1 min-h-0 overflow-y-auto space-y-2">
        {/* The last kept take, behind a button so it is not mistaken for a new one: crop where it ends
            (and, for the first section, where the song starts). Always cut from its uncropped original. */}
        {spine &&
          s &&
          p.onCrop &&
          (() => {
            const base = s.takes.find((t) => t.id === spine.cropOf) ?? spine;
            const current: TakeCrop = {
              in: base.from === 0 ? b.trimAt : null,
              out: spine.cropOf ? spine.frames / FPS : null,
              mode: null,
            };
            if (!keptCrop)
              return (
                <button
                  type="button"
                  onClick={() => setKeptCrop(current)}
                  disabled={!editable}
                  data-tooltip="Crop what is already kept: where the last kept take ends (and, for the first section, where the song starts). Takes made from it stop being keepable."
                  className="flex w-full items-center justify-center gap-1 rounded-lg border border-dashed border-zinc-300 dark:border-white/10 px-3 py-1.5 text-xs text-zinc-600 dark:text-zinc-300 hover:border-cyan-500 disabled:opacity-40"
                >
                  <Scissors className="w-3 h-3" />
                  Crop previous section{spine.cropOf || b.trimAt !== null ? ' (cropped)' : ''}
                </button>
              );
            const full = takeWindow(base);
            const offset = (base.audioStart ?? 0) / FPS;
            const colour = (items[base.to] ? colourOf(items[base.to]) : undefined) ?? PREVIOUS_WAVE_COLOUR;
            const changed = keptCrop.in !== current.in || keptCrop.out !== current.out;
            const needsMode = keptCrop.out !== current.out && cropNeedsMode(base, keptCrop);
            return (
              <div className="space-y-2 rounded-lg border border-cyan-500/40 bg-cyan-500/5 px-3 py-2">
                <div className="flex items-center gap-3">
                  <span
                    className="flex-1 text-xs font-semibold text-zinc-700 dark:text-zinc-200"
                    data-tooltip="The last take you kept, uncropped"
                  >
                    Previous section
                  </span>
                  <button
                    type="button"
                    onClick={() => toggle('kept', base.audioUrl, full.from, full.to, offset)}
                    aria-label={
                      playing?.key === 'kept' && !paused
                        ? 'Pause the previous section'
                        : 'Play the previous section'
                    }
                    className="rounded-full bg-zinc-100 dark:bg-white/10 p-2 text-zinc-700 dark:text-zinc-200 hover:text-pink-500"
                  >
                    {playing?.key === 'kept' && !paused ? (
                      <Pause className="w-3.5 h-3.5" />
                    ) : (
                      <Play className="w-3.5 h-3.5" />
                    )}
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      stop();
                      setKeptCrop(null);
                      if (keptCrop.out !== current.out)
                        p.onCrop?.(
                          spine.id,
                          keptCrop.out === null ? null : Math.round(keptCrop.out * FPS),
                          keptCrop.mode ?? undefined,
                        );
                      if (keptCrop.in !== current.in) p.onTrim?.(base.id, keptCrop.in);
                    }}
                    disabled={!editable || !changed || (needsMode && !keptCrop.mode)}
                    data-tooltip={
                      needsMode && !keptCrop.mode
                        ? 'Choose what the next take does first'
                        : 'Apply the crop to the kept build'
                    }
                    className="rounded-lg bg-cyan-600 px-3 py-1 text-xs font-semibold text-white disabled:opacity-40"
                  >
                    Apply
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      if (playing?.key === 'kept') stop();
                      setKeptCrop(null);
                    }}
                    aria-label="Close without cropping"
                    className="rounded p-1 text-zinc-400 hover:text-zinc-700 dark:hover:text-zinc-200"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>
                <TakeWave
                  peaks={base.peaks ?? []}
                  from={full.from}
                  to={full.to}
                  playhead={playheadOf('kept')}
                  crop={keptCrop}
                  canIn={cropLimits(base).inMax > 0}
                  colour={colour}
                  onSeek={(at) => seek('kept', base.audioUrl, full.from, full.to, at, offset)}
                />
                <CropTools
                  b={b}
                  take={base}
                  crop={keptCrop}
                  head={playheadOf('kept')}
                  onSet={(c) => setKeptCrop(c ?? { in: null, out: null, mode: null })}
                />
              </div>
            );
          })()}
        {candidates.map((take, i) => {
          const set = crops[take.id] ?? null;
          const full = takeWindow(take);
          const win = takeWindow(take, set);
          const offset = (take.audioStart ?? 0) / FPS;
          const colour = (items[take.from] ? colourOf(items[take.from]) : undefined) ?? TAKE_WAVE_COLOUR;
          const needsMode = !!set && cropNeedsMode(take, set);
          const setCrop = (c: TakeCrop | null) =>
            setCrops((all) => {
              const rest = { ...all };
              delete rest[take.id];
              return c && (c.in !== null || c.out !== null) ? { ...rest, [take.id]: c } : rest;
            });
          return (
            <div
              key={take.id}
              className="space-y-2 rounded-lg border border-zinc-200 dark:border-white/10 bg-white dark:bg-black/20 px-3 py-2"
            >
              <div className="flex items-center gap-3">
                <span
                  className="w-12 text-xs font-semibold text-zinc-700 dark:text-zinc-200"
                  data-tooltip={
                    take.style
                      ? `Sent: ${take.style}`
                      : take.cropOf
                        ? 'A cropped copy of a take'
                        : undefined
                  }
                >
                  Take {i + 1}
                  {take.cropOf || set ? ' ✂' : ''}
                  {take.caption ? ' ✎' : ''}
                </span>
                <button
                  type="button"
                  onClick={() => toggle(take.id, take.audioUrl, full.from, full.to, offset)}
                  aria-label={
                    playing?.key === take.id && !paused
                      ? `Pause take ${i + 1}`
                      : `Play take ${i + 1}`
                  }
                  className="rounded-full bg-zinc-100 dark:bg-white/10 p-2 text-zinc-700 dark:text-zinc-200 hover:text-pink-500"
                >
                  {playing?.key === take.id && !paused ? (
                    <Pause className="w-3.5 h-3.5" />
                  ) : (
                    <Play className="w-3.5 h-3.5" />
                  )}
                </button>
                <span
                  className="ml-auto w-10 text-right font-mono text-xs text-zinc-500"
                  data-tooltip="Length of the new part"
                >
                  {formatClock(win.newPart, { round: true })}
                </span>
                <button
                  type="button"
                  onClick={() => keep(take.id)}
                  disabled={p.busy || !s || !keepable(s, take) || (needsMode && !set!.mode)}
                  data-tooltip={
                    s && !keepable(s, take)
                      ? 'Made before the lyrics or the arrangement changed; generate it again'
                      : needsMode && !set!.mode
                        ? 'Choose what the next take does first'
                        : set
                          ? 'Keep it, cropped'
                          : undefined
                  }
                  className="rounded-lg bg-cyan-600 px-3 py-1 text-xs font-semibold text-white disabled:opacity-40"
                >
                  Keep
                </button>
                <button
                  type="button"
                  onClick={() => remove(take.id)}
                  disabled={p.busy}
                  aria-label={`Delete take ${i + 1}`}
                  className="rounded p-1 text-zinc-400 hover:text-red-500 disabled:opacity-40"
                >
                  <Trash2 className="w-4 h-4" />
                </button>
              </div>
              {take.planNote && <p className="text-xs text-amber-600">{take.planNote}</p>}
              <TakeWave
                peaks={take.peaks ?? []}
                from={full.from}
                to={full.to}
                playhead={playheadOf(take.id)}
                crop={set}
                canIn={cropLimits(take).inMax > 0}
                colour={colour}
                onSeek={(at) => seek(take.id, take.audioUrl, full.from, full.to, at, offset)}
              />
              {(set || playing?.key === take.id) && (
                <CropTools
                  b={b}
                  take={take}
                  crop={set}
                  head={playheadOf(take.id)}
                  onSet={setCrop}
                  // Choosing what the next take does keeps this one; 'regenerate' then composes again from the cut.
                  onMode={
                    editable && s && keepable(s, take)
                      ? (c) => {
                          stop();
                          p.onKeep(take.id, c, c.mode === 'regenerate' ? count : undefined);
                        }
                      : undefined
                  }
                />
              )}
            </div>
          );
        })}
        {waiting > 0 && (
          <div className="flex items-center gap-2 rounded-lg border border-dashed border-amber-500/50 px-3 py-3 text-xs text-amber-600">
            <Loader2 className="w-3.5 h-3.5 animate-spin" />
            <span role="status" className="flex-1">
              {chunk?.activeCount
                ? `${chunkStage} ${chunk.activeCount} ${plural(chunk.activeCount, 'take')}: ${chunk.progress ?? 0}%`
                : 'Queued'}
              {` · ${waiting} ${plural(waiting, 'take')} remaining`}
            </span>
            <button
              type="button"
              onClick={p.onCancel}
              disabled={p.busy}
              className="rounded px-2 py-1 font-semibold hover:bg-amber-500/10 disabled:opacity-40"
            >
              Cancel
            </button>
          </div>
        )}
        {!candidates.length && !waiting && !done && (
          <p className="text-xs text-zinc-500">
            {items.length
              ? 'No takes yet. Choose sections on the song bar, then generate.'
              : 'No takes yet. Add the sections you want from the source bar, then generate.'}
          </p>
        )}
        {s?.error && (
          <p role="alert" className="text-xs text-red-500">
            Last take failed: {s.error}
          </p>
        )}
      </div>
      {!done && (
        <div className="space-y-1">
          <div
            role="radiogroup"
            aria-label="Chords for these takes"
            className="flex gap-2 text-xs"
            data-tooltip="Takes of a section you have not built yet can each write their own chords, planned after what you kept, or follow the score as it stands. A repeat of a section you kept follows the kept one either way."
          >
            {(
              [
                [true, 'New chords per take'],
                [false, 'Follow the score'],
              ] as const
            ).map(([on, text]) => (
              <button
                type="button"
                key={text}
                role="radio"
                aria-checked={newChords === on}
                onClick={() => setNewChords(on)}
                className={`rounded-lg border px-2 py-1 ${newChords === on ? 'border-cyan-500 bg-cyan-500/10 text-cyan-700 dark:text-cyan-300' : 'border-zinc-300 dark:border-white/10'}`}
              >
                {text}
              </button>
            ))}
          </div>
          <div className="flex items-center gap-2">
            <div className="w-20 flex-shrink-0" data-tooltip="Takes per run">
              <StyledSelect
                accent="pink"
                value={count}
                onChange={(v) => setCount(Number(v))}
                options={Array.from({ length: 10 }, (_, k) => ({
                  value: k + 1,
                  label: String(k + 1),
                }))}
              />
            </div>
            <button
              type="button"
              onClick={() => void generate()}
              disabled={range === null || p.busy || waiting > 0 || !!p.blocked}
              className="flex-1 rounded-xl bg-gradient-to-r from-pink-500 to-rose-500 py-2.5 text-sm font-bold text-white disabled:opacity-40"
            >
              {range === null
                ? 'Choose sections on the song bar'
                : `Generate ${count} ${plural(count, 'take')} of ${rangeLabel}`}
            </button>
          </div>
          {p.blocked && <p className="text-xs text-amber-600">{p.blocked}</p>}
          {p.error && (
            <p role="alert" className="text-xs text-red-500">
              {p.error}
            </p>
          )}
        </div>
      )}
      {done && (
        <button
          type="button"
          onClick={p.onSave}
          disabled={p.busy}
          data-tooltip="Render every kept section as one library song, with the usual post-processing"
          className="w-full rounded-xl bg-gradient-to-r from-emerald-600 to-cyan-600 py-4 text-base font-bold text-white disabled:opacity-40"
        >
          Render Final Song
        </button>
      )}
    </div>
  );
}
