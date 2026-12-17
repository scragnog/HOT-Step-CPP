// CoverBarShiftPanel.tsx — Cover Studio view part.

import type { CoverStudioState } from '../hooks/useCoverStudio';
import { AbcChart } from '../lyrics/AbcChart';
import { plural } from '@/utils/format/plural';

export function CoverBarShiftPanel({ sp }: { sp: CoverStudioState }) {
  const {
  setBarShift, barShiftOpen, previewBarShift, applyBarShift,
  } = sp;
  if (!barShiftOpen) return null;
  return (
    <>
                          <div className="space-y-2 rounded-lg border border-cyan-500/30 p-2">
                            <div className="flex flex-wrap items-center gap-2 text-xs text-zinc-600 dark:text-zinc-300">
                              <button
                                type="button"
                                onClick={() =>
                                  void previewBarShift(
                                    barShiftOpen.beats === 1 ? -1 : barShiftOpen.beats - 1,
                                  )
                                }
                                className="rounded-md border border-zinc-300 dark:border-white/10 px-2"
                              >
                                −
                              </button>
                              <span>
                                Bar lines {Math.abs(barShiftOpen.beats)}{' '}
                                {plural(Math.abs(barShiftOpen.beats), 'beat')}{' '}
                                {barShiftOpen.beats < 0 ? 'earlier' : 'later'}
                              </span>
                              <button
                                type="button"
                                onClick={() =>
                                  void previewBarShift(
                                    barShiftOpen.beats === -1 ? 1 : barShiftOpen.beats + 1,
                                  )
                                }
                                className="rounded-md border border-zinc-300 dark:border-white/10 px-2"
                              >
                                +
                              </button>
                            </div>
                            {barShiftOpen.error ? (
                              <p role="alert" className="text-xs text-red-500">
                                The bar lines cannot be moved: {barShiftOpen.error}
                              </p>
                            ) : !barShiftOpen.abc ? (
                              <p className="text-xs text-zinc-500">Moving…</p>
                            ) : (
                              <>
                                <p className="text-xs text-zinc-500">
                                  Every note keeps its time; notes across a new bar line are tied
                                  and section starts move with their bar lines. Applying replaces
                                  this cover's score (the dataset files are not changed) and can be
                                  undone above; the structure then needs confirming again.
                                </p>
                                <AbcChart
                                  abc={barShiftOpen.abc}
                                  disabled
                                  height={240}
                                  playingBar={null}
                                  onAbcChange={() => {}}
                                />
                              </>
                            )}
                            <div className="flex gap-3">
                              <button
                                type="button"
                                onClick={applyBarShift}
                                disabled={!barShiftOpen.abc}
                                className="text-xs text-cyan-700 dark:text-cyan-300 disabled:opacity-40"
                              >
                                Apply
                              </button>
                              <button
                                type="button"
                                onClick={() => setBarShift(null)}
                                className="text-xs text-zinc-500"
                              >
                                Cancel
                              </button>
                            </div>
                          </div>
    </>
  );
}
